# Day 2：MiniMind 模型结构

## 今日目标

- 阅读 `model/model_minimind.py` 中的核心模型结构。
- 理解 `MiniMindConfig`、`RMSNorm`、RoPE、`repeat_kv` 和 `Attention`。
- 能画出 Attention 的张量流动过程。
- 能解释 MiniMind 为什么使用 GQA 和 KV Cache。

## 1. MiniMindConfig

`MiniMindConfig` 是整个模型的配置入口，继承自 Hugging Face 的 `PretrainedConfig`。它不参与实际计算，但决定模型结构、参数规模、上下文长度、Attention 头数、FFN 维度和 MoE 设置。

| 参数 | 当前默认值 | 含义 | 对训练/推理的影响 |
|---|---:|---|---|
| `hidden_size` | `768` | 每个 token 的隐藏状态维度 | 越大表达能力越强，但线性层、Attention、FFN 参数和显存都会增加 |
| `num_hidden_layers` | `8` | Transformer Block 层数 | 越深建模能力越强，但训练更慢、显存更高 |
| `use_moe` | `False` | 是否使用 MoE FFN | 本阶段先忽略，Dense 模型更适合理解主线结构 |
| `dropout` | `0.0` | dropout 概率 | 小模型训练中默认关闭，便于稳定复现 |
| `vocab_size` | `6400` | tokenizer 词表大小 | 影响 embedding 和 `lm_head` 参数量 |
| `bos_token_id` | `1` | 句子开始 token | 用于生成和模板边界 |
| `eos_token_id` | `2` | 句子结束 token | 生成时遇到该 token 可停止 |
| `flash_attn` | `True` | 是否优先使用 PyTorch SDPA | 可加速 Attention，满足条件时替代手写 softmax attention |
| `num_attention_heads` | `8` | Query heads 数量 | 决定 Q 被拆成多少个头并行计算 |
| `num_key_value_heads` | `4` | Key/Value heads 数量 | 小于 Q heads 时就是 GQA，可减少 KV Cache |
| `head_dim` | `hidden_size // num_attention_heads` | 每个 head 的维度 | `hidden_size = num_heads * head_dim` |
| `hidden_act` | `silu` | FFN 激活函数 | MiniMind FFN 使用 gated 结构，`silu` 是常见选择 |
| `intermediate_size` | `ceil(hidden_size * pi / 64) * 64` | FFN 中间层维度 | 通常大于 `hidden_size`，是参数量主要来源之一 |
| `max_position_embeddings` | `32768` | 最大位置长度 | 决定预计算 RoPE 的最大范围 |
| `rms_norm_eps` | `1e-6` | RMSNorm 数值稳定项 | 防止除以 0 或极小值导致数值不稳定 |
| `rope_theta` | `1e6` | RoPE 频率基底 | 影响位置编码频率分布和长上下文外推 |
| `tie_word_embeddings` | `True` | 输入 embedding 与输出 head 是否共享 | 共享可减少参数量 |
| `inference_rope_scaling` | `False` | 推理时是否启用 YaRN 缩放 | 用于长上下文外推，本阶段只需要知道它会调整 RoPE 频率 |

### 对配置的理解

MiniMind 的默认结构是小型 decoder-only LLM。`hidden_size=768`、`num_hidden_layers=8` 表示它比常见 7B 模型小很多，适合学习源码和做低成本实验。`num_attention_heads=8`、`num_key_value_heads=4` 表明它使用 GQA：Q 有 8 个头，K/V 只有 4 个头，每组 K/V 会被 2 个 Q head 共享。

## 2. RMSNorm

源码核心：

```python
class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return (self.weight * self.norm(x.float())).type_as(x)
```

### 关键问题回答

**RMSNorm 和 LayerNorm 有什么区别？**

- LayerNorm 会减均值再除以标准差。
- RMSNorm 不减均值，只除以 root mean square。
- RMSNorm 计算更简单，很多 LLaMA 系模型采用 RMSNorm。

**为什么只除以均方根？**

RMSNorm 的目标是控制 hidden state 的整体尺度，避免激活值过大或过小。它通过 `x.pow(2).mean(-1)` 得到最后一维的均方，再用 `rsqrt` 做缩放。它不强制把均值变成 0，因此保留了一部分均值信息，同时减少计算。

**`self.weight` 的形状是什么？**

`self.weight` 的形状是 `[dim]`。在模型中通常是 `[hidden_size]`，在 Q/K head norm 中是 `[head_dim]`。

**输入输出 shape 是否变化？**

不变化。输入是 `[batch, seq_len, hidden_size]`，输出仍然是 `[batch, seq_len, hidden_size]`。如果用于 Q/K，则输入和输出是 `[batch, seq_len, heads, head_dim]`。

### 我的理解

RMSNorm 不是改变向量维度，而是稳定向量尺度。MiniMind 中既在 Transformer Block 前后使用 RMSNorm，也在 Attention 内对 Q/K 的每个 head 做 RMSNorm，这有助于稳定注意力分数。

## 3. RoPE

涉及两个函数：

```python
precompute_freqs_cis(...)
apply_rotary_pos_emb(q, k, cos, sin)
```

### `precompute_freqs_cis`

这个函数根据 `head_dim`、最大位置 `end` 和 `rope_base` 预先计算每个位置、每个维度对应的 `cos` 和 `sin`。

主要流程：

1. 生成不同维度的频率 `freqs`。
2. 如果启用 `rope_scaling`，使用 YaRN 逻辑调整频率，服务于长上下文外推。
3. 用 `torch.outer(t, freqs)` 生成每个位置的旋转角度。
4. 返回 `freqs_cos` 和 `freqs_sin`。

### `apply_rotary_pos_emb`

源码中先定义：

```python
def rotate_half(x):
    return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
```

然后执行：

```python
q_embed = q * cos + rotate_half(q) * sin
k_embed = k * cos + rotate_half(k) * sin
```

这相当于对 Q/K 的 head 向量按位置做旋转，把位置信息编码进注意力计算。

### 关键问题回答

**RoPE 的作用是什么？**

RoPE 把 token 的位置信息注入 Q 和 K，使 attention score 在计算 `Q @ K^T` 时包含相对位置信息。它不是简单把位置向量加到 embedding 上，而是在 Attention 内部对 Q/K 做旋转。

**为什么作用在 Q/K，不作用在 V？**

Attention 权重由 `Q @ K^T` 决定，位置关系应该影响“当前 token 关注哪些历史 token”。V 是被加权汇聚的内容本身，不负责决定注意力权重，因此 RoPE 只作用在 Q/K。

**`cos` 和 `sin` 的用途是什么？**

`cos` 和 `sin` 是每个位置、每个维度的旋转参数。给 Q/K 乘上这些参数后，同一个 token 在不同位置会得到不同方向的 Q/K 表示。

**RoPE 为什么适合 decoder-only 模型？**

decoder-only 模型需要根据当前位置关注历史 token。RoPE 让 Q/K 的点积天然包含相对位置关系，适合自回归场景中的因果注意力。

**为什么长上下文外推和 `rope_theta` 有关？**

`rope_theta` 决定不同维度的旋转频率。上下文变长后，位置角度分布会超出训练时常见范围。调整 `rope_theta` 或使用 YaRN 这类缩放方法，可以让旋转频率在更长序列上更平滑。

## 4. repeat_kv 与 GQA

源码：

```python
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, num_key_value_heads, n_rep, head_dim)
        .reshape(bs, slen, num_key_value_heads * n_rep, head_dim)
    )
```

### 输入输出 shape

输入：

```text
[batch, seq_len, num_key_value_heads, head_dim]
```

输出：

```text
[batch, seq_len, num_key_value_heads * n_rep, head_dim]
```

在默认配置中：

```text
num_attention_heads = 8
num_key_value_heads = 4
n_rep = 8 // 4 = 2
```

所以 K/V 从 4 个头扩展成 8 个头，从而和 Q 的 head 数量对齐。

### MHA / MQA / GQA 对比

| 类型 | Q heads | KV heads | 特点 |
|---|---:|---:|---|
| MHA | 多个 | 与 Q heads 相同 | 表达能力强，但 KV Cache 大 |
| MQA | 多个 | 1 | KV Cache 最小，但可能损失效果 |
| GQA | 多个 | 少量，少于 Q heads | 在效果和推理效率之间折中 |

### 我的理解

`repeat_kv` 本质上不是重新计算 K/V，而是把较少的 K/V head 复制到更多 Q head 上。这样训练和推理时只需要保存较少的 K/V cache，降低显存和带宽开销。

## 5. Attention

源码中的关键层：

```python
self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim, bias=False)
self.k_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
self.v_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, bias=False)
```

MiniMind 的 Attention 同时包含：

- Q/K/V 投影。
- Q/K RMSNorm。
- RoPE。
- KV Cache。
- GQA 的 `repeat_kv`。
- Flash Attention / PyTorch SDPA 快路径。
- 手写 Attention fallback。
- 输出投影 `o_proj`。

### Shape 流程

设：

```text
B = batch size
T = seq_len
H = hidden_size
QH = num_attention_heads
KVH = num_key_value_heads
D = head_dim
```

输入：

```text
x: [B, T, H]
```

线性投影后：

```text
xq: [B, T, QH * D]
xk: [B, T, KVH * D]
xv: [B, T, KVH * D]
```

reshape 后：

```text
xq: [B, T, QH, D]
xk: [B, T, KVH, D]
xv: [B, T, KVH, D]
```

Q/K Norm 后 shape 不变：

```text
xq: [B, T, QH, D]
xk: [B, T, KVH, D]
```

RoPE 后 shape 不变：

```text
xq: [B, T, QH, D]
xk: [B, T, KVH, D]
```

如果有 `past_key_value`，则把历史 K/V 和当前 K/V 在序列维拼接：

```text
xk: [B, past_T + T, KVH, D]
xv: [B, past_T + T, KVH, D]
```

保存 cache：

```text
past_kv = (xk, xv)
```

GQA 复制 K/V 并转置：

```text
xq: [B, QH, T, D]
xk: [B, QH, past_T + T, D]
xv: [B, QH, past_T + T, D]
```

手写 attention 分数：

```text
scores = xq @ xk.transpose(-2, -1) / sqrt(D)
scores: [B, QH, T, past_T + T]
```

softmax 后乘 V：

```text
output: [B, QH, T, D]
```

转回并合并 heads：

```text
output: [B, T, QH * D]
```

输出投影：

```text
output: [B, T, H]
```

### 关键问题回答

**为什么 `head_dim = hidden_size // num_attention_heads`？**

因为多头注意力会把隐藏维度拆成多个 head。每个 head 负责 `head_dim` 维，所有 head 拼接后回到 `hidden_size`。

**为什么 Q 的头数可以和 K/V 不一样？**

GQA 让多个 Q head 共享较少的 K/V head。Q 负责提出查询，K/V 负责被查询和被汇聚。减少 K/V head 可以降低 KV Cache 成本，同时通过复制 K/V 让它们和 Q head 对齐。

**为什么 attention score 是 `[B, heads, T, T]`？**

对于每个 batch、每个 head，当前序列中每个 query token 都要和每个 key token 计算相似度。如果没有 cache，query 长度和 key 长度都是 `T`，所以是 `[B, heads, T, T]`。如果有 cache，则最后一维是 `past_T + T`。

**为什么 Causal Mask 要屏蔽未来 token？**

decoder-only 模型是自回归模型，训练和生成时当前位置只能看见过去和当前位置，不能看未来 token。否则训练时会信息泄漏，模型会学到不符合推理场景的捷径。

**为什么输出最后还要过 `o_proj`？**

多头输出拼接后只是把不同 head 的结果放在一起。`o_proj` 负责重新混合各个 head 的信息，并投影回 `hidden_size`，方便后续残差连接和 FFN 继续处理。

**`past_key_value` 如何减少生成时重复计算？**

自回归生成每次只新增一个 token。如果每次都重新计算整个历史序列的 K/V，会重复计算。`past_key_value` 缓存历史 K/V，新 token 只需要计算自己的 Q/K/V，然后把新 K/V 拼到缓存后面即可。这样每步生成的计算量明显下降。

**Flash Attention 快路径什么时候使用？**

源码中满足以下条件时优先使用 `F.scaled_dot_product_attention`：

- 当前 PyTorch 支持 SDPA。
- `seq_len > 1`。
- 没有需要特殊处理的 `past_key_value`。
- 没有 padding mask，或 attention mask 全为 1。

否则走手写 scores、mask、softmax、乘 V 的路径。

## 6. 今日总结

MiniMind 的核心结构是一个小型 decoder-only Transformer。`MiniMindConfig` 决定模型规模和 Attention 头数；`RMSNorm` 用于稳定 hidden state 尺度；RoPE 把位置信息注入 Q/K；`repeat_kv` 支撑 GQA，把较少的 K/V head 复制到更多 Q head 上；Attention 模块则完成 Q/K/V 投影、RoPE、KV Cache、因果注意力和输出投影。今天最重要的理解是：MiniMind 的 Attention 输出 shape 最终仍回到 `[batch, seq_len, hidden_size]`，这样才能和残差连接以及后续 FFN 对齐。

## 7. 仍需继续理解的问题

1. YaRN 的 `beta_fast`、`beta_slow` 和 ramp 公式如何影响长上下文外推。
2. Q/K RMSNorm 对训练稳定性的具体影响。
3. Flash Attention 和手写 Attention 在显存使用上的差异。
4. KV Cache 在批量推理和流式生成时的具体组织方式。

## 8. Day 2 实验结果与分析

### 8.1 Attention shape 调试结果

运行命令：

```bash
python scripts/study/debug_attention_shapes.py
```

输出：

```text
hidden_states: torch.Size([2, 5, 256])
hidden_size: 256
num_attention_heads: 8
num_key_value_heads: 4
head_dim: 32
cos: torch.Size([5, 32])
sin: torch.Size([5, 32])
attention output: torch.Size([2, 5, 256])
key cache: torch.Size([2, 5, 4, 32])
value cache: torch.Size([2, 5, 4, 32])
```

#### 结果说明

`hidden_states: [2, 5, 256]` 表示本次输入有 2 条样本，每条样本 5 个 token，每个 token 的 hidden state 维度是 256。

`num_attention_heads=8` 且 `head_dim=32`，说明 Q 被拆成 8 个 attention head，每个 head 维度是 32，并且满足：

```text
hidden_size = num_attention_heads * head_dim = 8 * 32 = 256
```

`num_key_value_heads=4` 表示 K/V 只有 4 个 head，而不是 8 个 head。因此当前 Attention 使用的是 GQA。每个 K/V head 会被 2 个 Q head 共享：

```text
n_rep = num_attention_heads / num_key_value_heads = 8 / 4 = 2
```

`cos` 和 `sin` 的 shape 是 `[5, 32]`，表示 RoPE 为当前 5 个位置、每个 head 的 32 个维度提供旋转参数。RoPE 作用在 Q/K 上，shape 与 `seq_len` 和 `head_dim` 对齐。

`attention output: [2, 5, 256]` 表示 Attention 模块输出回到了输入的 hidden size。这个结果很重要，因为 Attention 输出后还要参与残差连接：

```text
x = x + Attention(RMSNorm(x))
```

残差连接要求输入输出 shape 一致，所以 Attention 最终必须回到 `[batch, seq_len, hidden_size]`。

`key cache` 和 `value cache` 的 shape 是 `[2, 5, 4, 32]`，表示缓存中保存的是未经过 `repeat_kv` 扩展前的 K/V。这样做可以节省推理显存，因为只缓存 4 个 K/V head，而不是 8 个 expanded K/V head。

#### 这个实验代表什么

这个实验验证了 MiniMind Attention 的核心 shape 流程：

```text
输入 hidden_states: [B, T, H]
Q heads:           [B, T, QH, D]
KV cache:          [B, T, KVH, D]
输出:              [B, T, H]
```

它说明 GQA 并不会改变最终输出维度，只是在 K/V 的内部表示和缓存上减少 head 数量，从而降低推理阶段的 KV Cache 成本。

### 8.2 参数量统计结果

运行命令：

```bash
python scripts/study/count_model_params.py
```

输出：

```text
{'hidden_size': 256, 'num_hidden_layers': 4, 'num_attention_heads': 4, 'num_key_value_heads': 2} params: 4.98M
{'hidden_size': 512, 'num_hidden_layers': 8, 'num_attention_heads': 8, 'num_key_value_heads': 4} params: 30.03M
{'hidden_size': 768, 'num_hidden_layers': 8, 'num_attention_heads': 12, 'num_key_value_heads': 4} params: 62.34M
```

整理成表：

| hidden_size | layers | attention_heads | kv_heads | 参数量 |
|---:|---:|---:|---:|---:|
| 256 | 4 | 4 | 2 | 4.98M |
| 512 | 8 | 8 | 4 | 30.03M |
| 768 | 8 | 12 | 4 | 62.34M |

#### 结果说明

从 `hidden_size=256`、4 层到 `hidden_size=512`、8 层，参数量从 4.98M 增加到 30.03M，约增加 6 倍。这不是线性增长，因为模型参数量主要来自线性层，而线性层参数通常近似和 `hidden_size^2` 成正比。

从 `hidden_size=512`、8 层到 `hidden_size=768`、8 层，层数不变，但参数量从 30.03M 增加到 62.34M，约增加 2.08 倍。原因是 `hidden_size` 从 512 到 768 增加了 1.5 倍，而许多矩阵参数量近似按平方增长：

```text
(768 / 512)^2 = 1.5^2 = 2.25
```

实际增长略低于 2.25 倍，是因为模型中还有 embedding、norm、GQA 的 K/V 投影等并非完全按同一比例增长的部分。

#### 参数主要来自哪里

MiniMind 的参数主要来自：

1. token embedding / lm head。
2. Attention 中的 `q_proj`、`k_proj`、`v_proj`、`o_proj`。
3. FFN 中的 `gate_proj`、`up_proj`、`down_proj`。
4. 少量 RMSNorm 参数。

其中 FFN 和 Attention 的线性层是每层 Transformer Block 的参数主体。RMSNorm 的参数量很小，例如 hidden size 为 768 时，一个 RMSNorm 只有 768 个参数。

#### 这个实验代表什么

这个实验说明，小模型的规模并不是只由层数决定，`hidden_size` 对参数量影响非常大。扩大 hidden size 会显著增加模型容量、训练显存和计算量。MiniMind-3 约 62M 参数，正好处在“足够展示 LLM 结构，但还能低成本训练和调试”的学习规模。

对后续实验的启发：

- 如果只是调试数据和 loss，优先使用 256 hidden size、4 层的小配置。
- 如果想接近 MiniMind-3 主线结构，可以使用 768 hidden size、8 层配置。
- 不要一开始就追求更大模型，先用小配置验证训练链路更高效。
- 参数量变大不一定让输出立刻变好，数据质量、训练阶段和评测方式同样关键。
