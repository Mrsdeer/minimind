# Day 3：MiniMind 完整 Forward

## 今日目标

- 理解 `FeedForward` 的 gated MLP 结构。
- 理解 `MiniMindBlock` 的 Pre-Norm、Attention、FFN 和残差连接。
- 理解 `MiniMindModel` 如何把 token id 变成多层 Transformer hidden states。
- 理解 `MiniMindForCausalLM` 如何把 hidden states 变成 logits，并计算 causal LM loss。

## 1. FeedForward

源码核心：

```python
class FeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig, intermediate_size: int = None):
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
```

### Shape 流程

设：

```text
B = batch size
T = seq_len
H = hidden_size
I = intermediate_size
```

则：

```text
输入 x:                      [B, T, H]
gate_proj(x):                [B, T, I]
act_fn(gate_proj(x)):        [B, T, I]
up_proj(x):                  [B, T, I]
逐元素相乘:                  [B, T, I]
down_proj(...):              [B, T, H]
```

### 关键问题回答

**为什么 `intermediate_size` 通常大于 `hidden_size`？**

FFN 是 Transformer 中提供非线性变换和容量的主要模块。Attention 更偏向在 token 之间交换信息，FFN 则对每个 token 的 hidden state 做更强的特征变换。把维度从 `H` 扩展到更大的 `I`，再压回 `H`，可以提高模型表达能力。

MiniMind 默认：

```python
intermediate_size = ceil(hidden_size * pi / 64) * 64
```

这是一个工程取整策略：让中间层维度大约是 `hidden_size * pi`，并对齐到 64 的倍数，便于计算效率和硬件友好。

**`gate_proj` 和 `up_proj` 为什么都从 `hidden_size` 投到 `intermediate_size`？**

MiniMind 使用的是 gated FFN，类似 SwiGLU 结构。`up_proj(x)` 生成候选特征，`gate_proj(x)` 经激活函数后生成门控权重，两者逐元素相乘：

```text
act(gate_proj(x)) * up_proj(x)
```

这让模型可以动态控制哪些中间特征被保留或放大，而不是普通 MLP 中单纯的线性变换加激活。

**为什么最后要用 `down_proj` 回到 `hidden_size`？**

Transformer Block 有残差连接：

```text
hidden_states = hidden_states + mlp(norm(hidden_states))
```

残差相加要求两边 shape 相同，所以 FFN 最终必须回到 `[B, T, H]`。

**这个结构和普通两层 MLP 有什么区别？**

普通两层 MLP 通常是：

```text
Linear(H -> I) → activation → Linear(I -> H)
```

MiniMind 的 gated FFN 是：

```text
activation(gate_proj) * up_proj → down_proj
```

它多了一条门控分支，可以让模型对中间特征做按元素调制，表达能力更强。

**为什么 FFN 输出 shape 仍然是 `[B, T, H]`？**

因为 FFN 是逐 token 处理 hidden state，不改变 batch 和序列长度；`down_proj` 又把中间维度 `I` 投回 `H`，所以输出仍为 `[B, T, H]`。

## 2. MiniMindBlock

源码核心：

```python
class MiniMindBlock(nn.Module):
    def __init__(self, layer_id: int, config: MiniMindConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        )
        hidden_states += residual
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present_key_value
```

### 执行流程

```text
输入 hidden_states
→ input_layernorm
→ self_attn
→ residual add
→ post_attention_layernorm
→ mlp
→ residual add
→ 输出 hidden_states
```

### Shape 流程

```text
输入:                    [B, T, H]
input_layernorm:          [B, T, H]
self_attn 输出:           [B, T, H]
第一次残差后:             [B, T, H]
post_attention_layernorm: [B, T, H]
mlp 输出:                 [B, T, H]
第二次残差后:             [B, T, H]
```

### 关键问题回答

**为什么 Attention 前要先 Norm？**

MiniMind 使用 Pre-Norm 结构。先 Norm 可以让输入到 Attention 的 hidden state 尺度更稳定，训练深层 Transformer 时更不容易梯度爆炸或不稳定。

**为什么 FFN 前也要 Norm？**

Attention 后的 hidden state 已经经过残差叠加，数值分布可能发生变化。FFN 前再做一次 RMSNorm，可以让 FFN 接收尺度稳定的输入。

**什么是 Pre-Norm Transformer？**

Pre-Norm 指每个子层之前先做归一化：

```text
x = x + Attention(Norm(x))
x = x + FFN(Norm(x))
```

对应的 Post-Norm 是子层和残差之后再 Norm：

```text
x = Norm(x + Attention(x))
x = Norm(x + FFN(x))
```

现代 LLM 多采用 Pre-Norm，因为训练更稳定。

**为什么每个子层后面要残差连接？**

残差连接让模型每一层只需要学习对输入的增量修正，而不是重新生成完整表示。它有两个作用：

1. 保留原始信息，避免层数增加后信息被过度变换。
2. 改善梯度传播，让深层模型更容易训练。

**一个 Block 的输入输出 shape 是否变化？**

不变化。输入和输出都是 `[B, T, H]`。这保证多个 `MiniMindBlock` 可以像积木一样连续堆叠。

## 3. MiniMindModel

源码核心：

```python
self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
self.dropout = nn.Dropout(config.dropout)
self.layers = nn.ModuleList([MiniMindBlock(l, config) for l in range(self.num_hidden_layers)])
self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
freqs_cos, freqs_sin = precompute_freqs_cis(...)
self.register_buffer("freqs_cos", freqs_cos, persistent=False)
self.register_buffer("freqs_sin", freqs_sin, persistent=False)
```

### Forward 流程

```text
input_ids: [B, T]
→ embed_tokens
hidden_states: [B, T, H]
→ dropout
→ 取当前位置 RoPE cos/sin
→ 第 0 层 MiniMindBlock
→ 第 1 层 MiniMindBlock
→ ...
→ final RMSNorm
→ return hidden_states, presents, aux_loss
```

### 关键问题回答

**token id 如何变成向量？**

`input_ids` 是整数 token id，shape 为 `[B, T]`。`embed_tokens` 是一个 embedding table，shape 为 `[vocab_size, hidden_size]`。每个 token id 会索引出一个 hidden vector，因此：

```text
input_ids:     [B, T]
embed_tokens:  [vocab_size, H]
hidden_states: [B, T, H]
```

**`embed_tokens` 的参数量怎么算？**

参数量等于：

```text
vocab_size * hidden_size
```

以默认配置 `vocab_size=6400`、`hidden_size=768` 为例：

```text
6400 * 768 = 4,915,200
```

约 4.9M 参数。

**为什么 position embedding 不是普通 embedding table？**

MiniMind 不使用可学习的绝对位置 embedding，而是预计算 RoPE 的 `cos/sin`。RoPE 不是加到 token embedding 上，而是在 Attention 中作用于 Q/K。这样 attention score 可以直接包含相对位置信息。

**`precompute_freqs_cis` 在哪里使用？**

它在 `MiniMindModel.__init__` 中被调用，用于预计算 `freqs_cos` 和 `freqs_sin`，并通过 `register_buffer` 注册到模型中。forward 时根据 `start_pos` 和当前 `seq_length` 切片：

```python
position_embeddings = (
    self.freqs_cos[start_pos:start_pos + seq_length],
    self.freqs_sin[start_pos:start_pos + seq_length]
)
```

然后传给每一层 `MiniMindBlock`。

**多层 `MiniMindBlock` 如何串起来？**

`self.layers` 是一个 `ModuleList`，里面有 `num_hidden_layers` 个 `MiniMindBlock`。forward 中依次执行：

```python
for layer, past_key_value in zip(self.layers, past_key_values):
    hidden_states, present = layer(...)
    presents.append(present)
```

每一层输入输出 shape 都是 `[B, T, H]`，所以上一层输出可以直接作为下一层输入。

**最后的 `norm` 有什么作用？**

多层 Transformer Block 之后，hidden state 的数值分布可能发生变化。最后的 RMSNorm 把最终 hidden state 稳定到合适尺度，再交给 `lm_head` 预测词表 logits。

**`past_key_values` 如何在多层之间传递？**

`past_key_values` 是按层组织的缓存列表。每一层都有自己的 K/V cache：

```text
past_key_values[layer_id] = (key_cache, value_cache)
```

如果没有传入缓存，源码会初始化：

```python
past_key_values = [None] * len(self.layers)
```

每一层 forward 返回 `present`，最终组成 `presents` 返回给上层。生成下一个 token 时，这些 cache 会作为新的 `past_key_values` 传回来，从而避免重复计算历史 token 的 K/V。

**`start_pos` 的作用是什么？**

当有 cache 时，当前输入可能只是新增 token。`start_pos` 表示历史缓存长度，用它切 RoPE 的 `cos/sin`，可以确保新 token 使用正确的位置编码。

## 4. MiniMindForCausalLM

源码核心：

```python
self.model = MiniMindModel(self.config)
self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
if self.config.tie_word_embeddings:
    self.model.embed_tokens.weight = self.lm_head.weight
```

forward 核心：

```python
hidden_states, past_key_values, aux_loss = self.model(...)
logits = self.lm_head(hidden_states[:, slice_indices, :])
if labels is not None:
    x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
    loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
```

### Forward 流程

```text
input_ids: [B, T]
→ MiniMindModel
hidden_states: [B, T, H]
→ lm_head
logits: [B, T, vocab_size]
→ shift logits / labels
→ cross entropy loss
```

### 关键问题回答

**`MiniMindModel` 输出的 hidden state 如何变成 vocab logits？**

`MiniMindModel` 输出每个位置的 hidden state，shape 是 `[B, T, H]`。`lm_head` 是线性层：

```text
[H] → [vocab_size]
```

作用到每个 token 位置后得到：

```text
logits: [B, T, vocab_size]
```

每个位置的 `logits` 表示模型对下一个 token 的词表打分。

**`lm_head` 的 shape 是什么？**

`lm_head = nn.Linear(hidden_size, vocab_size, bias=False)`，权重 shape 是：

```text
[vocab_size, hidden_size]
```

如果 `tie_word_embeddings=True`，`lm_head.weight` 和 `embed_tokens.weight` 共享同一组参数，可以减少参数量，也让输入词向量和输出分类器在同一语义空间中对齐。

**logits 的 shape 是什么？**

默认 `logits_to_keep=0` 时，`slice(-0, None)` 等价于保留全部位置，所以 logits 是：

```text
[B, T, vocab_size]
```

如果推理时只关心最后一个 token，可以通过 `logits_to_keep` 减少输出位置，从而节省计算和显存。

**labels 的 shape 是什么？**

训练时 `labels` 通常和 `input_ids` shape 一致：

```text
labels: [B, T]
```

其中不需要参与 loss 的 token 可以设为 `-100`，因为源码中 `cross_entropy` 使用了：

```python
ignore_index=-100
```

这对 SFT 的 assistant-only loss 很重要。

**Causal LM loss 是如何计算的？**

源码中执行：

```python
x = logits[..., :-1, :]
y = labels[..., 1:]
loss = cross_entropy(x, y)
```

这表示第 `t` 个位置的 logits 用来预测第 `t+1` 个 token。

例如：

```text
input_ids: [10, 20, 30, 40]
logits[0] 预测 20
logits[1] 预测 30
logits[2] 预测 40
```

最后一个位置没有下一个 token 可预测，所以被丢弃；第一个 label 没有被预测，所以 labels 从第二个 token 开始。

**为什么 logits 通常是 `[B, T, vocab_size]`？**

因为模型要在每个序列位置都给出一个对整个词表的分布。每个位置都要回答：下一个 token 最可能是谁？

**为什么训练目标是预测下一个 token？**

decoder-only 语言模型是自回归模型。它学习的是：

```text
P(x_t | x_0, x_1, ..., x_{t-1})
```

也就是根据前文预测下一个 token。预训练、SFT 本质上都建立在这个 causal LM loss 上，只是数据格式和 mask 方式不同。

## 5. 四个模块串起来

完整链路：

```text
input_ids [B, T]
→ embed_tokens [B, T, H]
→ MiniMindBlock × N [B, T, H]
→ final RMSNorm [B, T, H]
→ lm_head [B, T, vocab_size]
→ shift logits / labels
→ causal LM loss
```

### 我的理解

1. `FeedForward` 负责对每个 token 的 hidden state 做非线性特征变换。
2. `MiniMindBlock` 把 Attention 和 FFN 组合成一个可堆叠的 Transformer 层。
3. `MiniMindModel` 负责 embedding、多层 block、RoPE 位置参数、KV cache 和最终 norm。
4. `MiniMindForCausalLM` 在 `MiniMindModel` 外面加了 `lm_head` 和 causal LM loss，使模型可以用于预训练和 SFT。
5. 只要理解了 logits 与 labels 的 shift，就能理解后续预训练和 SFT 的 loss 是怎么来的。

## 6. 仍需通过实验验证

- 完整 forward 中 `past_key_values` 的每层 cache shape。
- `outputs.logits` 与 `labels` shift 后的 loss 是否和手动 `cross_entropy` 一致。
- `ignore_index=-100` 如何让 SFT 只训练 assistant token。

## 7. Day 3 实验结果与分析

### 7.1 完整 forward 实验

运行命令：

```bash
python scripts/study/debug_full_model_forward.py
```

输出：

```text
input_ids: torch.Size([2, 6])
labels: torch.Size([2, 6])
loss: 9.076494216918945
logits: torch.Size([2, 6, 6400])
num layers cache: 2
layer0 key cache: torch.Size([2, 6, 2, 64])
layer0 value cache: torch.Size([2, 6, 2, 64])
```

#### 结果说明

`input_ids: [2, 6]` 表示输入 batch 中有 2 条样本，每条样本长度为 6 个 token。此时 token 仍然是整数 id，还不是向量。

`labels: [2, 6]` 和 `input_ids` shape 一样，说明这次实验采用了标准 causal LM 训练形式：输入序列本身也作为预测目标，只是在计算 loss 时会进行 shift。

`logits: [2, 6, 6400]` 表示模型在每个 batch、每个位置都输出一个长度为 `vocab_size=6400` 的词表打分。也就是说，每个位置都会预测“下一个 token 可能是谁”。

`loss: 9.076494216918945` 是随机初始化模型在随机 token 上的交叉熵损失。由于脚本没有固定随机种子，重新运行时 loss 可能略有不同；这个值本身不代表模型能力，只说明完整链路可以跑通：

```text
input_ids → embedding → transformer blocks → final norm → lm_head → logits → loss
```

`num layers cache: 2` 说明当前配置中 `num_hidden_layers=2`，所以返回了 2 层 KV cache。每一层 Transformer Block 都有自己独立的 K/V 缓存。

`layer0 key cache: [2, 6, 2, 64]` 和 `layer0 value cache: [2, 6, 2, 64]` 的含义是：

```text
batch_size = 2
seq_len = 6
num_key_value_heads = 2
head_dim = hidden_size / num_attention_heads = 256 / 4 = 64
```

因此 cache shape 是：

```text
[B, T, KVH, head_dim] = [2, 6, 2, 64]
```

这个结果再次验证：MiniMind 的 cache 保存的是未经过 `repeat_kv` 的 K/V，而不是扩展后的 Q heads 数量。这样可以节省推理显存。

#### 这个实验代表什么

这个实验验证了完整 decoder-only 模型的一次 forward：

```text
input_ids:      [B, T]
embedding:      [B, T, H]
blocks:         [B, T, H]
lm_head:        [B, T, vocab_size]
loss:           scalar
past_key_values: 每层一组 K/V cache
```

它说明 `MiniMindForCausalLM` 已经不仅是 backbone，而是一个可训练的语言模型：只要传入 `labels`，就能计算 causal LM loss。

### 7.2 Causal LM loss shift 实验

运行命令：

```bash
python scripts/study/debug_causal_lm_loss.py
```

输出：

```text
input_ids: tensor([[10, 20, 30, 40, 50]])
labels: tensor([[10, 20, 30, 40, 50]])
logits: torch.Size([1, 5, 100])
shift_logits: torch.Size([1, 4, 100])
shift_labels: tensor([[20, 30, 40, 50]])
model loss: 4.526573657989502
manual loss: 4.526573657989502
abs diff: 0.0
```

#### 结果说明

输入序列是：

```text
[10, 20, 30, 40, 50]
```

模型输出 `logits: [1, 5, 100]`，表示 batch size 为 1，序列长度为 5，词表大小为 100。每个位置都会输出一个 100 维词表分布。

但是 causal LM 的训练目标不是让位置 `t` 预测自己，而是让位置 `t` 预测下一个 token。因此源码中会 shift：

```python
x = logits[..., :-1, :]
y = labels[..., 1:]
```

对应关系是：

```text
logits[0] 预测 20
logits[1] 预测 30
logits[2] 预测 40
logits[3] 预测 50
```

所以实验中的：

```text
shift_logits: [1, 4, 100]
shift_labels: [[20, 30, 40, 50]]
```

这是正确的。最后一个位置的 logits 被丢掉，因为它没有下一个 token 可预测；第一个 label `10` 也不会作为目标，因为没有前一个位置来预测它。

`model loss` 和 `manual loss` 完全相同，`abs diff=0.0`，说明我们手动写的 cross entropy 和 MiniMind 源码里的 loss 计算完全一致。

#### 这个实验代表什么

这个实验验证了 decoder-only causal LM 最核心的训练机制：

```text
输入一整段 token
→ 每个位置输出下一个 token 的分布
→ logits 左移一位或 labels 右移一位
→ 用 cross entropy 学习 next-token prediction
```

这也是后续理解预训练和 SFT 的基础：

- 预训练：通常所有有效 token 都参与 next-token loss。
- SFT：仍然是 next-token loss，但会用 `-100` 或 mask 屏蔽 user/prompt 部分，只训练 assistant 回答。
- DPO：不再直接只看单条序列的交叉熵，而是比较 chosen/rejected 在 policy 和 reference 下的序列 log probability。

### 7.3 今日实验结论

1. `MiniMindForCausalLM` 的 forward 已经串起完整语言模型链路。
2. `logits` 的最后一维等于词表大小，代表每个位置对下一个 token 的打分。
3. `past_key_values` 是按层保存的，每层都有自己的 K/V cache。
4. MiniMind 的 KV cache shape 是 `[B, T, KV_heads, head_dim]`，这体现了 GQA 的显存节省。
5. causal LM loss 的 shift 逻辑已验证：`logits[..., :-1, :]` 对应 `labels[..., 1:]`。
6. 手动 loss 与模型 loss 完全一致，说明我已经理解 MiniMind 中 causal LM loss 的计算方式。
