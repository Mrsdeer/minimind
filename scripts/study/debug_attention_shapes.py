import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from model.model_minimind import Attention, MiniMindConfig, precompute_freqs_cis


def main():
    config = MiniMindConfig(
        hidden_size=256,
        num_attention_heads=8,
        num_key_value_heads=4,
        max_position_embeddings=128,
    )

    attention = Attention(config)

    batch_size = 2
    seq_len = 5
    hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)

    print('hidden_states:', hidden_states.shape)
    print('hidden_size:', config.hidden_size)
    print('num_attention_heads:', config.num_attention_heads)
    print('num_key_value_heads:', config.num_key_value_heads)
    print('head_dim:', config.hidden_size // config.num_attention_heads)

    cos, sin = precompute_freqs_cis(
        dim=config.head_dim,
        end=config.max_position_embeddings,
        rope_base=config.rope_theta,
        rope_scaling=config.rope_scaling,
    )
    position_embeddings = (cos[:seq_len], sin[:seq_len])
    print('cos:', position_embeddings[0].shape)
    print('sin:', position_embeddings[1].shape)

    with torch.no_grad():
        output, past_key_value = attention(
            hidden_states,
            position_embeddings=position_embeddings,
            use_cache=True,
        )

    print('attention output:', output.shape)

    if past_key_value is not None:
        key_cache, value_cache = past_key_value
        print('key cache:', key_cache.shape)
        print('value cache:', value_cache.shape)


if __name__ == '__main__':
    main()
