import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


def count_params(model):
    return sum(param.numel() for param in model.parameters())


def main():
    configs = [
        {'hidden_size': 256, 'num_hidden_layers': 4, 'num_attention_heads': 4, 'num_key_value_heads': 2},
        {'hidden_size': 512, 'num_hidden_layers': 8, 'num_attention_heads': 8, 'num_key_value_heads': 4},
        {'hidden_size': 768, 'num_hidden_layers': 8, 'num_attention_heads': 12, 'num_key_value_heads': 4},
    ]

    for item in configs:
        config = MiniMindConfig(
            hidden_size=item['hidden_size'],
            num_hidden_layers=item['num_hidden_layers'],
            num_attention_heads=item['num_attention_heads'],
            num_key_value_heads=item['num_key_value_heads'],
            vocab_size=6400,
            max_position_embeddings=512,
        )
        model = MiniMindForCausalLM(config)
        params = count_params(model)
        print(item, 'params:', f'{params / 1e6:.2f}M')


if __name__ == '__main__':
    main()
