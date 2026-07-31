import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


def main():
    config = MiniMindConfig(
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=6400,
        max_position_embeddings=128,
    )

    model = MiniMindForCausalLM(config)
    model.eval()

    batch_size = 2
    seq_len = 6

    input_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(batch_size, seq_len),
    )

    labels = input_ids.clone()

    with torch.no_grad():
        outputs = model(input_ids=input_ids, labels=labels, use_cache=True)

    print("input_ids:", input_ids.shape)
    print("labels:", labels.shape)
    print("loss:", outputs.loss.item())
    print("logits:", outputs.logits.shape)

    if outputs.past_key_values is not None:
        print("num layers cache:", len(outputs.past_key_values))
        first_key, first_value = outputs.past_key_values[0]
        print("layer0 key cache:", first_key.shape)
        print("layer0 value cache:", first_value.shape)


if __name__ == "__main__":
    main()
