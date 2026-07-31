import sys
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


def main():
    torch.manual_seed(42)

    config = MiniMindConfig(
        hidden_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=100,
        max_position_embeddings=32,
    )

    model = MiniMindForCausalLM(config)
    model.eval()

    input_ids = torch.tensor([[10, 20, 30, 40, 50]])
    labels = input_ids.clone()

    with torch.no_grad():
        outputs = model(input_ids=input_ids, labels=labels)

    logits = outputs.logits

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    manual_loss = F.cross_entropy(
        shift_logits.view(-1, config.vocab_size),
        shift_labels.view(-1),
    )

    print("input_ids:", input_ids)
    print("labels:", labels)
    print("logits:", logits.shape)
    print("shift_logits:", shift_logits.shape)
    print("shift_labels:", shift_labels)
    print("model loss:", outputs.loss.item())
    print("manual loss:", manual_loss.item())
    print("abs diff:", abs(outputs.loss.item() - manual_loss.item()))


if __name__ == "__main__":
    main()
