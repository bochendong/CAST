"""Completion-only tokenization and right padding."""
from typing import Mapping, Sequence

def common_prefix_length(left: Sequence[int], right: Sequence[int]) -> int:
    count = 0
    for left_id, right_id in zip(left, right):
        if int(left_id) != int(right_id):
            break
        count += 1
    return count

def input_id_list(value: object) -> list[int]:
    if isinstance(value, Mapping):
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list) and value and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"Unsupported tokenizer output: {type(value).__name__}")
    return [int(item) for item in value]

class CompletionCollator:
    def __init__(self, tokenizer: object):
        self.pad_token_id = int(tokenizer.pad_token_id)

    def __call__(self, features: Sequence[dict[str, list[int]]]):
        import torch

        max_length = max(len(item["input_ids"]) for item in features)
        input_ids = []
        attention_mask = []
        labels = []
        for item in features:
            padding = max_length - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [self.pad_token_id] * padding)
            attention_mask.append(item["attention_mask"] + [0] * padding)
            labels.append(item["labels"] + [-100] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
