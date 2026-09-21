"""Indexed input records and the frozen thirteen-bucket sampler."""
from __future__ import annotations
import array, bisect, json, os
from pathlib import Path
from . import tokens as common

class IndexedChatDataset:
    """Map-style JSONL dataset backed by uint64 byte-offset sidecars."""

    def __init__(self, release_root: Path, tokenizer: object, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.paths: list[Path] = []
        self.indices: list[object] = []
        self.cumulative = [0]
        self.bucket_indices: dict[str, array.array] = {}
        self._handles: dict[str, object] = {}
        for mode in ("de_novo", "edit"):
            for path in sorted((release_root / mode).glob("*.jsonl")):
                index = path.with_suffix(".idx")
                if not index.is_file() or index.stat().st_size % 8:
                    raise ValueError(f"missing or invalid index: {index}")
                import numpy as np

                offsets = np.memmap(index, dtype="<u8", mode="r")
                self.paths.append(path)
                self.indices.append(offsets)
                base_index = self.cumulative[-1]
                with path.open(encoding="utf-8") as handle:
                    for local_index, line in enumerate(handle):
                        row = json.loads(line)
                        bucket = f"{row['task_mode']}:{row['property_count']}p"
                        self.bucket_indices.setdefault(bucket, array.array("Q")).append(
                            base_index + local_index
                        )
                self.cumulative.append(self.cumulative[-1] + len(offsets))
        if not self.paths or not self.cumulative[-1]:
            raise ValueError(f"no indexed release shards under {release_root}")
        expected = {
            *{f"de_novo:{count}p" for count in range(2, 8)},
            *{f"edit:{count}p" for count in range(1, 8)},
        }
        if set(self.bucket_indices) != expected:
            raise ValueError(
                f"task buckets differ: expected={sorted(expected)} actual={sorted(self.bucket_indices)}"
            )

    def __len__(self) -> int:
        return self.cumulative[-1]

    def _row(self, index: int) -> dict[str, object]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        shard = bisect.bisect_right(self.cumulative, index) - 1
        local_index = index - self.cumulative[shard]
        path = self.paths[shard]
        key = f"{os.getpid()}:{path}"
        handle = self._handles.get(key)
        if handle is None:
            handle = path.open("rb")
            self._handles[key] = handle
        handle.seek(int(self.indices[shard][local_index]))
        return json.loads(handle.readline())

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self._row(index)
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) != 3:
            raise ValueError(f"invalid messages at dataset index {index}")
        full_ids = common.input_id_list(
            self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=False,
            )
        )
        prompt_ids = common.input_id_list(
            self.tokenizer.apply_chat_template(
                messages[:-1], tokenize=True, add_generation_prompt=True,
            )
        )
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_id is not None and (not full_ids or full_ids[-1] != eos_id):
            full_ids.append(int(eos_id))
        full_ids = full_ids[: self.max_length]
        mask_length = min(common.common_prefix_length(full_ids, prompt_ids), len(full_ids))
        labels = [-100] * mask_length + full_ids[mask_length:]
        if not any(label != -100 for label in labels):
            raise ValueError(f"assistant target truncated at dataset index {index}")
        return {
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
            "row_index": index,
        }

class TaskBalancedSampler:
    """Deterministic, task-homogeneous batches with equal task counts."""

    def __init__(self, dataset: IndexedChatDataset, seed: int, batch_size: int = 1):
        self.dataset = dataset
        self.seed = seed
        self.batch_size = batch_size
        self.keys = sorted(dataset.bucket_indices)
        available_per_bucket = min(len(dataset.bucket_indices[key]) for key in self.keys)
        self.per_bucket = available_per_bucket - (available_per_bucket % self.batch_size)
        if not self.per_bucket:
            raise ValueError("physical batch size exceeds the smallest task bucket")

    def __len__(self) -> int:
        return self.per_bucket * len(self.keys)

    def __iter__(self):
        import torch

        generator = torch.Generator()
        generator.manual_seed(self.seed)
        permutations = {
            key: torch.randperm(len(self.dataset.bucket_indices[key]), generator=generator)[: self.per_bucket]
            for key in self.keys
        }
        for start in range(0, self.per_bucket, self.batch_size):
            for key in self.keys:
                for position in range(start, start + self.batch_size):
                    local = int(permutations[key][position])
                    yield int(self.dataset.bucket_indices[key][local])
