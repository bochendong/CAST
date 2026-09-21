"""One sampled output per request. Shared by generation and paper exporters.

The explicit top-k and repetition penalty match the previously effective Qwen
settings; they must not depend on a checkpoint's generation_config.json.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

DECODING_PROTOCOL = "molprogram_sampled_raw1_v2"
SEED = 36051
BATCH_SIZE = 8
MODE_OFFSETS = {"de_novo": 0, "edit": 100000}
GENERATION = dict(
    do_sample=True, temperature=0.8, top_p=0.95, top_k=50,
    repetition_penalty=1.05, num_beams=1, num_return_sequences=1,
    max_new_tokens=128,
)


def sampling_manifest(seed=SEED, batch_size=BATCH_SIZE):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return {
        "decoding_protocol": DECODING_PROTOCOL, **GENERATION,
        "seed": seed, "batch_size": batch_size, "padding_side": "left",
        "seed_strategy": "seed + mode_offset + batch_start",
        "mode_offsets": MODE_OFFSETS.copy(),
    }


def require_sampling(sampling, *, seed=None, batch_size=BATCH_SIZE):
    if not isinstance(sampling, dict) or "seed" not in sampling:
        raise ValueError("missing sampled Raw@1 decoding provenance; regenerate outputs")
    expected = sampling_manifest(sampling["seed"] if seed is None else seed, batch_size)
    if sampling != expected:
        raise ValueError("sampled Raw@1 decoding mismatch; regenerate, do not relabel old outputs")
    return sampling


def sha256(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def request_key(row):
    identity = str(row.get("condition_id") or row.get("sample_id") or "")
    mode = row.get("task_mode")
    if not identity or mode not in MODE_OFFSETS:
        raise ValueError("request must have a nonempty ID and a supported task_mode")
    return mode, identity


def require_exact_requests(rows, references):
    expected = [request_key(row) for row in references]
    actual = [request_key(row) for row in rows]
    if len(set(expected)) != len(expected):
        raise ValueError("duplicate frozen requests")
    if len(actual) != len(expected) or len(set(actual)) != len(actual) or set(actual) != set(expected):
        raise ValueError("Raw@1 requires exactly one output for every frozen request")


def generate_texts(model, tokenizer, rows, *, seed, batch_size, mode_offset, before_batch=None):
    import torch
    from transformers import GenerationConfig

    sampling_manifest(seed, batch_size)
    if mode_offset not in MODE_OFFSETS.values():
        raise ValueError("unsupported Raw@1 mode offset")
    modes = {row["task_mode"] for row in rows}
    if any(MODE_OFFSETS[mode] != mode_offset for mode in modes):
        raise ValueError("Raw@1 batches must contain one task mode with its fixed seed offset")
    # Start from library defaults, not mutable checkpoint decoding defaults.
    config = GenerationConfig(
        **GENERATION, pad_token_id=tokenizer.pad_token_id,
        bos_token_id=model.generation_config.bos_token_id,
        eos_token_id=model.generation_config.eos_token_id,
    )
    tokenizer.padding_side = "left"
    outputs = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        if any(any(msg["role"] == "assistant" for msg in row["messages"]) for row in batch):
            raise ValueError("generation gate contains an assistant target")
        prompts = [tokenizer.apply_chat_template(row["messages"], tokenize=False,
                   add_generation_prompt=True) for row in batch]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        if before_batch is not None:
            before_batch(batch)
        offset = encoded["input_ids"].shape[1]
        torch.manual_seed(seed + mode_offset + start)
        with torch.no_grad():
            generated = model.generate(**encoded, generation_config=config)
        if len(generated) != len(batch):
            raise ValueError("model returned more or fewer than one output per request")
        outputs.extend(tokenizer.decode(ids[offset:], skip_special_tokens=True).strip()
                       for ids in generated)
        print(f"[raw1] {min(start + batch_size, len(rows))}/{len(rows)}", flush=True)
    return outputs


def load_policy(base_model, adapter_dir):
    import peft
    import torch
    import transformers

    config = transformers.AutoConfig.from_pretrained(base_model, local_files_only=True)
    loader = (transformers.AutoModelForCausalLM
              if type(config) in transformers.AutoModelForCausalLM._model_mapping
              else transformers.AutoModelForImageTextToText)
    tokenizer = transformers.AutoTokenizer.from_pretrained(base_model, use_fast=True, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    base = loader.from_pretrained(base_model, config=config, dtype=torch.bfloat16,
                                 low_cpu_mem_usage=True, local_files_only=True)
    model = peft.PeftModel.from_pretrained(base, adapter_dir).cuda().eval()
    model.config.use_cache = True
    return model, tokenizer
