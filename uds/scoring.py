"""Shared S1 and S2 computation for teacher-forced labelled tokens."""

import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from tqdm import tqdm

from .benchmarks import IGNORE_INDEX
from .core import get_patch_hidden_states

VERSION = "pre-final-norm-fp32-v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, payload):
    """Commit complete results atomically so interrupted runs can resume."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    Path(f.name).replace(path)


def load_s1(path, config, indices):
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
        if data["config"] != config:
            return None
        entries = data["entries"]
        if [e["idx"] for e in entries] != list(indices):
            return None
        for e in entries:
            if len(e["scores"]) != len(config["layers"]) or not all(
                math.isfinite(x) for x in [e["full_score"], *e["scores"]]
            ):
                return None
        return entries
    except (ValueError, KeyError, TypeError):
        return None


def erasure(d1, d2, threshold):
    if len(d1) != len(d2):
        raise ValueError("Mismatched S1/S2 layer sets")
    ke = [i for i, v in enumerate(d1) if v > threshold]
    if not ke:
        return None
    return sum(min(d1[i], max(0.0, d2[i])) for i in ke) / sum(d1[i] for i in ke)


def collate(examples, pad_id, device):
    width = max(len(r.input_ids) for r in examples)
    ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    labels = torch.full_like(ids, IGNORE_INDEX)
    attention = torch.zeros_like(ids)
    for i, row in enumerate(examples):
        size = len(row.input_ids)
        ids[i, :size] = torch.tensor(row.input_ids)
        labels[i, :size] = torch.tensor(row.labels)
        attention[i, :size] = 1
    return ids.to(device), attention.to(device), labels.to(device)


def labelled_logprobs(logits, labels):
    """Next-token alignment. Reduce in float32 and give every example equal weight."""
    shifted = labels[:, 1:]
    active = shifted != IGNORE_INDEX
    log_probs = logits[:, :-1][active].float().log_softmax(dim=-1)
    target = log_probs.gather(1, shifted[active].unsqueeze(1))
    scores = torch.zeros_like(shifted, dtype=torch.float32)
    scores[active] = target.squeeze(1)
    return scores.sum(1) / active.sum(1)


def patch_output(output, source, mask):
    hidden = output[0] if isinstance(output, tuple) else output
    patched = torch.where(mask.to(hidden.device).unsqueeze(-1), source.to(hidden), hidden)
    return (patched, *output[1:]) if isinstance(output, tuple) else patched


def _prefix_length(examples):
    """Only share causal positions strictly before the first patched position."""
    end = min(next(i for i, v in enumerate(r.labels) if v != IGNORE_INDEX) - 1 for r in examples)
    for i in range(end):
        if any(r.input_ids[i] != examples[0].input_ids[i] for r in examples[1:]):
            return i
    return end


@torch.inference_mode()
def measure_stage(
    full, source, examples, layers, batch_size, pad_id, *, baseline=False, reuse_prefix=False
):
    """Run one stage. Source and Full always use their own context.

    For long identical demonstrations, optionally reuse Full's unpatched
    attention keys and values. Discard the mutable suffix after every forward.
    """
    for key in ("vocab_size", "num_hidden_layers", "hidden_size"):
        if getattr(source.config, key) != getattr(full.config, key):
            raise ValueError(f"Checkpoints differ in {key}")
    decoder = full.get_decoder()
    prefix_len = _prefix_length(examples) if reuse_prefix else 0
    records = []
    for start in tqdm(range(0, len(examples), batch_size), desc="S1" if baseline else "S2"):
        rows = examples[start : start + batch_size]
        ids, attention, labels = collate(rows, pad_id, full.device)
        cache = None
        if prefix_len:
            cache = decoder(
                input_ids=ids[:, :prefix_len],
                attention_mask=attention[:, :prefix_len],
                use_cache=True,
            ).past_key_values
        suffix = ids[:, prefix_len:]
        labels = labels[:, prefix_len:]
        mask = torch.zeros_like(labels, dtype=torch.bool)
        mask[:, :-1] = labels[:, 1:] != IGNORE_INDEX

        def forward():
            try:
                out = full(
                    input_ids=suffix,
                    attention_mask=attention,
                    past_key_values=cache,
                    use_cache=False,
                )
                return labelled_logprobs(out.logits, labels)
            finally:
                if cache is not None:
                    cache.crop(prefix_len)

        reference = forward() if baseline else None
        # The source is evaluated once on its own complete input. When using
        # a prefix, split prefill identically to Full, including for self-patches.
        source_cache = None
        if prefix_len:
            source_cache = source.get_decoder()(
                input_ids=ids[:, :prefix_len],
                attention_mask=attention[:, :prefix_len],
                use_cache=True,
            ).past_key_values
        hidden = get_patch_hidden_states(source, suffix, attention, past_key_values=source_cache)
        del source_cache
        by_layer = []
        for layer in layers:

            def hook(module, inputs, output):
                return patch_output(output, hidden[layer + 1], mask)

            handle = decoder.layers[layer].register_forward_hook(hook)
            try:
                by_layer.append(forward())
            finally:
                handle.remove()
        hidden = cache = None
        scores = torch.stack(by_layer, dim=1).tolist()
        if baseline:
            reference = reference.tolist()
        for i, row in enumerate(rows):
            entry = {"idx": row.index, "scores": scores[i]}
            if baseline:
                entry["full_score"] = reference[i]
            if not all(math.isfinite(x) for x in scores[i] + [entry.get("full_score", 0.0)]):
                raise ValueError(f"Non-finite log probability at index {row.index}")
            records.append(entry)
    return records
