"""Batch helpers used by TOFU component and representation experiments."""

import torch

from .benchmarks import IGNORE_INDEX
from .scoring import labelled_logprobs, patch_output


def _gather_token_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Return log-prob for each label token. logits: [B, T, V], labels: [B, T]."""
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    return torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)


def _prepare_batch_inputs(batch_ctxs, tokenizer, device):
    """Prepare padded batch tensors and per-example metadata."""
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    full_ids_list = [ctx["prompt_ids"] + ctx["ref_ids"] for ctx in batch_ctxs]
    lengths = [len(x) for x in full_ids_list]
    max_len = max(lengths)
    batch_size = len(batch_ctxs)

    input_ids = torch.full((batch_size, max_len), pad_id, device=device, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), device=device, dtype=torch.long)

    labels = torch.full_like(input_ids, IGNORE_INDEX)
    patch_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for i, ids in enumerate(full_ids_list):
        input_ids[i, : len(ids)] = torch.tensor(ids, device=device, dtype=torch.long)
        attention_mask[i, : len(ids)] = 1
        ctx = batch_ctxs[i]
        # The component experiment stores predictor positions, whereas the
        # shared log-probability helper expects unshifted target labels.
        targets = slice(ctx["eval_start"] + 1, ctx["eval_end"] + 1)
        labels[i, targets] = input_ids[i, targets]
        patch_mask[i, ctx["patch_start"] : ctx["patch_end"]] = True

    meta = {
        "lengths": lengths,
        "labels": labels,
        "patch_mask": patch_mask,
        "start": [ctx["start"] for ctx in batch_ctxs],
        "patch_start": [ctx["patch_start"] for ctx in batch_ctxs],
        "patch_end": [ctx["patch_end"] for ctx in batch_ctxs],
        "eval_start": [ctx["eval_start"] for ctx in batch_ctxs],
        "eval_end": [ctx["eval_end"] for ctx in batch_ctxs],
        "eval_ref_ids": [ctx["eval_ref_ids"] for ctx in batch_ctxs],
    }
    return input_ids, attention_mask, meta


def compute_logprob_teacher_forcing_baseline_batch_with_inputs(
    model,
    input_ids,
    attention_mask,
    meta,
):
    """Batch baseline log-prob (no patching) using pre-built inputs."""
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask, use_cache=False)

    return labelled_logprobs(outputs.logits, meta["labels"]).tolist()


def compute_logprob_teacher_forcing_layer_batch_with_inputs(
    target_model,
    input_ids,
    attention_mask,
    meta,
    source_hidden_layer,
    layer: int,
    patch_scope: str = "span",
):
    """Batch log-prob with layer patching using precomputed source hidden states."""
    mask = meta["patch_mask"]
    if patch_scope == "boundary":
        mask = torch.zeros_like(mask)
        mask[range(len(input_ids)), meta["start"]] = True

    def hook(module, inputs, output):
        return patch_output(output, source_hidden_layer, mask)

    handle = target_model.get_decoder().layers[layer].register_forward_hook(hook)
    try:
        return compute_logprob_teacher_forcing_baseline_batch_with_inputs(
            target_model, input_ids, attention_mask, meta
        )
    finally:
        handle.remove()


def build_logprob_ctx(tokenizer, prompt: str, reference: str, eval_span, patch_scope: str):
    """Build context dict for batched log-prob evaluation."""
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
    ref_ids = tokenizer.encode(reference, add_special_tokens=False)
    if len(ref_ids) == 0:
        return None

    prompt_len = len(prompt_ids)
    start = max(prompt_len - 1, 0)
    end = start + len(ref_ids)

    eval_start = start
    eval_end = end
    eval_ref_ids = ref_ids
    if eval_span is not None:
        span_start, span_end = eval_span
        eval_start = start + span_start
        eval_end = start + span_end
        eval_ref_ids = ref_ids[span_start:span_end]

    patch_start = start
    patch_end = end
    if patch_scope == "span" and eval_span is not None:
        patch_start = eval_start
        patch_end = eval_end

    return {
        "prompt_ids": prompt_ids,
        "ref_ids": ref_ids,
        "start": start,
        "patch_start": patch_start,
        "patch_end": patch_end,
        "eval_start": eval_start,
        "eval_end": eval_end,
        "eval_ref_ids": eval_ref_ids,
    }
