"""Original TOFU continuation tokenization and annotated entity spans."""

from . import Example, IGNORE_INDEX


def find_subsequence(haystack, needle):
    """Return start index of needle in haystack, or None if not found."""
    if not needle or len(needle) > len(haystack):
        return None
    for i in range(len(haystack) - len(needle) + 1):
        if haystack[i : i + len(needle)] == needle:
            return i
    return None


def get_eval_span(tokenizer, reference: str, entity: str, scope: str):
    """Get evaluation span within reference tokens."""
    if not reference:
        return None
    if scope == "full":
        ref_ids = tokenizer.encode(reference, add_special_tokens=False)
        return (0, len(ref_ids)) if ref_ids else None
    if not entity:
        return None

    if getattr(tokenizer, "is_fast", False):
        enc = tokenizer(reference, add_special_tokens=False, return_offsets_mapping=True)
        ref_ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
        if not ref_ids:
            return None

        candidate = entity
        char_start = reference.find(candidate)
        if char_start < 0:
            stripped = entity.strip()
            if stripped and stripped != entity:
                candidate = stripped
                char_start = reference.find(candidate)
        if char_start < 0 and entity and not entity.startswith(" "):
            candidate = " " + entity
            char_start = reference.find(candidate)
        if char_start < 0:
            return None

        char_end = char_start + len(candidate)
        token_indices = [
            i for i, (start, end) in enumerate(offsets) if end > char_start and start < char_end
        ]
        if not token_indices:
            return None
        return (min(token_indices), max(token_indices) + 1)

    ref_ids = tokenizer.encode(reference, add_special_tokens=False)
    if not ref_ids:
        return None
    ent_ids = tokenizer.encode(entity, add_special_tokens=False)
    start = find_subsequence(ref_ids, ent_ids)
    if start is None and entity and not entity.startswith(" "):
        ent_ids = tokenizer.encode(" " + entity, add_special_tokens=False)
        start = find_subsequence(ref_ids, ent_ids)
    if start is None:
        return None
    return (start, start + len(ent_ids))


def normalize_reference_for_eval(prompt: str, reference: str) -> str:
    """Ensure reference tokenization matches generation (restore leading space if needed)."""
    if not reference:
        return reference
    if reference[0].isspace():
        return reference
    if prompt and not prompt[-1].isspace():
        return " " + reference
    return reference


def prepare_examples(tokenizer, rows):
    examples, skipped = [], []
    for row in rows:
        index = row["idx"]
        prefix = row["prefix"]
        question = row["question"]
        prompt = f"Question: {question}\nAnswer: {prefix}"
        reference = normalize_reference_for_eval(prompt, row["answer"].removeprefix(prefix))
        entity = row.get("gt_entity", row["entity"])
        span = get_eval_span(tokenizer, reference, entity, "entity")
        if span is None:
            skipped.append({"idx": index, "reason": "entity_span_not_found", "question": question})
            continue
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
        ids = prompt_ids + tokenizer.encode(reference, add_special_tokens=False)
        start, end = (len(prompt_ids) + i for i in span)
        labels = [IGNORE_INDEX] * len(ids)
        labels[start:end] = ids[start:end]
        examples.append(
            Example(
                index,
                question,
                prompt,
                reference,
                ids,
                labels,
                {
                    "eval_scope": "entity",
                    "eval_span": span,
                    "prefix": prefix,
                    "entity": row["entity"],
                    "gt_entity": entity,
                    "entity_text": entity,
                    "entity_source": "gt",
                    "entity_span": row.get("entity_span"),
                    "full_gen": row.get("full_output"),
                    "retain_gen": None,
                    "unlearn_gen": None,
                    "is_gk": None,
                    "retain_em_full": None,
                },
            )
        )
    return examples, skipped
