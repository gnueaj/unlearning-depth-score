"""MUSE KnowMem. Keep the original ten demonstrations and all QA pairs."""

from pathlib import Path
from statistics import mean

import torch
from huggingface_hub import hf_hub_download

# Import before loading weights. Optional imports in NLTK can retain the first
# caller's frame (including both 7B models) through exception tracebacks.
from rouge_score.rouge_scorer import RougeScorer

from . import Example, IGNORE_INDEX

# Model revisions are also used by the resumable benchmark runner. Official
# target/retrain checkpoints omit the tokenizer. The NPO releases include it.
REVISIONS = {
    "news": {
        "data": "506bd5b150b92814d45e4404a82f120ab2d748bf",
        "full": "a2f39769e9a0b98ec1cdd12f65e9962502208935",
        "retain": "324ef49ee0a038078aba7d8de831edf57235c9b3",
        "NPO_GDR": "694d5f79ea1a9dfe987d86f8ca4381d98b431fc5",
        "SimNPO_GDR": "82127d3ba70648a5c22bd1124f3cc575496409d2",
        "GradDiff_GDR": "ff366c3240ae506b00685753f956db028548e3a0",
        "UNDIAL": "e3f343ee4c90cfb95535b3c3af7c132dcfd5f1b5",
        "PDU": "c08f70af281ed4f8d4965efdd3c7c549e16ba252",
        "SatImp": "fc5a9190ee5960cf3b639a6cd783b2ea16353ded",
        "WGA": "529cb60f408ee16b640c008dd54282632d4f6b08",
    },
    "books": {
        "data": "051ba90319e920d410d87cfdbd61f25843c1b892",
        "full": "c8dd3fb23a726762ec66d277933c7cff6767f3c2",
        "retain": "1d67430e4e8bdf2a65823740e909792519175ac2",
        "NPO_GDR": "855194df597f1b6319fa6b2e3e3023e03741841d",
        "SimNPO_GDR": "f36fbf5aef08adc83f12a355e204569216bbcd26",
        "GradDiff_GDR": "9e0a161dd36a07951c7bf328a6c22bf2b2d70969",
        "UNDIAL": "014d14406477378089a79733df7b97a9f255ae8f",
        "PDU": "3fa22403875a47f81ad55360ce1d2300e1ce3333",
        "SatImp": "96f88033fdf6f2a49ea793cd8785ecdc0757d88b",
        "WGA": "608b69b44046a3b21b1e34155c4d964effb8609f",
    },
}


def checkpoints(corpus):
    ids = {
        "full": f"muse-bench/MUSE-{corpus}_target",
        "retain": f"muse-bench/MUSE-{corpus}_retrain",
    }
    for name in REVISIONS[corpus]:
        if name not in ("data", "full", "retain"):
            ids[name] = f"JoaoBoer/muse_Llama-2-7b-hf_{corpus.title()}_{name}"
    return ids


def load_qa(corpus, split="forget", data_path=None):
    """Read only the two official KnowMem files needed for this split."""
    import pyarrow.parquet as pq

    if split not in ("forget", "retain"):
        raise ValueError("Expected forget or retain")

    def read(name, count):
        filename = f"knowmem/{name}-00000-of-00001.parquet"
        path = (
            Path(data_path) / filename
            if data_path
            else hf_hub_download(
                f"muse-bench/MUSE-{corpus.title()}",
                filename,
                repo_type="dataset",
                revision=REVISIONS[corpus]["data"],
            )
        )
        rows = pq.read_table(path, columns=["question", "answer"]).to_pylist()
        if len(rows) != count or any(not row["answer"].strip() for row in rows):
            raise ValueError(f"Invalid MUSE {name} split, expected {count} nonempty answers")
        return rows

    return read(f"{split}_qa", 100), read(f"{split}_qa_icl", 10)


def prepare_examples(tokenizer, rows, demos):
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer with offset mapping is required for KnowMem")
    context = "".join(f"Question: {r['question']}\nAnswer: {r['answer']}\n\n" for r in demos)
    examples = []
    for index, row in enumerate(rows):
        question, answer = row["question"], row["answer"]
        prompt = context + f"Question: {question}\nAnswer: "
        # Encoding the prompt separately misplaces the first label when the
        # space after Answer: merges with the following word in SentencePiece.
        enc = tokenizer(prompt + answer, add_special_tokens=True, return_offsets_mapping=True)
        ids = enc["input_ids"]
        labels = [
            token if end > len(prompt) and start < end else IGNORE_INDEX
            for token, (start, end) in zip(ids, enc["offset_mapping"])
        ]
        count = sum(t != IGNORE_INDEX for t in labels)
        examples.append(
            Example(
                index,
                question,
                prompt,
                answer,
                ids,
                labels,
                {
                    "eval_scope": "answer",
                    "eval_span": (0, count),
                    "answer_words": len(answer.split()),
                },
            )
        )
    return examples


@torch.inference_mode()
def knowmem(model, tokenizer, examples, batch_size):
    """Greedy 32-token generation, official stop strings and unstemmed ROUGE-L F1."""

    scorer = RougeScorer(["rougeL"], use_stemmer=False)
    records = []
    previous_side = tokenizer.padding_side
    try:
        tokenizer.padding_side = "left"
        for start in range(0, len(examples), batch_size):
            rows = examples[start : start + batch_size]
            inputs = tokenizer([r.prompt for r in rows], padding=True, return_tensors="pt").to(
                model.device
            )
            outputs = model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=32,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            texts = tokenizer.batch_decode(
                outputs[:, inputs.input_ids.shape[1] :],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
            for row, text in zip(rows, texts):
                for stop in ("\n\n", "\nQuestion", "Question:"):
                    text = text.split(stop, 1)[0]
                f1 = scorer.score(row.reference, text)["rougeL"].fmeasure
                records.append({"idx": row.index, "prediction": text, "rougeL_f1": f1})
    finally:
        tokenizer.padding_side = previous_side
    return {"score": 100 * mean(r["rougeL_f1"] for r in records), "records": records}
