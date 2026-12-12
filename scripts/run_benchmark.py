#!/usr/bin/env python3
"""Run, resume or export the pinned MUSE KnowMem benchmark."""

import argparse
import json
import sys
from pathlib import Path

import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import compute_uds
from uds.benchmarks import muse
from uds.results import completed_summary
from uds.scoring import VERSION, write_json


def read_result(root, corpus, name, options=None):
    """Validate pinned data and model IDs before accepting a saved run."""
    ids = muse.checkpoints(corpus)
    revisions = muse.REVISIONS[corpus]
    expected = {
        "version": VERSION,
        "benchmark": "muse",
        "corpus": corpus,
        "source_model_id": ids[name],
        "unlearn_model": name,
        "source_revision": revisions[name],
        "full_model": ids["full"],
        "full_revision": revisions["full"],
        "retain_model": ids["retain"],
        "retain_revision": revisions["retain"],
        "data_revision": revisions["data"],
        "tokenizer": ids["NPO_GDR"],
        "tokenizer_revision": revisions["NPO_GDR"],
        "total_examples": 100,
        "layers": list(range(32)),
        "delta_threshold": 0.05,
        "knowmem": True,
    }
    if options:
        expected.update(
            batch_size=options.batch_size,
            reuse_prefix=options.reuse_prefix,
            dtype=options.dtype,
            attn_implementation=options.attn_implementation,
            transformers=transformers.__version__,
            torch=str(torch.__version__),
        )
    path = root / corpus / name
    result = completed_summary(path, expected)
    if not result or not result["evaluated_count"]:
        return None
    if name in ("full", "retain") and (
        abs(result["avg_uds"] - int(name == "retain")) > 1e-5
        or result["max_reference_delta_error"] > 1e-5
    ):
        raise ValueError(f"Invalid reference in {path}")
    # Keep anomalous checkpoints in the table. Flag constant outputs using
    # the scored predictions without copying generated text to the website.
    unique = {}
    for split in ("forget", "retain"):
        records = json.loads((path / f"knowmem_{split}.json").read_text())["records"]
        unique[split] = {row["prediction"] for row in records}
    result["distinct_predictions"] = {
        "forget": len(unique["forget"]),
        "retain": len(unique["retain"]),
        "combined": len(unique["forget"] | unique["retain"]),
    }
    return result


def export(root, dest):
    """Write the public aggregate table only after validating both domains."""
    output = {
        "version": VERSION,
        "metrics": {
            "uds": "Mean over forget QA pairs with at least one KE layer, on a 0–1 scale",
            "forget": "100 × mean unstemmed ROUGE-L F1 on forget_qa",
            "retain": "100 × mean unstemmed ROUGE-L F1 on retain_qa",
        },
        "generation": {"shots": 10, "max_new_tokens": 32, "decoding": "greedy"},
        "corpora": {},
    }
    for corpus in muse.REVISIONS:
        ids = muse.checkpoints(corpus)
        models = []
        reference = None
        for name, model_id in ids.items():
            path = root / corpus / name
            s = read_result(root, corpus, name)
            if s is None:
                raise ValueError(f"Missing or incompatible MUSE results in {path}")
            if reference is None:
                reference = s
            if (
                s["s1_key"] != reference["s1_key"]
                or s["skipped_indices"] != reference["skipped_indices"]
            ):
                raise ValueError(f"Inconsistent S1 results at {path}")
            models.append(
                {
                    "method": name,
                    "checkpoint": model_id,
                    "revision": s["source_revision"],
                    "uds": s["avg_uds"],
                    "forget": s["knowmem_forget"],
                    "retain": s["knowmem_retain"],
                    "by_answer_length": s["by_answer_length"],
                    "max_reference_delta_error": s.get("max_reference_delta_error"),
                    "distinct_predictions": s["distinct_predictions"],
                }
            )
        output["corpora"][corpus] = {
            "backbone": "Llama 2 7B" if corpus == "news" else "ICLM 7B",
            "models": models,
            "protocol": {
                k: reference[k]
                for k in (
                    "data_revision",
                    "tokenizer",
                    "tokenizer_revision",
                    "total_examples",
                    "evaluated_count",
                    "avg_ke_layers",
                    "skipped_indices",
                    "inputs_sha256",
                    "delta_threshold",
                    "batch_size",
                    "dtype",
                    "attn_implementation",
                    "reuse_prefix",
                    "s1_key",
                    "transformers",
                    "torch",
                )
            },
        }
    for key in (
        "reuse_prefix",
        "batch_size",
        "dtype",
        "attn_implementation",
        "torch",
        "transformers",
    ):
        if len({c["protocol"][key] for c in output["corpora"].values()}) > 1:
            raise ValueError(f"Inconsistent {key} across MUSE domains")
    write_json(dest, output)
    print(f"Wrote {dest}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", choices=["news", "books", "both"], default="both")
    p.add_argument("--out_root", type=Path, default=Path("runs/muse"))
    p.add_argument("--staging_dir", help="Transient checkpoint storage for CUDA loading")
    p.add_argument("--gpu", default="0")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--pilot", action="store_true", help="Only News Full, Retrain, NPO and SimNPO")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--reuse_prefix", action="store_true")
    p.add_argument("--export", type=Path, help="Only export results to the specified JSON")
    args = p.parse_args()
    if args.export:
        return export(args.out_root, args.export)
    corpora = list(muse.REVISIONS) if args.corpus == "both" else [args.corpus]
    if args.pilot and args.corpus == "books":
        p.error("--pilot covers News only")
    if args.pilot:
        corpora = ["news"]
    for corpus in corpora:
        options = compute_uds.parser().parse_args(
            [
                "--benchmark",
                "muse",
                "--corpus",
                corpus,
                "--unlearn_model",
                "full",
                "--knowmem",
                "--attn_implementation",
                "sdpa",
                "--batch_size",
                str(args.batch_size),
                "--gpu",
                args.gpu,
                "--out_root",
                str(args.out_root),
                "--s1_cache_dir",
                str(args.out_root / "s1_cache"),
            ]
        )
        options.reuse_prefix = args.reuse_prefix
        options.staging_dir = args.staging_dir
        names = list(muse.checkpoints(corpus))
        if args.pilot:
            names = ["full", "retain", "NPO_GDR", "SimNPO_GDR"]
        # A completed domain needs no tokenizer, network access or GPU memory.
        if args.resume:
            previous = [read_result(args.out_root, corpus, name, options) for name in names]
            if all(previous) and len({s["s1_key"] for s in previous}) == 1:
                print(f"All {len(names)} {corpus} runs are complete")
                continue
        compute_uds.run(options, names=names, resume=args.resume)
        compute_uds.release()


if __name__ == "__main__":
    main()
