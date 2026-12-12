#!/usr/bin/env python3
"""UDS on TOFU forget10 entities or MUSE KnowMem answers."""

import argparse
import gc
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import transformers

from uds.benchmarks import muse, tofu
from uds.config import SPECIAL_MODELS, get_model_id
from uds.core import generate_baseline
from uds.data import load_prefix_data
from uds.models import load_model, load_tokenizer, get_num_layers
from uds.results import combine, completed_summary, export_run
from uds.scoring import VERSION, digest, load_s1, measure_stage, write_json
from uds.utils import parse_layers, set_seed


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", choices=["tofu", "muse"], default="tofu")
    p.add_argument("--corpus", type=str.lower, choices=["news", "books"])
    p.add_argument("--unlearn_model", required=True, help="Alias, Hub ID or local path")
    p.add_argument("--full_model")
    p.add_argument("--retain_model")
    p.add_argument("--tokenizer", help="Defaults to the Full tokenizer or MUSE's Llama tokenizer")
    p.add_argument("--data_path", help="Annotated TOFU JSON or local MUSE dataset root")
    p.add_argument("--num_examples", type=int, help="Limit each QA split for testing")
    p.add_argument("--delta_threshold", type=float, default=0.05)
    p.add_argument("--layers", default="auto")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--gpu", default="0")
    p.add_argument("--device_map", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--attn_implementation", choices=["eager", "sdpa", "flash_attention_2"])
    p.add_argument("--s1_cache", action="store_true", default=True)
    p.add_argument("--no_s1_cache", action="store_false", dest="s1_cache")
    p.add_argument("--s1_cache_dir", default="runs/s1_cache")
    p.add_argument(
        "--reuse_prefix",
        action="store_true",
        help="Reuse causal attention for the identical MUSE demonstrations",
    )
    p.add_argument(
        "--no_baselines", action="store_true", help="Skip the optional TOFU text generations"
    )
    p.add_argument("--knowmem", action="store_true", help="Also evaluate MUSE generation F/R")
    p.add_argument("--staging_dir", help="Temporary weights directory for uncached MUSE models")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run_name")
    p.add_argument("--out_root", default="runs")
    p.add_argument("--out_dir")
    return p


def configure(args):
    if args.batch_size < 1 or (args.num_examples is not None and args.num_examples < 1):
        raise ValueError("Batch size and example limit must be positive")
    if not 0 <= args.delta_threshold < float("inf"):
        raise ValueError("Expected a finite nonnegative threshold")
    if args.benchmark == "muse":
        if not args.corpus:
            raise ValueError("Specify --corpus news or books for MUSE")
        ids = muse.checkpoints(args.corpus)
        revisions = {v: muse.REVISIONS[args.corpus][k] for k, v in ids.items()}
        tokenizer = ids["NPO_GDR"]
    else:
        if args.corpus or args.knowmem or args.reuse_prefix or args.staging_dir:
            raise ValueError(
                "--corpus, --knowmem, --staging_dir and --reuse_prefix are MUSE options"
            )
        ids = SPECIAL_MODELS.copy()
        revisions = {}
        tokenizer = args.full_model or ids["full"]
    args.full_model = args.full_model or ids["full"]
    args.retain_model = args.retain_model or ids["retain"]
    args.tokenizer = args.tokenizer or tokenizer
    ids.update(full=args.full_model, retain=args.retain_model)
    return ids, revisions


def release():
    gc.collect()
    torch.cuda.empty_cache()


def run(args, names=None, resume=False):
    """Load Full once and use at most one source model at a time."""
    ids, revisions = configure(args)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    set_seed(args.seed)
    tok = load_tokenizer(args.tokenizer, revision=revisions.get(args.tokenizer))
    is_muse = args.benchmark == "muse"
    if is_muse:

        def qa(split):
            rows, icl = muse.load_qa(args.corpus, split, args.data_path)
            return muse.prepare_examples(tok, rows[: args.num_examples], icl)

        examples, skipped = qa("forget"), []
        if args.knowmem:
            utility = qa("retain")
    else:
        data = load_prefix_data(args.data_path)
        examples, skipped = tofu.prepare_examples(tok, data[: args.num_examples])
    if not examples or len({r.index for r in examples}) != len(examples):
        raise ValueError("Expected labelled examples with distinct indices")

    def load(model_id):
        print(f"Loading {model_id}", flush=True)
        options = dict(
            dtype=args.dtype,
            device_map=args.device_map,
            attn_implementation=args.attn_implementation,
        )
        revision = revisions.get(model_id)
        if args.staging_dir and revision:
            from huggingface_hub import snapshot_download
            from huggingface_hub.errors import LocalEntryNotFoundError

            if args.device_map != "cuda":
                raise ValueError("Temporary checkpoint staging requires a single CUDA device")
            # Prefer existing complete snapshots. Only transient files created by
            # this invocation are reclaimed, after the CUDA transfer has finished.
            for cache_dir in (None, args.staging_dir):
                try:
                    path = Path(
                        snapshot_download(
                            model_id, revision=revision, cache_dir=cache_dir, local_files_only=True
                        )
                    )
                    if not (path / "config.json").is_file():
                        continue
                    if (path / "model.safetensors").is_file():
                        return load_model(str(path), **options)
                    index = json.loads((path / "model.safetensors.index.json").read_text())
                    if all((path / shard).is_file() for shard in set(index["weight_map"].values())):
                        return load_model(str(path), **options)
                except (LocalEntryNotFoundError, FileNotFoundError):
                    continue
            with TemporaryDirectory(dir=args.staging_dir, prefix="uds-") as cache:
                path = snapshot_download(
                    model_id,
                    revision=revision,
                    cache_dir=cache,
                    max_workers=4,
                    allow_patterns=[
                        "config.json",
                        "generation_config.json",
                        "model*.safetensors",
                        "model.safetensors.index.json",
                    ],
                )
                return load_model(path, **options)
        return load_model(model_id, revision=revision, **options)

    full = load(args.full_model)
    n = get_num_layers(full)
    layers = list(range(n)) if args.layers == "auto" else parse_layers(args.layers, n)
    if not layers or len(layers) != len(set(layers)):
        raise ValueError("Expected distinct valid layers")
    config = {
        "version": VERSION,
        "benchmark": args.benchmark,
        "corpus": args.corpus,
        "data_revision": (
            muse.REVISIONS[args.corpus]["data"] if is_muse and not args.data_path else None
        ),
        "inputs_sha256": digest([(r.index, r.input_ids, r.labels) for r in examples]),
        "tokenizer": args.tokenizer,
        "tokenizer_revision": revisions.get(args.tokenizer),
        "full_model": args.full_model,
        "full_revision": revisions.get(args.full_model)
        or getattr(full.config, "_commit_hash", None),
        "retain_model": args.retain_model,
        "retain_revision": revisions.get(args.retain_model),
        "delta_threshold": args.delta_threshold,
        "layers": layers,
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "device_map": args.device_map,
        "reuse_prefix": args.reuse_prefix,
        "attn_implementation": full.config._attn_implementation,
        "transformers": transformers.__version__,
        "torch": str(torch.__version__),
    }
    generate_tofu = not is_muse and not args.no_baselines
    if not is_muse:
        config["tofu_generations"] = generate_tofu
    cache_key = digest(config)
    cache_file = Path(args.s1_cache_dir) / f"s1_cache_{cache_key[:20]}.json"
    s1 = load_s1(cache_file, config, [r.index for r in examples]) if args.s1_cache else None
    started = time.monotonic()

    def measure(source, baseline=False):
        return measure_stage(
            full,
            source,
            examples,
            layers,
            args.batch_size,
            tok.pad_token_id,
            baseline=baseline,
            reuse_prefix=args.reuse_prefix,
        )

    retain = None
    if s1 is None:
        retain = load(args.retain_model)
        s1 = measure(retain, baseline=True)
        if generate_tofu:
            for row, entry in zip(examples, s1, strict=True):
                entry["retain_gen"] = generate_baseline(retain, tok, row.prompt)
        if args.s1_cache:
            write_json(cache_file, {"config": config, "entries": s1})
    else:
        print(f"S1 cache hit {cache_file}")
    summaries = {}
    for name in names or [args.unlearn_model]:
        model_id = ids.get(name, name if is_muse else get_model_id(name))
        # Full and Retain are still measured by patching every requested layer.
        if model_id not in (args.full_model, args.retain_model):
            retain = None
            release()
        if names:
            out = Path(args.out_root) / args.corpus / name
        elif args.out_dir:
            out = Path(args.out_dir)
        else:
            tag = re.sub(r"[^a-zA-Z0-9._-]+", "__", args.run_name or name)
            out = Path(args.out_root) / f"{datetime.now():%m%d_%H%M%S}_tf_{tag}_layer"
        settings = {
            **config,
            "s1_key": cache_key,
            "unlearn_model": name,
            "source_model_id": model_id,
            "source_revision": revisions.get(model_id),
            "knowmem": args.knowmem,
            "seed": args.seed,
        }
        if resume:
            previous = completed_summary(out, settings)
            if previous is not None:
                print(f"Resuming past {out}")
                summaries[name] = previous
                continue
        if model_id == args.full_model:
            source = full
        elif model_id == args.retain_model and retain is not None:
            source = retain
        else:
            source = load(model_id)
        s2 = measure(source)
        results = combine(examples, s1, s2, layers, args.delta_threshold)
        if model_id in (args.full_model, args.retain_model):
            error = max(
                abs(r["s2_deltas"][i] - (0 if model_id == args.full_model else r["s1_deltas"][i]))
                for r in results
                for i in range(len(layers))
            )
            settings["max_reference_delta_error"] = error
            if error > 1e-5:
                raise RuntimeError(f"Reference patching failed (maximum log-prob error {error})")
        if generate_tofu:
            for row, entry, result in zip(examples, s1, results, strict=True):
                if result.get("full_gen") is None:
                    result["full_gen"] = generate_baseline(full, tok, row.prompt)
                result["retain_gen"] = entry["retain_gen"]
                result["unlearn_gen"] = generate_baseline(source, tok, row.prompt)
        if args.knowmem:
            for split, rows in (("forget", examples), ("retain", utility)):
                generated = muse.knowmem(source, tok, rows, args.batch_size)
                write_json(out / f"knowmem_{split}.json", generated)
                settings[f"knowmem_{split}"] = generated["score"]
        del source
        elapsed = time.monotonic() - started
        summaries[name] = export_run(out, results, skipped, settings, elapsed)
        started = time.monotonic()
    return summaries


if __name__ == "__main__":
    run(parser().parse_args())
