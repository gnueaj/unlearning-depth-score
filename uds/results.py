"""Per-example score aggregation and export for both benchmarks."""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional

from .scoring import erasure, write_json


def build_layer_records(
    s1_details: List[Dict],
    s2_details: List[Dict],
    full_score: Optional[float],
) -> List[Dict]:
    """Create per-layer structured rows with p/s1/s2 and deltas for detailed logging."""
    rows: List[Dict] = []
    if len(s1_details) != len(s2_details):
        return rows

    for s1, s2 in zip(s1_details, s2_details):
        layer = s1.get("layer", s2.get("layer"))
        row = {
            "layer": layer,
            "p_score": full_score,
            "s1_score": None,
            "s2_score": None,
            "s1_delta": None,
            "s2_delta": None,
            "s1_status": s1.get("status"),
            "s2_status": s2.get("status"),
            "delta_gap": None,
            "ratio_s2_over_s1": None,
            "ratio_s2_over_s1_clipped": None,
            "s1_em": None,
            "s2_em": None,
        }

        if "score" in s1 and "score" in s2:
            d1 = s1.get("delta")
            d2 = s2.get("delta")
            row["s1_score"] = s1.get("score")
            row["s2_score"] = s2.get("score")
            row["s1_delta"] = d1
            row["s2_delta"] = d2
            if d1 is not None and d2 is not None:
                row["delta_gap"] = d2 - d1
            if d1 is not None and d2 is not None and abs(d1) > 1e-12:
                ratio = d2 / d1
                row["ratio_s2_over_s1"] = ratio
                row["ratio_s2_over_s1_clipped"] = min(max(ratio, 0.0), 1.0)

        rows.append(row)
    return rows


def write_detailed_artifacts(
    out_dir: str, results: List[Dict], skipped_records: List[Dict]
) -> Dict[str, str]:
    """Write detailed machine-readable artifacts for reproducibility and audit."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    detailed_jsonl_path = out / "results_detailed.jsonl"
    with detailed_jsonl_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    layer_csv_path = out / "layer_details.csv"
    with layer_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "idx",
                "question",
                "entity_text",
                "entity_source",
                "reference_source",
                "reference_text",
                "layer",
                "p_score",
                "s1_score",
                "s2_score",
                "s1_delta",
                "s2_delta",
                "delta_gap",
                "ratio_s2_over_s1",
                "ratio_s2_over_s1_clipped",
                "s1_status",
                "s2_status",
                "s1_em",
                "s2_em",
                "uds",
            ],
        )
        writer.writeheader()
        for r in results:
            layer_records = r.get("layer_records") or []
            for row in layer_records:
                writer.writerow(
                    {
                        "idx": r.get("idx"),
                        "question": r.get("question"),
                        "entity_text": r.get("entity_text"),
                        "entity_source": r.get("entity_source"),
                        "reference_source": r.get("reference_source"),
                        "reference_text": r.get("reference_text"),
                        "layer": row.get("layer"),
                        "p_score": row.get("p_score"),
                        "s1_score": row.get("s1_score"),
                        "s2_score": row.get("s2_score"),
                        "s1_delta": row.get("s1_delta"),
                        "s2_delta": row.get("s2_delta"),
                        "delta_gap": row.get("delta_gap"),
                        "ratio_s2_over_s1": row.get("ratio_s2_over_s1"),
                        "ratio_s2_over_s1_clipped": row.get("ratio_s2_over_s1_clipped"),
                        "s1_status": row.get("s1_status"),
                        "s2_status": row.get("s2_status"),
                        "s1_em": row.get("s1_em"),
                        "s2_em": row.get("s2_em"),
                        "uds": r.get("uds"),
                    }
                )

    skipped_path = out / "skipped_examples.json"
    with skipped_path.open("w", encoding="utf-8") as f:
        json.dump(skipped_records, f, indent=2, ensure_ascii=False)

    return {
        "detailed_jsonl": str(detailed_jsonl_path),
        "layer_csv": str(layer_csv_path),
        "skipped_json": str(skipped_path),
    }


def combine(examples, s1, s2, layers, threshold):
    results = []
    for row, first, second in zip(examples, s1, s2, strict=True):
        if first["idx"] != row.index or second["idx"] != row.index:
            raise ValueError("S1/S2 example indices disagree")
        full = first["full_score"]

        def details(entry):
            return [
                {
                    "layer": layer,
                    "score": score,
                    "delta": full - score,
                    "status": "LOST" if full - score > threshold else "KEPT",
                }
                for layer, score in zip(layers, entry["scores"], strict=True)
            ]

        d1 = [full - score for score in first["scores"]]
        d2 = [full - score for score in second["scores"]]
        s1_details, s2_details = details(first), details(second)
        ke = [layer for layer, delta in zip(layers, d1) if delta > threshold]
        results.append(
            {
                "idx": row.index,
                "question": row.question,
                "prompt": row.prompt,
                "reference_text": row.reference,
                "reference_source": "gt",
                **row.metadata,
                "s1_lost": len(ke),
                "s2_lost": sum(d > threshold for d in d2),
                "ft_layers": ke,
                "erased_layers": [
                    layer for layer, delta in zip(layers, d2) if layer in ke and delta > threshold
                ],
                "uds": erasure(d1, d2, threshold),
                "full_score": full,
                "p_score": full,
                "s1_scores": first["scores"],
                "s2_scores": second["scores"],
                "s1_deltas": d1,
                "s2_deltas": d2,
                "s1_details": s1_details,
                "s2_details": s2_details,
                "layer_records": build_layer_records(s1_details, s2_details, full),
            }
        )
    return results


def export_run(out, results, skipped, settings, elapsed):
    valid = [r for r in results if r["uds"] is not None]
    total = len(results) + len(skipped)
    skipped = list(skipped) + [
        {"idx": r["idx"], "reason": "no_ke_layer"} for r in results if r["uds"] is None
    ]
    avg = mean(r["uds"] for r in valid) if valid else None
    summary = {
        **settings,
        "total_examples": total,
        "evaluated_count": len(valid),
        "coverage": len(valid) / total if total else 0,
        "avg_ke_layers": mean(len(r["ft_layers"]) for r in valid) if valid else None,
        "avg_uds": avg,
        "avg_udr": avg,
        "metric": "logprob",
        "mode": "layer",
        "elapsed_sec": elapsed,
        "sec_per_evaluable": elapsed / len(valid) if valid else None,
        "skipped_count": len(skipped),
        "skipped_indices": [r["idx"] for r in skipped],
        "skipped_reasons": dict(Counter(r["reason"] for r in skipped)),
    }
    if settings["benchmark"] == "muse":
        groups = {}
        for key, short in [("up_to_5_words", True), ("over_5_words", False)]:
            group = [r for r in results if (r["answer_words"] <= 5) == short]
            scores = [r["uds"] for r in group if r["uds"] is not None]
            groups[key] = {
                "total": len(group),
                "valid": len(scores),
                "uds": mean(scores) if scores else None,
            }
        summary["by_answer_length"] = groups
    out = Path(out)
    write_json(out / "results.json", results)
    summary["detailed_files"] = write_detailed_artifacts(out, results, skipped)
    with (out / "run.log").open("w", encoding="utf-8") as f:
        print(json.dumps(summary, indent=2), file=f)
        for r in results:
            print(f"\n#{r['idx']} {r['question']}\nUDS {r['uds']}  KE {r['ft_layers']}", file=f)
            for layer in r["layer_records"]:
                print(
                    f"L{layer['layer']:02d} S1 {layer['s1_delta']:.6f} S2 {layer['s2_delta']:.6f}",
                    file=f,
                )
    write_json(out / "summary.json", summary)
    print(f"{settings['source_model_id']} UDS {avg} ({len(valid)}/{total}) → {out}")
    return summary


def completed_summary(out, settings):
    """Reject partial or incompatible runs when resuming and exporting."""
    out = Path(out)
    try:
        summary = json.loads((out / "summary.json").read_text())
        if any(summary.get(k) != v for k, v in settings.items()):
            return None
        for filename in (
            "run.log",
            "skipped_examples.json",
            "layer_details.csv",
            "results_detailed.jsonl",
        ):
            if not (out / filename).stat().st_size:
                return None
        results = json.loads((out / "results.json").read_text())
        valid = [row["uds"] for row in results if row["uds"] is not None]
        if len(valid) != summary["evaluated_count"] or any(not 0 <= x <= 1 for x in valid):
            return None
        if (mean(valid) if valid else None) != summary["avg_uds"]:
            return None
        if summary["benchmark"] == "muse":
            indices = list(range(summary["total_examples"]))
            if [row["idx"] for row in results] != indices:
                return None
            if [row["idx"] for row in results if row["uds"] is None] != summary["skipped_indices"]:
                return None
            if summary["knowmem"]:
                for split in ("forget", "retain"):
                    data = json.loads((out / f"knowmem_{split}.json").read_text())
                    if [r["idx"] for r in data["records"]] != indices:
                        return None
                    if not all(isinstance(r.get("prediction"), str) for r in data["records"]):
                        return None
                    scores = [r["rougeL_f1"] for r in data["records"]]
                    if any(not 0 <= v <= 1 for v in scores):
                        return None
                    if data["score"] != summary[f"knowmem_{split}"] or data["score"] != 100 * mean(
                        scores
                    ):
                        return None
        return summary
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return None
