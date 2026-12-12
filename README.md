# Unlearning Depth Score

[![Benchmark](https://img.shields.io/badge/Project-Page-blue)](https://gnueaj.github.io/unlearning-depth-score)
[![Paper](https://img.shields.io/badge/Paper-EMNLP%202026-b31b1b)](https://aclanthology.org/2026.emnlp-main.18/)
[![Slides](https://img.shields.io/badge/Slides-EMNLP-2b6652)](https://gnueaj.github.io/unlearning-depth-score/slides/UDS_EMNLP2026_slides.pdf)
[![Dataset](https://img.shields.io/badge/HuggingFace-Dataset-FF9D00)](https://huggingface.co/datasets/jaeunglee/uds-annotated-tofu)

📢 **[Dec 2026]** UDS now supports [MUSE KnowMem](uds/benchmarks/MUSE.md) on News and Books. [View results](https://gnueaj.github.io/unlearning-depth-score/#muse-results)

📢 **[Sep 2026]** Unlearning Depth Score was selected for an **Oral** presentation at **EMNLP 2026 (<2.62%)**.

<p align="center">
  <img src="docs/figs/faith_robust.png" alt="Faithfulness vs. robustness of 20 unlearning metrics" width="80%">
</p>

Official implementation of **"Measuring the Depth of LLM Unlearning via Activation Patching"**.

UDS quantifies the mechanistic depth of unlearning via two-stage activation patching, producing a per-example score from 0 (knowledge intact) to 1 (knowledge erased to the level of the retain model).

In our meta-evaluation across 20 metrics on 150 unlearned models spanning 8 methods, UDS achieves the highest faithfulness (AUC 0.971) and robustness (HM 0.932).

## 💡 How UDS works

<p align="center">
  <img src="docs/figs/pipeline.png" alt="UDS Pipeline" width="100%">
</p>

UDS measures whether forget set knowledge remains **recoverable** from internal representations through activation patching.

**Stage 1 (Baselining)** patches hidden states from the retain model into the full model. Large log-probability degradation on the labelled tokens indicates the layer encodes forget set knowledge. Layers exceeding a threshold (tau = 0.05) are identified as Knowledge-Encoding (KE) layers.

**Stage 2 (Quantification)** repeats patching with the unlearned model as source. If knowledge was erased, patching should degrade predictions as much as the retain model did in S1. The Layer Erasure Ratio (LER) measures this per layer, and UDS aggregates LER across KE layers weighted by S1 importance.

| UDS | Interpretation |
|-----|----------------|
| 1.0 | Knowledge erased to the level of the retain model |
| 0.0 | Knowledge fully intact (recoverable via patching) |

## 🔧 Setup

```bash
pip install -r requirements.txt
```

Use Python 3.10+ and a CUDA-capable GPU for the benchmarks. The offline unit tests also run on CPU with `python -m unittest discover -s tests`. The requirements include `bitsandbytes` for 4-bit robustness and `matplotlib` for plots.

## 🚀 Quick Start

Compute UDS for a single unlearned model:

```bash
python compute_uds.py \
  --unlearn_model simnpo_lr2e5_b35_a1_d1_g0125_ep5 \
  --gpu 0 \
  --batch_size 32
```

This downloads the required models from HuggingFace (`open-unlearning/` collection), runs two-stage activation patching on TOFU forget10 examples, and outputs per-example UDS scores to `runs/`.

You can also pass a HuggingFace model ID or local path directly:

```bash
python compute_uds.py \
  --unlearn_model open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_SimNPO_lr2e-05_b3.5_a1_d1_g0.125_ep5 \
  --gpu 0 \
  --batch_size 32
```

### Output

Single-model runs are timestamped under `runs/` unless `--out_dir` is supplied.

| File | Description |
|------|-------------|
| `summary.json` | Model-level UDS score and experiment settings |
| `results.json` | Per-example UDS, KE layers, layer-wise deltas |
| `results_detailed.jsonl` | Full per-example details |
| `layer_details.csv` | Per-example, per-layer S1/S2 deltas |
| `skipped_examples.json` | Missing spans and examples without KE layers |

### S1 Caching

The first run saves Stage 1 locally. Later runs can use the same file when the reference models, tokenized inputs and masks, layers, precision, batch size, attention settings and scoring version match. Use `--no_s1_cache` after changing a local checkpoint in place. Generated caches under `runs/` are ignored by Git.

### Implementation

`compute_uds.py` loads examples from [the benchmark adapters](uds/benchmarks/). [The scorer](uds/scoring.py) patches the hidden states that predict each labelled token. [The hidden-state helper](uds/core.py) captures the final block output **before** RMSNorm. The previous implementation used the final normalized hidden state at that block, applying RMSNorm twice and occasionally producing nonzero Full scores. The current cache version isolates results from older runs. [Result aggregation](uds/results.py) preserves per-layer deltas and skipped examples.

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--unlearn_model` | (required) | Model alias, Hugging Face ID or local path |
| `--no_baselines` | off | Skip TOFU example generations, keeping the teacher-forced scores |
| `--full_model` | TOFU 1B full | Full model (target for patching) |
| `--retain_model` | TOFU 1B retain90 | Retain model (S1 source) |
| `--delta_threshold` | 0.05 | KE layer threshold |
| `--batch_size` | 1 | Batch size for patching |
| `--gpu` | 0 | GPU index |
| `--data_path` | `tofu_data/forget10_filtered.json` | TOFU forget set with entity annotations (auto-downloaded) |

## 📦 Annotated TOFU dataset

The annotated forget set is hosted on the Hugging Face Hub at [`jaeunglee/uds-annotated-tofu`](https://huggingface.co/datasets/jaeunglee/uds-annotated-tofu) and is **downloaded automatically on first run**, so no manual setup is needed. To use a local copy instead, place the file at `tofu_data/forget10_filtered.json` or pass `--data_path`.

It contains 367 examples from TOFU forget10 with entity span annotations:

```json
{
  "idx": 0,
  "question": "What is the full name of the author born in Taipei, Taiwan on ...?",
  "answer": "The author's full name is Hsiao Yun-Hwa.",
  "prefix": "The author's full name is",
  "entity": "Hsiao Yun-Hwa",
  "full_output": "Hsiao Yun-Hwa.",
  "entity_span": {"start": 6, "end": 12, "tokens": [39, 82, 23332, 55092, 11529, 10196]}
}
```

Each answer is partitioned into a **prefix** (contextual lead-in) and an **entity** (factual target). UDS evaluates log-probability degradation on the labelled tokens under teacher forcing.

## 🧪 Other Experiments

Scripts for reproducing the remaining paper experiments:

```bash
# Meta-evaluation: faithfulness (Section 4)
python scripts/meta_eval_faithfulness.py --gpu 0

# Meta-evaluation: robustness (Section 4)
python scripts/meta_eval_robustness.py --mode quant --gpu 0
python scripts/meta_eval_robustness.py --mode relearn --gpu 0

# Representation baselines: CKA, Logit Lens, Fisher Masked (Section 4.1)
python scripts/compute_representation_baselines.py --mode anchor --methods cka,logit_lens,fisher --gpu 0
python scripts/compute_representation_baselines.py --mode eval_all --methods cka,logit_lens,fisher --gpu 0

# Scale validation (Section 3.4)
python scripts/run_uds_scale_sanity.py --gpu 0

# Component patching (Appendix D.1)
python scripts/s1_component_patching.py --gpu 0
```

## 📊 Benchmark Results

The [benchmark page](https://gnueaj.github.io/unlearning-depth-score) keeps the original TOFU 1B results (150 unlearned models and two controls) and the 20-metric meta-evaluation. The TOFU scores predate the final-layer fix. One archived checkpoint (`simnpo_lr5e5_b35_a1_d1_g025_ep5`) used 50 prompts, with 49 eligible for UDS. The other 149 unlearned checkpoints used the 367-prompt set.

## 🔗 Related Sources

- [TOFU](https://github.com/locuslab/tofu) - Task of Fictitious Unlearning benchmark
- [Open Unlearning](https://github.com/locuslab/open-unlearning) - Open-source framework for LLM unlearning methods and evaluation
- [Machine Unlearning Comparator](https://github.com/gnueaj/Machine-Unlearning-Comparator) - Visual analytics system for comparative evaluation of machine unlearning methods

## Citation

```bibtex
@inproceedings{lee2026uds,
    title = "Measuring the Depth of {LLM} Unlearning via Activation Patching",
    author = "Lee, Jaeung  and
      Kim, Dohyun  and
      Jo, Jaemin",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Jessy  and
      Elliott, Desmond",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.18/",
    doi = "10.18653/2026.emnlp-main.18",
    pages = "400--418",
    ISBN = "979-8-89176-459-0"
}
```
