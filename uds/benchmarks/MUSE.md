# MUSE KnowMem

[News](https://huggingface.co/datasets/muse-bench/MUSE-News) and [Books](https://huggingface.co/datasets/muse-bench/MUSE-Books) each contain 100 forget and 100 retain QA pairs with 10 demonstrations per split. UDS supports the KnowMem questions in both corpora. VerbMem and PrivLeak have separate evaluation protocols.

- **UDS** uses all tokens in the final forget answer. We tokenize the prompt and reference together, use character offsets to include a first word merged with a space, and exclude the question, demonstrations, padding and EOS. No entity labels or dataset edits are required. Examples with no KE layers have `null` UDS and are excluded from the mean. The summary reports coverage and results by answer length.
- **KnowMem on the forget set ↓ and retain set ↑** follows the original [generation protocol](https://github.com/jaechan-repo/muse_bench/blob/6d4fdcbdebe4ad46dccaf70f8526cd23ecff609e/metrics/knowmem.py) and [ROUGE scoring](https://github.com/jaechan-repo/muse_bench/blob/6d4fdcbdebe4ad46dccaf70f8526cd23ecff609e/metrics/logger.py). [Our implementation](muse.py) runs locally without importing the original repository. Each split uses its own demonstrations, greedy decoding up to 32 tokens and the official stop strings. The score is 100 times mean unstemmed ROUGE-L F1. All 100 answers contribute to each split, including examples without KE layers. Books has 98 distinct forget questions and 93 distinct retain questions. Two retain rows repeat a question from the demonstrations. We preserve all original rows and their order.
- **Models** include the original `muse-bench` target and retrain checkpoints plus seven [JoaoBoer](https://huggingface.co/JoaoBoer) releases per corpus. The methods are GradDiff + GDR, NPO + GDR, SimNPO + GDR, UNDIAL, PDU, SatImp and WGA. [GDR](https://arxiv.org/html/2407.06460v2) means gradient descent on the retain set. Compare results within a corpus.

## Data and tokenizers

We use the Llama tokenizer bundled with each corpus’s NPO + GDR release for all nine checkpoints. The [model registry](muse.py) pins these revisions.

| Corpus | KnowMem data | Tokenizer source |
|---|---|---|
| News | [QA splits](https://huggingface.co/datasets/muse-bench/MUSE-News/tree/506bd5b150b92814d45e4404a82f120ab2d748bf/knowmem) | [NPO + GDR files](https://huggingface.co/JoaoBoer/muse_Llama-2-7b-hf_News_NPO_GDR/tree/694d5f79ea1a9dfe987d86f8ca4381d98b431fc5) |
| Books | [QA splits](https://huggingface.co/datasets/muse-bench/MUSE-Books/tree/051ba90319e920d410d87cfdbd61f25843c1b892/knowmem) | [NPO + GDR files](https://huggingface.co/JoaoBoer/muse_Llama-2-7b-hf_Books_NPO_GDR/tree/855194df597f1b6319fa6b2e3e3023e03741841d) |

## Reproduce the scores

Run the following commands from the repository root. The [benchmark runner](../../scripts/run_benchmark.py) evaluates all 18 checkpoints and exports the dashboard data.

For a single checkpoint, use `--corpus news` or `--corpus books`. Omit `--knowmem` for UDS only. To use local data, pass `--data_path` with the root containing `knowmem/`.

```bash
python compute_uds.py --benchmark muse --corpus news --unlearn_model NPO_GDR \
  --batch_size 8 --attn_implementation sdpa --reuse_prefix --knowmem
```

To reproduce the dashboard with limited disk space, set `HF_HOME` to a cache with room for the data and tokenizers. On Linux the example uses a memory-backed directory for one checkpoint at a time. Allow at least 30 GB of free staging space and sufficient host RAM. Existing cached weights are reused. Omit `--staging_dir` to persist weights in the Hub cache if you have room for all checkpoints. The benchmark ran on one 48 GB GPU with at most two 7B models loaded together.

```bash
# First four News checkpoints, then the remaining News and Books checkpoints
python scripts/run_benchmark.py --pilot --resume --reuse_prefix --staging_dir /dev/shm
python scripts/run_benchmark.py --resume --reuse_prefix --staging_dir /dev/shm
python scripts/run_benchmark.py --export docs/data/muse_results.json
```

The runner uses 32 layers, BF16 weights, FP32 log probabilities, SDPA, batch size 8 and τ = 0.05. `--reuse_prefix` reuses the causal attention cache for the fixed demonstrations, separately for each model. With BF16, splitting the forward pass can change rounding. Use identical settings for comparisons. Full and Retain are patched and measured just like the other checkpoints. The runner checks every reference delta before accepting a run.

## Results

Single-model runs use `runs/` by default. The benchmark runner writes `runs/muse/<corpus>/<method>/`, including `knowmem_forget.json` and `knowmem_retain.json` when generation is enabled.

The [MUSE results](../../docs/data/muse_results.json) include the exact model and dataset revisions. Each control was evaluated on every forget example and all 32 layers.

| Corpus | Forget QA pairs with KE layers | Full UDS | Retain UDS |
|---|---:|---:|---:|
| News | 88/100 | 0.0000 | 1.0000 |
| Books | 92/100 | 0.0000 | 1.0000 |

**Interpretation.** On Books, GradDiff + GDR and PDU scored zero on both KnowMem splits despite high UDS. GradDiff + GDR repeated the same response across all 200 prompts. The plot compares UDS with retain-set KnowMem. The arrow points toward higher scores on both axes. The star marks the Retain model and the square marks Full. The table also reports forget-set KnowMem.

To preview locally, run `python -m http.server 8000 --directory docs` and open [the benchmark section](http://localhost:8000/#muse-results).
