"""Offline checks with real decoder blocks and no downloaded weights."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM

import compute_uds
from uds.benchmarks import Example
from uds.core import get_patch_hidden_states
from uds.results import combine, export_run
from uds.scoring import (
    VERSION,
    collate,
    erasure,
    labelled_logprobs,
    load_s1,
    measure_stage,
    write_json,
)


def tiny_llama():
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=2,
        pad_token_id=0,
    )
    model = LlamaForCausalLM(config).eval()
    with torch.no_grad():
        model.get_decoder().norm.weight.copy_(torch.linspace(0.1, 2, 16))
    return model


def examples():
    return [
        Example(3, "", "", "", [1, 2, 3, 4, 5, 6], [-100] * 4 + [5, 6]),
        Example(6, "", "", "", [1, 2, 3, 7, 8], [-100] * 4 + [8]),
        Example(10, "", "", "", [1, 2, 3, 9], [-100] * 3 + [9]),
    ]


class ScoringTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.full = tiny_llama()
        self.source = tiny_llama()
        self.rows = examples()

    @torch.no_grad()
    def test_last_layer_and_anchors(self):
        ids, mask, _ = collate(self.rows, 0, "cpu")
        decoder = self.full.get_decoder()
        raw = get_patch_hidden_states(self.full, ids, mask)
        expected = decoder(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        self.assertFalse(torch.allclose(raw[-1], expected))
        torch.testing.assert_close(decoder.norm(raw[-1]), expected)
        for reuse in (False, True):

            def stage(source, baseline=False):
                return measure_stage(
                    self.full,
                    source,
                    self.rows,
                    range(3),
                    2,
                    0,
                    baseline=baseline,
                    reuse_prefix=reuse,
                )

            s1 = stage(self.source, True)
            for source, anchor in ((self.full, 0), (self.source, 1)):
                data = combine(self.rows, s1, stage(source), range(3), 0)
                valid = [r["uds"] for r in data if r["uds"] is not None]
                self.assertTrue(valid)
                self.assertEqual(set(valid), {anchor})
                for row in data:
                    expected = row["s1_deltas"] if anchor else [0.0] * 3
                    self.assertEqual(row["s2_deltas"], expected)

    def test_prefix_uses_separate_causal_histories(self):
        def values(reuse):
            rows = measure_stage(
                self.full, self.source, self.rows, [0, 2], 2, 0, baseline=True, reuse_prefix=reuse
            )
            return torch.tensor([[r["full_score"], *r["scores"]] for r in rows])

        torch.testing.assert_close(values(True), values(False), atol=1e-6, rtol=0)

    def test_hooks_removed_on_exception(self):
        decoder = self.full.get_decoder()
        with patch.object(decoder, "forward", side_effect=RuntimeError("failed")):
            with self.assertRaises(RuntimeError):
                get_patch_hidden_states(self.full, None, None)
        self.assertFalse(decoder.norm._forward_pre_hooks)
        with patch.object(self.full, "forward", side_effect=RuntimeError("failed")):
            with self.assertRaises(RuntimeError):
                measure_stage(self.full, self.source, self.rows, [2], 2, 0)
        self.assertFalse(decoder.layers[2]._forward_hooks)

    def test_logprob_is_shifted_masked_and_reduced_in_fp32(self):
        ids, _, labels = collate(self.rows, 0, "cpu")
        logits = torch.randn(*ids.shape, 32).bfloat16()
        actual = labelled_logprobs(logits, labels)
        lp = logits.float().log_softmax(-1)
        expected = torch.stack(
            [
                (lp[0, 3, 5] + lp[0, 4, 6]) / 2,
                lp[1, 3, 8],
                lp[2, 2, 9],
            ]
        )
        torch.testing.assert_close(actual, expected)

    def test_tofu_meta_eval_uses_the_same_targets_and_patches(self):
        from types import SimpleNamespace
        from scripts.meta_eval_faithfulness import compute_s1_cache

        prepared = []
        for row in self.rows:
            first = next(i for i, token in enumerate(row.labels) if token != -100)
            end = len(row.labels)
            ctx = {
                "prompt_ids": row.input_ids[:first],
                "ref_ids": row.input_ids[first:],
                "start": first - 1,
                "patch_start": first - 1,
                "patch_end": end - 1,
                "eval_start": first - 1,
                "eval_end": end - 1,
                "eval_ref_ids": row.input_ids[first:],
            }
            prepared.append({"idx": row.index, "ctx": ctx})
        meta = compute_s1_cache(
            self.full,
            self.source,
            SimpleNamespace(pad_token_id=0),
            prepared,
            [0, 2],
            0.05,
            "span",
            2,
        )
        expected = measure_stage(self.full, self.source, self.rows, [0, 2], 2, 0, baseline=True)
        for entry in expected:
            self.assertEqual(meta[entry["idx"]]["full_score"], entry["full_score"])
            self.assertEqual(meta[entry["idx"]]["s1_scores"], entry["scores"])

    def test_threshold_clipping_and_missing_values(self):
        self.assertAlmostEqual(erasure([0.05, 0.2, 0.4, 0.4], [1, -2, 1, 0.2], 0.05), 0.6)
        self.assertIsNone(erasure([0.05], [1], 0.05))
        s1 = [{"idx": 3, "full_score": -1, "scores": [-1]}]
        data = combine(self.rows[:1], s1, s1, [1], 0.05)
        settings = {"source_model_id": "test", "benchmark": "tofu"}
        with tempfile.TemporaryDirectory() as tmp:
            summary = export_run(tmp, data, [], settings, 0)
            self.assertIsNone(summary["avg_uds"])
            self.assertEqual(summary["skipped_indices"], [3])
            self.assertEqual(summary["evaluated_count"], 0)

    def test_cache_matching_and_corruption(self):
        config = {"layers": [1, 2], "version": VERSION}
        entries = [{"idx": 3, "scores": [0.1, 0.2], "full_score": 0.0}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s1.json"
            write_json(path, {"config": config, "entries": entries})
            self.assertEqual(load_s1(path, config, [3]), entries)
            self.assertIsNone(load_s1(path, {**config, "version": "legacy"}, [3]))
            self.assertIsNone(load_s1(path, config, [4]))
            path.write_text('{"config":')
            self.assertIsNone(load_s1(path, config, [3]))

    def test_end_to_end_tofu_cpu_and_s1_reuse(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            compute_uds, "load_tokenizer"
        ) as tokenizer, patch.object(
            compute_uds.tofu, "prepare_examples", return_value=(self.rows, [])
        ), patch.object(compute_uds, "load_prefix_data", return_value=[]), patch.object(
            compute_uds, "load_model", side_effect=[self.full, self.source, self.full]
        ) as loader, patch.object(compute_uds, "generate_baseline", return_value="text"):
            tokenizer.return_value.pad_token_id = 0
            for index in range(2):
                args = compute_uds.parser().parse_args(
                    [
                        "--unlearn_model",
                        "full",
                        "--device_map",
                        "cpu",
                        "--dtype",
                        "float32",
                        "--batch_size",
                        "2",
                        "--delta_threshold",
                        "0",
                        "--s1_cache_dir",
                        tmp,
                        "--out_dir",
                        str(Path(tmp) / str(index)),
                    ]
                )
                summary = compute_uds.run(args)["full"]
                self.assertEqual(summary["avg_uds"], 0)
                data = json.loads((Path(tmp) / str(index) / "results.json").read_text())
                self.assertEqual(len(data), len(self.rows))
                self.assertEqual(data[0]["retain_gen"], "text")
                self.assertEqual(data[0]["unlearn_gen"], "text")
            self.assertEqual(loader.call_count, 3)
