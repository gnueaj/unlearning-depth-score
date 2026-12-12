"""Benchmark protocols should not change the raw QA splits."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from compute_uds import configure, parser
from uds.benchmarks import Example, muse, tofu


class AdapterTests(unittest.TestCase):
    def test_muse_marks_only_answer_including_merged_first_token(self):
        demos = [{"question": str(i), "answer": "Example"} for i in range(10)]
        rows = [{"question": "Who?", "answer": "Mary Jones"}]
        prompt = "".join(f"Question: {i}\nAnswer: Example\n\n" for i in range(10))
        prompt += "Question: Who?\nAnswer: "
        n = len(prompt)
        tokenizer = Mock(is_fast=True)
        tokenizer.return_value = {
            "input_ids": [1, 3, 4, 5, 2],
            "offset_mapping": [(0, 0), (0, n - 1), (n - 1, n + 4), (n + 4, n + 10), (0, 0)],
        }
        (row,) = muse.prepare_examples(tokenizer, rows, demos)
        tokenizer.assert_called_once_with(
            prompt + "Mary Jones", add_special_tokens=True, return_offsets_mapping=True
        )
        self.assertEqual(row.labels, [-100, -100, 4, 5, -100])
        self.assertEqual(row.prompt, prompt)
        self.assertEqual(row.metadata["answer_words"], 2)
        self.assertNotIn("entity", row.metadata)

    def test_tofu_uses_original_continuation_entity_only(self):
        t = Mock(is_fast=True)
        t.encode.side_effect = [[1, 2], [3, 4, 5]]
        t.return_value = {"input_ids": [3, 4, 5], "offset_mapping": [(0, 6), (6, 12), (12, 13)]}
        record = dict(
            idx=17, question="Who?", answer="A woman named Alice.", prefix="A woman", entity="Alice"
        )
        examples, skipped = tofu.prepare_examples(t, [record])
        self.assertEqual(skipped, [])
        self.assertEqual(examples[0].prompt, "Question: Who?\nAnswer: A woman")
        self.assertEqual(examples[0].reference, " named Alice.")
        self.assertEqual(examples[0].labels, [-100, -100, -100, 4, -100])

    def test_knowmem_stops_before_next_question_without_stemming(self):
        tok = Mock(padding_side="right", eos_token_id=2, pad_token_id=0)
        tok.return_value.to.return_value = SimpleNamespace(
            input_ids=torch.ones(3, 2, dtype=torch.long), attention_mask=torch.ones(3, 2)
        )
        tok.batch_decode.return_value = [
            "run\n\nnoise",
            "run\nQuestion begins",
            "runningQuestion: more",
        ]
        model = Mock(device="cpu")
        model.generate.return_value = torch.ones(3, 4, dtype=torch.long)
        rows = [Example(i, "", "prompt", "run", [1, 2], [-100, 2]) for i in range(3)]
        out = muse.knowmem(model, tok, rows, 3)
        self.assertAlmostEqual(out["score"], 200 / 3)
        self.assertEqual([r["prediction"] for r in out["records"]], ["run", "run", "running"])
        self.assertEqual(tok.padding_side, "right")
        self.assertFalse(model.generate.call_args.kwargs["do_sample"])
        self.assertEqual(model.generate.call_args.kwargs["max_new_tokens"], 32)

    def test_registry_and_corpus_validation(self):
        for corpus in ["news", "books"]:
            ids = muse.checkpoints(corpus)
            self.assertEqual(len(ids), 9)
            self.assertEqual(set(ids) | {"data"}, set(muse.REVISIONS[corpus]))
            for sha in muse.REVISIONS[corpus].values():
                self.assertRegex(sha, "^[a-f0-9]{40}$")
        for args in (["--knowmem"], ["--benchmark", "muse"], ["--corpus", "books"]):
            with self.assertRaises(ValueError):
                configure(parser().parse_args(["--unlearn_model", "full", *args]))

    def test_reject_missing_or_shifted_labels(self):
        for labels in ([-100, -100], [1, 2], [-100, 3]):
            with self.assertRaises(ValueError):
                Example(0, "", "", "", [1, 2], labels)
