"""Check completion rules without fetching or loading a checkpoint."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts.run_benchmark import export
from uds.results import completed_summary
from uds.scoring import VERSION, write_json


class ResultTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        for name in (
            "layer_details.csv",
            "run.log",
            "results_detailed.jsonl",
            "skipped_examples.json",
        ):
            (self.path / name).write_text("[]")
        self.settings = {"version": VERSION, "benchmark": "muse", "knowmem": True}
        self.summary = dict(
            self.settings,
            total_examples=2,
            evaluated_count=1,
            skipped_indices=[1],
            avg_uds=0.3,
            knowmem_forget=50.0,
            knowmem_retain=50.0,
        )
        write_json(self.path / "summary.json", self.summary)
        write_json(self.path / "results.json", [{"idx": 0, "uds": 0.3}, {"idx": 1, "uds": None}])
        for split in ("forget", "retain"):
            write_json(
                self.path / f"knowmem_{split}.json",
                {
                    "score": 50.0,
                    "records": [
                        {"idx": 0, "prediction": "x", "rougeL_f1": 0.0},
                        {"idx": 1, "prediction": "y", "rougeL_f1": 1.0},
                    ],
                },
            )

    def test_incomplete_generation_is_rejected(self):
        self.assertEqual(completed_summary(self.path, self.settings), self.summary)
        self.assertIsNone(completed_summary(self.path, {"version": "old"}))
        path = self.path / "knowmem_retain.json"
        data = json.loads(path.read_text())
        data["records"].pop()
        write_json(path, data)
        self.assertIsNone(completed_summary(self.path, self.settings))

    def test_aggregate_mismatch_is_rejected(self):
        self.summary["avg_uds"] = 0.0
        write_json(self.path / "summary.json", self.summary)
        self.assertIsNone(completed_summary(self.path, self.settings))

    def test_missing_domain_preserves_existing_export(self):
        target = self.path / "dashboard.json"
        target.write_text("previous")
        with self.assertRaisesRegex(ValueError, "Missing or incompatible"):
            export(self.path, target)
        self.assertEqual(target.read_text(), "previous")

    def test_different_s1_cache_is_rejected(self):
        first = dict(
            self.summary,
            source_revision="1",
            s1_key="old",
            by_answer_length={},
            distinct_predictions={},
        )
        second = dict(first, s1_key="new")
        with patch("scripts.run_benchmark.read_result", side_effect=[first, second]):
            with self.assertRaisesRegex(ValueError, "Inconsistent S1"):
                export(self.path, self.path / "dashboard.json")
