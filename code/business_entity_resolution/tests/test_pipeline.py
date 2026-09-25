import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.blocking.candidate_generation import CandidateIndex
from src.blocking.normalize import prepare
from src.evaluate import entity_score, macro_score
from src.blocking.blocking import keys
from src.blocking.normalize import skeleton
from src.features import FEATURE_NAMES, candidate_features
from src.model import fit, probability, select
from src.submission.build_submission import output_writers, write_row


def row(id_, name="Étoile Services", address="15 Rue Victor Hugo", country="France"):
    return {"entity_id": id_, "business_name": name, "business_address": address, "country": country}


class PipelineTests(unittest.TestCase):
    def test_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, country in [("train", "US"), ("test", "France")]:
                folder = root / split
                folder.mkdir()
                for source in (1, 2, 3):
                    with (folder / f"{split}_source{source}.tsv").open("w", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=list(row("S1-1")), delimiter="\t")
                        writer.writeheader()
                        writer.writerows(row(f"S{source}-{i}", f"Business {i} Services",
                                             f"{i} Market Road", country) for i in range(30))
                if split == "train":
                    with (folder / "train_ground_truth.tsv").open("w") as f:
                        f.write("source1_entity_id\tmatched_entity_ids\n")
                        for i in range(30):
                            f.write(f"S1-{i}\tS2-{i},S3-{i}\n")
            commands = [
                ["src.train", "--data-dir", str(root), "--work-dir", str(root / "work"),
                 "--max-anchors", "30", "--epochs", "3"],
                ["src.predict", "--data-dir", str(root), "--model", str(root / "work/model.json"),
                 "--index", str(root / "test.sqlite"), "--output-dir", str(root / "out")],
                ["src.submission.validate_submission", "--matching", str(root / "out/matching_results.tsv"),
                 "--candidate", str(root / "out/candidate_pairs.tsv"), "--test-dir", str(root / "test"), "--check-ids"],
            ]
            for command in commands:
                result = subprocess.run([sys.executable, "-m", *command], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("PASS", result.stdout)

    def test_metric_singletons_and_macro(self):
        self.assertEqual(entity_score(set(), set()), 1)
        self.assertEqual(entity_score(set(), {"bad"}), 0)
        self.assertEqual(entity_score({"a"}, set()), 0)
        self.assertAlmostEqual(entity_score({"a", "b"}, {"a", "b", "bad"}), 5 / 7)
        self.assertEqual(macro_score({"one": set(), "two": {"x"}}, {"one": set()}), 0.5)

    def test_unicode_is_preserved(self):
        self.assertEqual(prepare(row("S1-1", name="आदित्य प्रॉपर्टीज"))["name"], "आदित्य प्रॉपर्टीज")

    def test_retrieval_unseen_country_and_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.tsv"
            with source.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row("S2-1")), delimiter="\t")
                writer.writeheader()
                writer.writerows([row("S2-1"), row("S3-1"), row("S2-2", country="US")])
            index = CandidateIndex.build(root / "index.sqlite", [source])
            index.validate_sources([source])
            anchor = prepare(row("S1-1"))
            candidates = index.candidates(anchor)
            self.assertEqual({r["entity_id"] for r in candidates}, {"S2-1", "S3-1"})
            # Broad keys are skipped, not truncated to arbitrary target IDs.
            self.assertEqual(index.candidates(anchor, max_postings=1), [])
            self.assertEqual(index.candidates(prepare(row("S1-2", name="", address=""))), [])
            index.close()
            with output_writers(root / "out") as writers:
                write_row(writers, "S1-1", ["S2-1", "S3-1"], ["S2-1", "S2-1"])
                write_row(writers, "S1-2", [], [])
                with self.assertRaises(ValueError):
                    write_row(writers, "S1-3", [], ["S2-1"])
            self.assertEqual((root / "out/matching_results.tsv").read_text(),
                             "source1_entity_id\tmatched_entity_ids\nS1-1\tS2-1\nS1-2\t\n")

    def test_learns_matching_signal(self):
        anchor = prepare(row("S1-1"))
        pairs = dict(candidate_features(anchor, [prepare(row("S2-1")),
                                                 prepare(row("S2-2", "Unrelated Bakery", "99 Other Road"))]))
        positive, negative = pairs["S2-1"], pairs["S2-2"]
        self.assertEqual(len(positive), len(FEATURE_NAMES))
        weights = fit([(positive, 1), (negative, 0)] * 30)
        self.assertGreater(probability(weights, positive), 0.9)
        self.assertLess(probability(weights, negative), 0.1)

    def test_indian_name_variants_normalize_together(self):
        a = prepare(row("S1-1", "M/s Shree Krishna Traders Pvt. Ltd.", "12 MG Rd", "IN"))
        b = prepare(row("S2-1", "SRI KRISNA TRADERS (P) LTD", "12 M.G. Road", "India"))
        self.assertEqual(a["core"], "sri krishna traders")
        self.assertEqual(a["skel"], b["skel"])
        self.assertEqual(a["country"], b["country"])
        self.assertTrue(set(keys(a)) & set(keys(b)))
        self.assertEqual(skeleton("lakshmi"), skeleton("laxmi"))
        self.assertEqual(skeleton("१२३"), "१२३")

    def test_select_top_and_extra_thresholds(self):
        scored = [("a", 0.9), ("b", 0.6), ("c", 0.3)]
        self.assertEqual(select(scored, 0.5, 0.5), {"a", "b"})
        self.assertEqual(select(scored, 0.5, 0.95), {"a"})
        self.assertEqual(select(scored, 0.95, 0.1), set())
        self.assertEqual(select([], 0.5), set())


if __name__ == "__main__":
    unittest.main()
