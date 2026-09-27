import csv
import json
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
from src.features import FEATURE_NAMES, candidate_features, number_relations
from src.model import fit, lightgbm_available, probability, select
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
            models = ["logistic"] + (["lgbm"] if lightgbm_available() else [])
            for model in models:
                work, out = root / f"work-{model}", root / f"out-{model}"
                commands = [
                    ["src.train", "--data-dir", str(root), "--work-dir", str(work),
                     "--max-anchors", "30", "--epochs", "3", "--model", model],
                    ["src.predict", "--data-dir", str(root), "--model", str(work / "model.json"),
                     "--index", str(root / f"test-{model}.sqlite"), "--output-dir", str(out)],
                    ["src.submission.validate_submission", "--matching", str(out / "matching_results.tsv"),
                     "--candidate", str(out / "candidate_pairs.tsv"), "--test-dir", str(root / "test"), "--check-ids"],
                ]
                for command in commands:
                    result = subprocess.run([sys.executable, "-m", *command], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("PASS", result.stdout)
            # Parallel prediction must produce exactly the same rows as a single worker.
            parallel = root / "out-parallel"
            result = subprocess.run([sys.executable, "-m", "src.predict", "--data-dir", str(root),
                                     "--model", str(root / f"work-{models[-1]}" / "model.json"),
                                     "--index", str(root / f"test-{models[-1]}.sqlite"), "--reuse-index",
                                     "--workers", "3", "--output-dir", str(parallel)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            for name in ("matching_results.tsv", "candidate_pairs.tsv"):
                single = (root / f"out-{models[-1]}" / name).read_text().splitlines()
                multi = (parallel / name).read_text().splitlines()
                self.assertEqual(single[0], multi[0])
                self.assertEqual(sorted(single[1:]), sorted(multi[1:]))
            self.assertFalse((parallel / "shards").exists())

    def test_metric_singletons_and_macro(self):
        self.assertEqual(entity_score(set(), set()), 1)
        self.assertEqual(entity_score(set(), {"bad"}), 0)
        self.assertEqual(entity_score({"a"}, set()), 0)
        self.assertAlmostEqual(entity_score({"a", "b"}, {"a", "b", "bad"}), 5 / 7)
        self.assertEqual(macro_score({"one": set(), "two": {"x"}}, {"one": set()}), 0.5)

    def test_unicode_is_preserved(self):
        # Indian scripts are transliterated so they can match Latin-script records...
        self.assertEqual(prepare(row("S1-1", name="आदित्य प्रॉपर्टीज"))["name"], "adity propartij")
        # ...while other scripts keep their combining marks intact.
        self.assertEqual(prepare(row("S1-2", name="สวัสดี"))["name"], "สวัสดี")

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

    def test_indian_script_name_matches_english(self):
        hindi = prepare(row("S2-1", "ग्रीन कंस्ट्रक्शन प्राइवेट लिमिटेड",
                            "DOOR NO 330 KAMBAL WALA BAGHJANSATH ROAD, उत्तर प्रदेश", "India"))
        english = prepare(row("S1-1", "Green Cónstruction Private Limited",
                              "330 Kambal Wala Baghjansath Road, UP", "India"))
        self.assertEqual(hindi["skel"], english["skel"])
        self.assertIn("uttar pradesh", hindi["address"])
        self.assertIn("uttar pradesh", english["address"])
        shared = {json.loads(k)[1] for k in set(keys(hindi)) & set(keys(english))}
        self.assertIn("full_skel", shared)
        self.assertIn("addr", shared)
        self.assertEqual(prepare(row("S2-2", "తెలంగాణ", "", "India"))["core"], "telangana")

    def test_names_and_addresses_are_cleaned(self):
        a = prepare(row("S1-1", "Urology Regional Group", "026 Merrick Rd, Oyster Bay, NY", "US"))
        b = prepare(row("S2-1", "UROLOGYREGIONALGROUP.COM", "26 MERRICK ROAD, OYSTER BAY, New York", "US"))
        self.assertEqual(a["address"], b["address"])
        self.assertIn(json.dumps(["us", "nospace", "urologyregionalgroup"]), set(keys(a)) & set(keys(b)))
        self.assertEqual(prepare(row("S2-2", "Bay Committee Llc (ID: 16341)", "N/A", "US"))["core"], "bay committee")
        self.assertEqual(prepare(row("S2-3", "Onyx L.L.C.", "", "US"))["core"], "onyx")
        self.assertIn("court", prepare(row("S2-4", "x", "2156 Hierarch Ct, Grove City, OH", "US"))["address"])
        self.assertIn("connecticut", prepare(row("S2-5", "x", "1 Main St, Hartford, CT", "US"))["address"])
        self.assertEqual(prepare(row("S3-6", "x", "Bombay, MH", "India"))["address"], "mumbai maharashtra")

    def test_parallel_index_build_is_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "s2.tsv"
            with source.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row("S2-0")), delimiter="\t")
                writer.writeheader()
                writer.writerows(row(f"S2-{i}", f"Business {i} Traders", f"{i} Market Road", "India")
                                 for i in range(5000))
            dumps = []
            for workers in (1, 3):
                index = CandidateIndex.build(root / f"w{workers}.sqlite", [source], workers=workers)
                dumps.append([list(index.db.execute(f"SELECT * FROM {t} ORDER BY 1, 2"))
                              for t in ("records", "postings")])
                index.close()
            self.assertEqual(dumps[0], dumps[1])

    def test_number_relations(self):
        dropped, closeness, swapped, edits = number_relations({"111"}, {"11"})
        self.assertEqual((dropped, swapped), (1.0, 0.0))                 # dropped digit: typo
        self.assertAlmostEqual(number_relations({"3770"}, {"3769"})[1], 1 / 2)   # off by one
        self.assertAlmostEqual(number_relations({"31"}, {"40"})[1], 1 / 10)      # neighbours
        self.assertEqual(number_relations({"56"}, {"65"})[2], 1.0)                # swapped digits
        self.assertEqual(number_relations({"12"}, {"12"}), (0.0, 0.0, 0.0, 1.0))  # equal: nothing differs


    def test_stage2_rivals_twins_and_country_thresholds(self):
        from src import stage2
        claims = stage2.Claims()
        for anchor, p in [("A", 0.9), ("B", 0.7), ("C", 0.8)]:
            claims.add(anchor, "T", p)
        self.assertEqual(claims.rival("A", "T"), 0.8)   # best claimant other than A
        self.assertEqual(claims.rival("C", "T"), 0.9)
        self.assertEqual(claims.rival("A", "unclaimed"), 0.0)
        rows = {t: prepare(row(t, "Sai Traders", "12 Market Road", "India")) for t in ("S2-1", "S3-1")}
        rows["S3-9"] = prepare(row("S3-9", "Other Name", "99 Lake View", "India"))
        base = {t: [0.0] * len(FEATURE_NAMES) for t in rows}
        local = {t: f for t, _, f in stage2.local_features([("S2-1", 0.95), ("S3-1", 0.4), ("S3-9", 0.3),
                                                            ("S2-7", 0.01)], rows, base, 60)}
        self.assertNotIn("S2-7", local)                   # below the floor
        twin = stage2.LOCAL.index("twin_similarity") + len(stage2.BASE)
        self.assertEqual(local["S3-1"][twin], 1.0)        # identical to the confident S2 record
        self.assertEqual(local["S3-9"][twin], 0.0)
        thresholds = {"threshold": 0.5, "threshold_extra": 0.5, "by_country": {"india": [0.9, 0.9]}}
        scored = {"A": [("X", 0.7)], "B": [("Y", 0.7)]}
        picked = stage2.decide(scored, {"A": "india", "B": "france"}, thresholds)
        self.assertEqual(picked, {"A": set(), "B": {"Y"}})   # unseen country uses global thresholds
        both = stage2.decide({"A": [("X", 0.7)], "B": [("X", 0.8)]}, {}, thresholds)
        self.assertEqual(both, {"A": set(), "B": {"X"}})      # a record stays with its best claimant


    def test_rarity_features_and_script_fixes(self):
        from src.features import rarity_features
        common = {"blue": 0.2, "exports": 0.2, "center": 0.1}
        idf = lambda t: common.get(t, 0.9)
        make = lambda name: prepare(row("S1-1", name, "", "India"))
        other = rarity_features(make("Blue Technology"), make("Blue Food"), idf)
        noise = rarity_features(make("Kiran Marine"), make("Kiran Marine Center"), idf)
        typo = rarity_features(make("Shiv Construction"), make("Shiv Consrtsction"), idf)
        self.assertGreater(other[1], 0.8)                     # rare word missing from the other name
        self.assertLess(noise[2], 0.2)                        # extra common word only
        self.assertEqual(typo[1:3], [0.0, 0.0])               # near-spelling counts as the same word
        self.assertGreater(noise[0], other[0])
        skel = lambda name: make(name)["skel"]
        self.assertEqual(skel("First Infotech"), skel("ஃபர்ஸ்ட் இன்ஃபோடெக்"))
        self.assertEqual(skel("Perfect Consulting"), skel("ପର୍ଫେକ୍ଟ୍ କନସଲଟିଂ"))
        self.assertEqual(skel("Lotus Infra"), skel("லோட்டஸ் இன்ஃப்ரா"))
        self.assertEqual(skel("Green Investments"), skel("ഗ്രീൻ ഇൻവെസ്റ്റ്മെന്റ്സ്"))
        self.assertEqual(make("Value 8est")["core"], "value best")
        self.assertEqual(make("BABA DI6ITAL MEDIA")["core"], "baba digital media")


if __name__ == "__main__":
    unittest.main()
