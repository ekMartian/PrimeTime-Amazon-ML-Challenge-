import csv
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

from cloud.launch import stage_source
from cloud.create_iam_files import policies
from sagemaker_entry import read_model

ROOT = Path(__file__).resolve().parents[1]


class SageMakerTests(unittest.TestCase):
    def test_source_bundle_excludes_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage_source(tmp)
            files = [p.relative_to(tmp).as_posix() for p in Path(tmp).rglob("*") if p.is_file()]
            self.assertIn("sagemaker_entry.py", files)
            self.assertIn("src/train.py", files)
            self.assertTrue(all(name.startswith("src/") or name in ("LICENSE", "sagemaker_entry.py") for name in files))

    def test_policy_scope(self):
        result = policies("123456789012", "ap-south-1", "example-bucket", "ExampleRole")
        caller = result["caller-policy.json"]["Statement"]
        pass_role = next(s for s in caller if s["Action"] == "iam:PassRole")
        self.assertEqual(pass_role["Resource"], "arn:aws:iam::123456789012:role/ExampleRole")
        objects = next(s for s in caller if "s3:GetObject" in s["Action"])
        self.assertEqual(objects["Resource"], "arn:aws:s3:::example-bucket/primetime/*")

    def test_model_archive_rejects_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(Path(tmp) / "model.tar.gz", "w:gz") as tar:
                member = tarfile.TarInfo("model.json")
                member.type = tarfile.SYMTYPE
                member.linkname = "/etc/passwd"
                tar.addfile(member)
            with self.assertRaises(ValueError):
                read_model(Path(tmp))

    def test_container_train_and_predict_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, country in [("train", "US"), ("test", "France")]:
                folder = root / split
                folder.mkdir()
                for source in (1, 2, 3):
                    with (folder / f"{split}_source{source}.tsv").open("w", newline="") as stream:
                        writer = csv.writer(stream, delimiter="\t")
                        writer.writerow(["entity_id", "business_name", "business_address", "country"])
                        writer.writerows([f"S{source}-{i}", f"Business {i} Services", f"{i} Market Road", country]
                                         for i in range(30))
                if split == "train":
                    with (folder / "train_ground_truth.tsv").open("w") as stream:
                        stream.write("source1_entity_id\tmatched_entity_ids\n")
                        for i in range(30):
                            stream.write(f"S1-{i}\tS2-{i},S3-{i}\n")
            env = {**os.environ, "SM_CHANNEL_TRAIN": str(root / "train"),
                   "SM_MODEL_DIR": str(root / "trained-model"),
                   "SM_OUTPUT_DATA_DIR": str(root / "train-output"),
                   "PRIMETIME_WORK_DIR": str(root / "train-work")}
            result = subprocess.run([sys.executable, str(ROOT / "sagemaker_entry.py"),
                                     "--max-anchors", "30", "--epochs", "3", "--negative-limit", "-1"],
                                    env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("validation_macro_f05=", result.stdout)
            self.assertEqual({p.name for p in (root / "trained-model").iterdir()}, {"model.json", "LICENSE"})
            self.assertFalse(list((root / "train-output").rglob("*.sqlite")))
            # Simulate SageMaker's compressed model channel, including ./ archive names.
            model_channel = root / "model-channel"
            model_channel.mkdir()
            with tarfile.open(model_channel / "model.tar.gz", "w:gz") as tar:
                tar.add(root / "trained-model/model.json", arcname="./model.json")
            env.update({"SM_CHANNEL_TEST": str(root / "test"), "SM_CHANNEL_MODEL": str(model_channel),
                        "SM_MODEL_DIR": str(root / "prediction-model"),
                        "SM_OUTPUT_DATA_DIR": str(root / "prediction-output"),
                        "PRIMETIME_WORK_DIR": str(root / "prediction-work")})
            result = subprocess.run([sys.executable, str(ROOT / "sagemaker_entry.py"), "--task", "predict"],
                                    env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("PASS", result.stdout)
            report = json.loads((root / "prediction-output/validation.json").read_text())
            self.assertEqual(report, {"status": "PASS", "check_ids": True})
            with (root / "prediction-output/matching_results.tsv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream, delimiter="\t"))), 30)


if __name__ == "__main__":
    unittest.main()
