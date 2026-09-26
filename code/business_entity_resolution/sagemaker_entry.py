"""SageMaker container entry point. Also runnable locally with SM_* variables."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parent


def channel(name, filenames):
    variable = "SM_CHANNEL_" + name.upper()
    if variable not in os.environ:
        raise ValueError(f"Missing {variable}; supply the '{name}' SageMaker input channel")
    folder = Path(os.environ[variable]).resolve()
    missing = [name for name in filenames if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing files in channel {folder}: {missing}")
    return folder


def run(module, *args):
    subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)],
                   cwd=SOURCE_ROOT, check=True)


def read_model(channel_dir):
    """Read only model.json from an owned model archive; never extract arbitrary paths."""
    plain = channel_dir / "model.json"
    if plain.is_file():
        return plain.read_bytes()
    archive = channel_dir / "model.tar.gz"
    with tarfile.open(archive, "r:gz") as tar:
        member = next((m for m in tar if m.name in ("model.json", "./model.json")), None)
        if member is None or not member.isfile() or member.size > 64 * 1024 * 1024:
            raise ValueError("Expected a regular model.json file (under 64 MB) in model.tar.gz")
        return tar.extractfile(member).read()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["train", "predict"], default="train")
    parser.add_argument("--max-anchors", type=int, default=5000)
    parser.add_argument("--negative-limit", type=int, default=-1,
                        help="-1 uses all targets; >=0 is smoke mode")
    parser.add_argument("--max-candidates", type=int, default=60)
    parser.add_argument("--max-postings", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--allow-smoke-model", type=int, choices=[0, 1], default=0)
    args = parser.parse_args()
    if args.negative_limit < -1:
        parser.error("negative-limit must be -1 or nonnegative")
    work = Path(os.environ.get("PRIMETIME_WORK_DIR", "/opt/ml/primetime"))
    work.mkdir(parents=True, exist_ok=False)
    data = work / "dataset"
    data.mkdir()
    temp = work / "tmp"
    temp.mkdir()
    os.environ["TMPDIR"] = str(temp)
    os.environ["SQLITE_TMPDIR"] = str(temp)
    model_dir = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    output_dir = Path(os.environ.get("SM_OUTPUT_DATA_DIR", "/opt/ml/output/data"))
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Python: {sys.version}; task={args.task}; free disk GiB={shutil.disk_usage(work).free / 2**30:.1f}", flush=True)
    if args.task == "train":
        train = channel("train", [f"train_source{s}.tsv" for s in (1, 2, 3)] + ["train_ground_truth.tsv"])
        (data / "train").symlink_to(train, target_is_directory=True)
        experiment = work / "experiment"
        command = ["--data-dir", data, "--work-dir", experiment,
                   "--max-anchors", args.max_anchors, "--max-candidates", args.max_candidates,
                   "--max-postings", args.max_postings, "--epochs", args.epochs]
        if args.negative_limit >= 0:
            command.extend(["--negative-limit", args.negative_limit])
        run("src.train", *command)
        shutil.copy2(experiment / "model.json", model_dir / "model.json")
        for name in ("metrics.json", "validation_errors.json"):
            shutil.copy2(experiment / name, output_dir / name)
        metrics = json.loads((experiment / "metrics.json").read_text())
        print(f"validation_macro_f05={metrics['validation_macro_f0.5']:.10f}", flush=True)
        if metrics["validation_candidate_recall"] is not None:
            print(f"validation_candidate_recall={metrics['validation_candidate_recall']:.10f}", flush=True)
        print(f"selected_threshold={metrics['threshold']:.4f}", flush=True)
    else:
        test = channel("test", [f"test_source{s}.tsv" for s in (1, 2, 3)])
        model_input = channel("model", [])
        (data / "test").symlink_to(test, target_is_directory=True)
        model = work / "model.json"
        model.write_bytes(read_model(model_input))
        command = ["--data-dir", data, "--model", model, "--index", work / "test.sqlite",
                   "--output-dir", work / "predictions"]
        if args.allow_smoke_model:
            command.append("--allow-smoke-model")
        run("src.predict", *command)
        # Validate before moving either output into the folder SageMaker publishes.
        run("src.submission.validate_submission",
            "--matching", work / "predictions/matching_results.tsv",
            "--candidate", work / "predictions/candidate_pairs.tsv",
            "--test-dir", test, "--check-ids")
        for name in ("matching_results.tsv", "candidate_pairs.tsv"):
            shutil.move(str(work / "predictions" / name), output_dir / name)
        shutil.copy2(model, model_dir / "model.json")
        (output_dir / "validation.json").write_text(json.dumps({"status": "PASS", "check_ids": True}) + "\n")
    shutil.copy2(SOURCE_ROOT / "LICENSE", model_dir / "LICENSE")
    (output_dir / "run_config.json").write_text(json.dumps({
        "arguments": vars(args), "python": sys.version,
        "job": os.environ.get("TRAINING_JOB_NAME"),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
