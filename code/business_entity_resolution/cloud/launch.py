"""Submit a managed CPU training job or an offline prediction job to SageMaker."""
import argparse
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stage_source(destination):
    """Whitelist source files so local indexes/data/credentials are never packaged."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for source in (ROOT / "src").rglob("*.py"):
        target = destination / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for name in ("sagemaker_entry.py", "LICENSE"):
        shutil.copy2(ROOT / name, destination / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["train", "predict"], default="train")
    parser.add_argument("--region", required=True)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--role-arn", required=True)
    parser.add_argument("--prefix", default="primetime")
    parser.add_argument("--train-s3", help="S3 prefix containing the four train TSV files directly")
    parser.add_argument("--test-s3", help="S3 prefix containing the three test TSV files directly")
    parser.add_argument("--model-s3", help="Exact S3 model.tar.gz or model.json object")
    parser.add_argument("--instance-type", default="ml.m5.xlarge")
    parser.add_argument("--volume-gb", type=int, default=50)
    parser.add_argument("--max-run-seconds", type=int, default=7200)
    parser.add_argument("--max-anchors", type=int, default=200)
    parser.add_argument("--negative-limit", type=int, default=4000,
                        help="-1 indexes all train targets; nonnegative means smoke mode")
    parser.add_argument("--max-candidates", type=int, default=60)
    parser.add_argument("--max-postings", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--allow-smoke-model", action="store_true")
    parser.add_argument("--wait", action="store_true", help="Stream logs until the remote job finishes")
    args = parser.parse_args()
    if args.task == "train" and not args.train_s3:
        parser.error("Training requires --train-s3")
    if args.task == "predict" and not (args.test_s3 and args.model_s3):
        parser.error("Prediction requires --test-s3 and --model-s3")
    if args.negative_limit < -1 or min(args.max_anchors, args.max_candidates, args.max_postings,
                                     args.epochs, args.volume_gb, args.max_run_seconds) <= 0:
        parser.error("Counts must be positive; negative-limit must be -1 or nonnegative")
    if args.task == "predict" and not args.model_s3.endswith(("/model.tar.gz", "/model.json")):
        parser.error("model-s3 must name the exact model.tar.gz or model.json object")

    # Lazy imports keep --help and packaging tests usable without cloud dependencies.
    import boto3
    import sagemaker
    from sagemaker.inputs import TrainingInput
    from sagemaker.sklearn.estimator import SKLearn

    if sagemaker.__version__ != "2.257.6":
        parser.error("Install cloud/requirements.txt in a fresh virtual environment (SDK 2.257.6)")
    session = sagemaker.Session(boto_session=boto3.Session(region_name=args.region),
                                default_bucket=args.bucket)
    prefix = args.prefix.strip("/")
    job = f"primetime-{args.task}-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    inputs = ({"train": TrainingInput(args.train_s3, input_mode="File", content_type="text/tab-separated-values")}
              if args.task == "train" else {
                  "test": TrainingInput(args.test_s3, input_mode="File", content_type="text/tab-separated-values"),
                  "model": TrainingInput(args.model_s3, input_mode="File"),
              })
    with tempfile.TemporaryDirectory(prefix="primetime-source-") as temp:
        stage_source(temp)
        estimator = SKLearn(
            entry_point="sagemaker_entry.py", source_dir=temp,
            framework_version="1.4-2", py_version="py3",
            role=args.role_arn, instance_count=1, instance_type=args.instance_type,
            volume_size=args.volume_gb, max_run=args.max_run_seconds,
            use_spot_instances=False, disable_profiler=True, debugger_hook_config=False,
            output_path=f"s3://{args.bucket}/{prefix}/jobs",
            code_location=f"s3://{args.bucket}/{prefix}/code",
            sagemaker_session=session,
            environment={"PYTHONUNBUFFERED": "1"},
            hyperparameters={"task": args.task, "max-anchors": args.max_anchors,
                             "negative-limit": args.negative_limit, "max-candidates": args.max_candidates,
                             "max-postings": args.max_postings, "epochs": args.epochs,
                             "allow-smoke-model": int(args.allow_smoke_model)},
            metric_definitions=[
                {"Name": "validation:macro_f05", "Regex": r"validation_macro_f05=([0-9.]+)"},
                {"Name": "validation:candidate_recall", "Regex": r"validation_candidate_recall=([0-9.]+)"},
            ],
            tags=[{"Key": "Project", "Value": "PrimeTime"}],
        )
        estimator.fit(inputs=inputs, job_name=job, wait=False)
    manifest = {"job_name": job, "region": args.region, "task": args.task,
                "model_s3": f"s3://{args.bucket}/{prefix}/jobs/{job}/output/model.tar.gz",
                "output_s3": f"s3://{args.bucket}/{prefix}/jobs/{job}/output/output.tar.gz",
                "arguments": vars(args)}
    runs = ROOT / "artifacts/cloud-runs"
    runs.mkdir(parents=True, exist_ok=True)
    path = runs / f"{job}.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)
    print(f"Saved job manifest: {path}", flush=True)
    if args.wait:
        estimator.logs()
    print("Job submission finished. Artifact URIs become usable after successful completion.", flush=True)


if __name__ == "__main__":
    main()
