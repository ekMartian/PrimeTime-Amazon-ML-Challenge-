"""Write project-scoped IAM policy files locally; does not call AWS or create roles."""
import argparse
import json
from pathlib import Path


def policies(account, region, bucket, role_name, prefix="primetime"):
    role = f"arn:aws:iam::{account}:role/{role_name}"
    bucket_arn = f"arn:aws:s3:::{bucket}"
    s3 = [
        {"Effect": "Allow", "Action": "s3:GetBucketLocation", "Resource": bucket_arn},
        {"Effect": "Allow", "Action": "s3:ListBucket", "Resource": bucket_arn},
        {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:AbortMultipartUpload"],
         "Resource": bucket_arn + "/" + prefix + "/*"},
    ]
    logs = f"arn:aws:logs:{region}:{account}:log-group:/aws/sagemaker/TrainingJobs*"
    trust = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Principal": {"Service": "sagemaker.amazonaws.com"},
        "Action": "sts:AssumeRole",
        "Condition": {"StringEquals": {"aws:SourceAccount": account},
                      "ArnLike": {"aws:SourceArn": f"arn:aws:sagemaker:{region}:{account}:*"}},
    }]}
    execution = {"Version": "2012-10-17", "Statement": s3 + [
        {"Effect": "Allow", "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
         "Resource": logs},
        {"Effect": "Allow", "Action": "ecr:GetAuthorizationToken", "Resource": "*"},
        {"Effect": "Allow", "Action": ["ecr:BatchCheckLayerAvailability", "ecr:GetDownloadUrlForLayer", "ecr:BatchGetImage"],
         "Resource": f"arn:aws:ecr:{region}:*:repository/sagemaker-scikit-learn"},
    ]}
    caller = {"Version": "2012-10-17", "Statement": s3 + [
        {"Effect": "Allow", "Action": ["sagemaker:CreateTrainingJob", "sagemaker:DescribeTrainingJob",
                                         "sagemaker:StopTrainingJob", "sagemaker:AddTags", "sagemaker:ListTags"],
         "Resource": f"arn:aws:sagemaker:{region}:{account}:training-job/primetime-*"},
        {"Effect": "Allow", "Action": "iam:PassRole", "Resource": role,
         "Condition": {"StringEquals": {"iam:PassedToService": "sagemaker.amazonaws.com"}}},
        {"Effect": "Allow", "Action": ["logs:DescribeLogStreams", "logs:GetLogEvents", "logs:FilterLogEvents"],
         "Resource": logs},
    ]}
    return {"trust.json": trust, "execution-policy.json": execution, "caller-policy.json": caller}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--role-name", default="PrimeTimeSageMakerExecutionRole")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/iam"))
    args = parser.parse_args()
    if not (args.account.isdigit() and len(args.account) == 12):
        parser.error("account must be a 12-digit AWS account ID")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, value in policies(args.account, args.region, args.bucket, args.role_name).items():
        path = args.output_dir / name
        path.write_text(json.dumps(value, indent=2) + "\n")
        print(path)


if __name__ == "__main__":
    main()
