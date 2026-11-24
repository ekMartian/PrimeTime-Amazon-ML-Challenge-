# Run PrimeTime on Amazon SageMaker AI

This guide launches the existing pipeline from your Mac onto a managed SageMaker
CPU instance. You do not need Docker, a GPU, an endpoint, or a running Studio
notebook. SageMaker downloads S3 inputs, executes the Python entry point, uploads
the model/reports, and releases the training instance when the job ends.

The same launcher also supports offline prediction using a second Training Job as
a batch worker. This is explicitly a managed Training Job, not Batch Transform or
a Processing Job. It runs the repository's whole-dataset retrieval/prediction code
and writes the two submission files; it does not create a hosted endpoint.

Implementation checked locally with nine tests. AWS account permissions, regional
capacity, and live container execution have NOT been tested in your account. The
commands below create billable resources only when you run them.

**1. Understand what runs where**

- Your Mac: AWS authentication, SDK launcher, source upload, job monitoring.
- S3: input TSVs, a small code archive, trained model, metrics, predictions.
- SageMaker: candidate indexing, feature construction, model training/inference.

The classifier remains our handwritten logistic regression; the AWS Scikit-learn
container supplies a managed Python runtime. This does not replace the model with
Scikit-learn. The launcher pins SDK **2.257.6**, using the **v2 SKLearn API**, and
container framework **1.4-2**. Do not substitute an unpinned SDK v3 install: its API
differs. AWS lists 1.4-2 as supported, and the pinned SDK has its regional image map.
[AWS supported runtimes](https://docs.aws.amazon.com/sagemaker/latest/dg/sklearn.html),
[pinned SDK image map](https://github.com/aws/sagemaker-python-sdk/blob/v2.257.6/src/sagemaker/image_uri_config/sklearn.json).

This implementation is mostly single-process Python/SQLite. More GPUs or multiple
instances do not accelerate it. The launcher deliberately uses one CPU instance.
It uses On-Demand capacity: interrupted jobs cannot resume, so Spot is not enabled.

**2. Check AWS prerequisites**

Use an AWS account or lab account that permits SageMaker Training Jobs. Choose one
region and keep the bucket and jobs there; examples use Mumbai (`ap-south-1`).
In Service Quotas → Amazon SageMaker AI, check that your account has at least one
`ml.m5.xlarge` Training Job instance available; later examples use `ml.m5.2xlarge`.
Request a quota increase or choose an allowed CPU instance when necessary. Studio
instance quotas and Training Job quotas are different.
[AWS quotas](https://docs.aws.amazon.com/sagemaker/latest/dg/regions-quotas.html).

You need two identities:

- **Launcher identity**: your AWS CLI/Studio credentials, allowed to upload files,
  submit/describe/stop jobs, read logs, and pass the execution role.
- **SageMaker execution role**: assumed by the remote job, allowed to access project
  S3 objects, pull the AWS container, and write CloudWatch logs.

The IAM setup in step 5 requires an administrator or existing IAM administration
permissions. A lab may already provide an execution role; use that role and have
the lab administrator grant the required project access instead of creating one.
Do not run the pipeline using AWS root credentials.

**3. Install tools and authenticate on your Mac**

Install AWS CLI v2 if `aws --version` is unavailable. The official macOS installer:

```bash
curl "https://awscli.amazonaws.com/AWSCLIV2.pkg" -o /tmp/AWSCLIV2.pkg
sudo installer -pkg /tmp/AWSCLIV2.pkg -target /
aws --version
```

[Official AWS CLI installation instructions](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html).

If your organization uses IAM Identity Center, configure and sign in to a profile:

```bash
aws configure sso --profile primetime
aws sso login --profile primetime
export AWS_PROFILE=primetime
aws sts get-caller-identity
```

Use the SSO portal URL/region supplied by your organization. If you already have
working credentials, keep that profile. Lab credentials may instead require an
access key, secret, AND session token as instructed by the lab; do not paste them
into source files or commit them. The execution role ARN is not a login credential.
[AWS SSO setup](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sso.html).

Create a separate launcher environment using Python 3.12:

```bash
cd /Users/ashwath/Documents/GitHub/PrimeTime-Amazon-ML-Challenge-/code/business_entity_resolution
python3 --version
python3 -m venv .venv-sagemaker
source .venv-sagemaker/bin/activate
python -m pip install --upgrade pip
python -m pip install -r cloud/requirements.txt
python -c 'import sagemaker; print(sagemaker.__version__)'
python -m unittest discover -s tests -v
mkdir -p artifacts
python -m pip freeze > artifacts/sagemaker-launcher-lock.txt
```

The version check should print `2.257.6`. The root `requirements.txt` remains
standard-library-only; cloud SDK packages are launcher dependencies and are not
installed into the remote training source directory.

**4. Set project variables and create a bucket**

Continue in the same terminal; environment variables do not persist into new shells.
The bucket name below is derived from your account and region. Use an existing
private project bucket if one is already provisioned.

```bash
export PRIMETIME_REGION=ap-south-1
export PRIMETIME_ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
export PRIMETIME_BUCKET="primetime-${PRIMETIME_ACCOUNT}-${PRIMETIME_REGION}"
export PRIMETIME_ROLE_NAME=PrimeTimeSageMakerExecutionRole
export PRIMETIME_ROLE_ARN="arn:aws:iam::${PRIMETIME_ACCOUNT}:role/${PRIMETIME_ROLE_NAME}"
export PRIMETIME_DATA=/Users/ashwath/Desktop/student_resource/dataset

aws s3 mb "s3://${PRIMETIME_BUCKET}" --region "$PRIMETIME_REGION"
```

Skip `mb` if the bucket already exists and you own it. The following policy examples
assume the standard commercial AWS partition (`arn:aws`) and the default S3 prefix
`primetime`. If you change that prefix in the launcher, update the policies too.
The examples use default S3 encryption; a custom KMS key also needs appropriate
KMS permissions and a key policy for both identities.

**5. Configure IAM once**

Generate three project-specific JSON files without calling AWS:

```bash
python cloud/create_iam_files.py \
  --account "$PRIMETIME_ACCOUNT" \
  --region "$PRIMETIME_REGION" \
  --bucket "$PRIMETIME_BUCKET" \
  --role-name "$PRIMETIME_ROLE_NAME"
```

The files are `artifacts/iam/trust.json`, `execution-policy.json`, and
`caller-policy.json`. The trust policy allows SageMaker to assume the role in your
account/region. The execution policy scopes object read/write to this bucket's
`primetime/*` prefix, allows bucket listing/location, container pull, and job logs.
The caller policy permits project jobs and `iam:PassRole` for this exact role.

An administrator can create the remote execution role with:

```bash
aws iam create-role \
  --role-name "$PRIMETIME_ROLE_NAME" \
  --assume-role-policy-document file://artifacts/iam/trust.json

aws iam put-role-policy \
  --role-name "$PRIMETIME_ROLE_NAME" \
  --policy-name PrimeTimeTrainingAccess \
  --policy-document file://artifacts/iam/execution-policy.json
```

The administrator must also attach `caller-policy.json` to the identity you use to
launch jobs: an IAM user/role policy or the relevant Identity Center permission set.
For example, **only if your launcher uses an IAM user**, the administrator can run:

```bash
aws iam put-user-policy \
  --user-name YOUR_EXISTING_IAM_USER_NAME \
  --policy-name PrimeTimeLauncherAccess \
  --policy-document file://artifacts/iam/caller-policy.json
```

Replace that placeholder; do not use this command for an SSO role. Existing
permissions may already cover the caller policy. Account SCPs, permission boundaries,
bucket policies, or lab restrictions can still deny actions. Allow a short time
for newly created IAM permissions to propagate.

[AWS execution-role and PassRole documentation](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-roles.html).

**6. Upload the supplied data**

Upload the train directory contents directly under the train prefix:

```bash
aws s3 sync "$PRIMETIME_DATA/train/" \
  "s3://${PRIMETIME_BUCKET}/primetime/data/train/" \
  --exclude "*" --include "*.tsv" --region "$PRIMETIME_REGION"

aws s3 sync "$PRIMETIME_DATA/test/" \
  "s3://${PRIMETIME_BUCKET}/primetime/data/test/" \
  --exclude "*" --include "*.tsv" --region "$PRIMETIME_REGION"

aws s3 ls "s3://${PRIMETIME_BUCKET}/primetime/data/train/" \
  --region "$PRIMETIME_REGION"
```

The train listing must show these four basenames:

```text
train_source1.tsv
train_source2.tsv
train_source3.tsv
train_ground_truth.tsv
```

Test has `test_source1.tsv`, `test_source2.tsv`, and `test_source3.tsv`. Avoid an
extra nested `train/train/` or `test/test/` directory. Training receives only the
train channel; test records and test labels are not used for training.

The local dataset occupies about 2.3 GB. Smoke mode still downloads/scans the full
training TSVs, then builds a limited in-memory training sample and disk index. It
limits computation/index size, not input transfer. These TSVs are not suitable for
Pipe input: the launcher uses SageMaker **File** input mode.

**7. Launch a small smoke training job first**

```bash
python cloud/launch.py \
  --task train \
  --region "$PRIMETIME_REGION" \
  --bucket "$PRIMETIME_BUCKET" \
  --role-arn "$PRIMETIME_ROLE_ARN" \
  --train-s3 "s3://${PRIMETIME_BUCKET}/primetime/data/train/" \
  --instance-type ml.m5.xlarge \
  --volume-gb 50 \
  --max-run-seconds 7200 \
  --max-anchors 200 \
  --negative-limit 4000 \
  --epochs 15
```

This starts a paid job. The example requests 50 GB of job storage and a two-hour
maximum runtime; these are limits/allocations, not a runtime estimate. A reduced
target pool includes all sampled anchors' known targets plus 4,000 distractors.
Use its score only as a functionality check.

The launcher uploads a whitelist of Python source files and the license, never your
local dataset, virtual environment, SQLite files, or credentials. It prints a job
name such as `primetime-train-...`, saves a manifest under `artifacts/cloud-runs/`,
and returns once submission succeeds. The remote job continues if your Mac closes.
Add `--wait` to stream logs and wait in the launching terminal.

**8. Monitor, inspect failures, or stop the job**

Copy the actual printed job name:

```bash
export PRIMETIME_JOB=PASTE_THE_ACTUAL_TRAINING_JOB_NAME

aws sagemaker describe-training-job \
  --training-job-name "$PRIMETIME_JOB" \
  --region "$PRIMETIME_REGION" \
  --query '{Status:TrainingJobStatus,Stage:SecondaryStatus,Failure:FailureReason}'

aws logs tail /aws/sagemaker/TrainingJobs \
  --log-stream-name-prefix "${PRIMETIME_JOB}/" \
  --region "$PRIMETIME_REGION" --follow
```

Log streams may take a few minutes to appear. The console also shows the job under
SageMaker AI → Training → Training jobs. Metric names are `validation:macro_f05`
and `validation:candidate_recall`; they appear near the end of training.

Ctrl-C ends local log viewing; it does **not** stop a submitted job. To stop the
remote computation explicitly:

```bash
aws sagemaker stop-training-job \
  --training-job-name "$PRIMETIME_JOB" --region "$PRIMETIME_REGION"
```

There is no checkpoint resume. A failed/stopped/timed-out run must start over. Code
or parameter edits on your Mac do not alter a job that has already been submitted.

**9. Download the trained model and metrics**

Wait until `TrainingJobStatus` is `Completed`. A failed job may still have an output
archive with diagnostic information, but that is not a successful trained model.

```bash
export PRIMETIME_DOWNLOAD="artifacts/downloads/${PRIMETIME_JOB}"
mkdir -p "$PRIMETIME_DOWNLOAD/model" "$PRIMETIME_DOWNLOAD/reports"

export PRIMETIME_MODEL_S3=$(aws sagemaker describe-training-job \
  --training-job-name "$PRIMETIME_JOB" --region "$PRIMETIME_REGION" \
  --query ModelArtifacts.S3ModelArtifacts --output text)

aws s3 cp "$PRIMETIME_MODEL_S3" "$PRIMETIME_DOWNLOAD/model.tar.gz" \
  --region "$PRIMETIME_REGION"
aws s3 cp "s3://${PRIMETIME_BUCKET}/primetime/jobs/${PRIMETIME_JOB}/output/output.tar.gz" \
  "$PRIMETIME_DOWNLOAD/output.tar.gz" --region "$PRIMETIME_REGION"

tar -xzf "$PRIMETIME_DOWNLOAD/model.tar.gz" -C "$PRIMETIME_DOWNLOAD/model"
tar -xzf "$PRIMETIME_DOWNLOAD/output.tar.gz" -C "$PRIMETIME_DOWNLOAD/reports"
python -m json.tool "$PRIMETIME_DOWNLOAD/reports/metrics.json"
```

Only extract your own job artifacts. `model.tar.gz` contains `model.json` and the
license. `output.tar.gz` contains `metrics.json`, `validation_errors.json`, and
`run_config.json`. The job's SQLite index is temporary and is not uploaded, so a new
training job builds a fresh index. Keep the local job manifest alongside the model
to record the input S3 URIs and compute parameters.

SageMaker packages `/opt/ml/model` as the model artifact and `/opt/ml/output/data`
as the additional output artifact. Compression/upload also take billable time.
[AWS storage paths](https://docs.aws.amazon.com/sagemaker/latest/dg/model-train-storage-env-var-summary.html),
[AWS training output](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-training-algo-output.html).

**10. Scale training after the smoke job succeeds**

An intermediate experiment can use 2,000 anchors and 50,000 distractors. Change
`--max-anchors 2000 --negative-limit 50000` in step 7, optionally giving it a longer
runtime. Its validation still uses a reduced target pool.

For retrieval against the **complete training target universe**, run:

```bash
python cloud/launch.py \
  --task train \
  --region "$PRIMETIME_REGION" \
  --bucket "$PRIMETIME_BUCKET" \
  --role-arn "$PRIMETIME_ROLE_ARN" \
  --train-s3 "s3://${PRIMETIME_BUCKET}/primetime/data/train/" \
  --instance-type ml.m5.2xlarge \
  --volume-gb 300 \
  --max-run-seconds 86400 \
  --max-anchors 5000 \
  --negative-limit -1 \
  --max-candidates 60 \
  --max-postings 200 \
  --epochs 20
```

Here **`--negative-limit -1`** is the cloud wrapper's explicit full-target setting.
The local `src.train` CLI instead uses omission of `--negative-limit` for this mode;
do not pass `-1` directly to `src.train`.

This indexes about 10.32 million S2/S3 records but trains the classifier from pairs
for **5,000 sampled S1 anchors**, not all 2.2 million anchors. Training on all anchors
with the current code would accumulate an enormous feature list in memory and needs
a streaming/batched training redesign. Do not simply change max-anchors to millions.

The larger instance/storage and 24-hour limit are starting allocations, not measured
requirements or a guarantee of completion. Inspect disk/RAM and runtime on smaller
runs first. SQLite tables, secondary indexes, and index-build temporary files can
be much larger than the TSV input. More RAM may help larger samples, but additional
CPU cores will not automatically parallelize the current algorithm.

The threshold is tuned on the same holdout used for the reported validation score.
Use another untouched holdout for a final unbiased estimate. Refit-on-all-samples
can shift calibration. SageMaker deployment does not change these modeling limits.

**11. Generate predictions on SageMaker**

After the full-target training job completes, set `PRIMETIME_JOB` to that new job
and repeat step 9 to obtain its `PRIMETIME_MODEL_S3`. Do not accidentally reuse the
earlier smoke model URI. Then launch the offline prediction worker:

```bash
python cloud/launch.py \
  --task predict \
  --region "$PRIMETIME_REGION" \
  --bucket "$PRIMETIME_BUCKET" \
  --role-arn "$PRIMETIME_ROLE_ARN" \
  --test-s3 "s3://${PRIMETIME_BUCKET}/primetime/data/test/" \
  --model-s3 "$PRIMETIME_MODEL_S3" \
  --instance-type ml.m5.2xlarge \
  --volume-gb 300 \
  --max-run-seconds 172800
```

This is a second paid Training Job with a 48-hour ceiling, not a predicted runtime.
It indexes the test targets, scores every test S1 entity, and runs the official
validator with `--check-ids`. Only successfully validated TSVs are moved into the
published output directory. The validator can require substantial RAM because it
loads IDs and candidate lists; a larger-memory instance may be necessary for the
full output. The pipeline's full-scale RAM/runtime have not been benchmarked.

The `model` input channel is the exact `model.tar.gz` object, not its containing S3
folder. The wrapper reads only `model.json` from the archive. A smoke model is
rejected by default; `--allow-smoke-model` is only for deliberate functionality
tests, not a recommended leaderboard submission.

Monitor the printed `primetime-predict-...` name using step 8. On completion:

```bash
export PRIMETIME_PREDICT_JOB=PASTE_THE_ACTUAL_PREDICTION_JOB_NAME
export PRIMETIME_PREDICT_DOWNLOAD="artifacts/downloads/${PRIMETIME_PREDICT_JOB}"
mkdir -p "$PRIMETIME_PREDICT_DOWNLOAD/results"

aws s3 cp "s3://${PRIMETIME_BUCKET}/primetime/jobs/${PRIMETIME_PREDICT_JOB}/output/output.tar.gz" \
  "$PRIMETIME_PREDICT_DOWNLOAD/output.tar.gz" --region "$PRIMETIME_REGION"
tar -xzf "$PRIMETIME_PREDICT_DOWNLOAD/output.tar.gz" \
  -C "$PRIMETIME_PREDICT_DOWNLOAD/results"

cat "$PRIMETIME_PREDICT_DOWNLOAD/results/validation.json"
```

`validation.json` should report `PASS` and `check_ids: true`. The results folder also
contains `matching_results.tsv`, `candidate_pairs.tsv`, and `run_config.json`.
Place the TSVs in the submission package's root `output/` directory. Upload only
`matching_results.tsv` to the leaderboard; both belong in the final ZIP.

**12. If you prefer SageMaker Studio**

The primary workflow above already runs compute on SageMaker; Studio is optional.
To launch from Studio instead, open a JupyterLab terminal, copy/clone the updated
repository there, create the same `.venv-sagemaker`, and run the launcher commands.
Upload the original local data from your Mac first; `/Users/ashwath/...` does not
exist inside Studio. The launcher only needs S3 input URIs, not local dataset files.

Use the Studio execution-role credentials automatically; do not export a local
`AWS_PROFILE` unless that profile actually exists inside Studio. To identify that
role with this pinned SDK from a Studio Python session:

```python
import sagemaker
print(sagemaker.get_execution_role())
```

Set `PRIMETIME_ROLE_ARN` to that role or the project's training role. The Studio role
acts as the launcher identity and needs the caller-policy permissions, including
PassRole. If the same role is used for both purposes it needs both policies. Stop
the Studio space when you finish; its compute lifecycle is separate from jobs.

**13. Troubleshooting and cost control**

- `ModuleNotFoundError: sagemaker.sklearn`: activate the dedicated environment and
  install `cloud/requirements.txt`; do not mix v2 examples with SDK v3.
- `AccessDenied` for `iam:PassRole`: fix the launcher identity's permission for the
  exact execution role. Adding S3 permissions to the remote role does not fix this.
- S3 `AccessDenied`: check both identities, bucket region/policy, the `primetime/*`
  object prefix, and any KMS key. Include the code prefix as well as the data prefix.
- `ResourceLimitExceeded`: request the relevant **Training Job** instance quota in
  the selected region. Changing the Studio machine does not raise that quota.
- `InsufficientInstanceCapacity`: retry later or use another permitted CPU type.
- Missing `train_source1.tsv`: the S3 prefix likely contains an extra directory.
- `database or disk is full`: raise `--volume-gb`; the TSV size is not the index size.
- Exit 137 / killed process: inspect logs for out-of-memory evidence; reduce anchors
  and candidate caps or use more RAM. The official validator is also memory-heavy.
- Timeout: the run is not resumable; use the observed progress to choose a larger
  `--max-run-seconds`, then launch a fresh job. Do not enable Spot without adding
  checkpoint/resume support first.
- `FileExistsError` while locally testing the wrapper: use a new `PRIMETIME_WORK_DIR`.
  Cloud jobs start with fresh local storage.

Instance time, training storage, S3, and logs can incur charges. Runtime includes
more than classifier epochs: downloads, indexing, feature construction, and output
compression/upload can dominate. Start with step 7; check the current price for your
region and instance before larger runs. Completed jobs release training compute,
while stored S3 artifacts/logs remain. No endpoint is created by these scripts.
[SageMaker pricing](https://aws.amazon.com/sagemaker/ai/pricing/).

**Python source provided in this folder/repository**

- `cloud/launch.py`: constructs the v2 SKLearn estimator, stages code, supplies File
  input channels, and saves the submitted job manifest.
- `sagemaker_entry.py`: adapts SM_CHANNEL_TRAIN / SM_CHANNEL_TEST / SM_CHANNEL_MODEL,
  invokes the existing CLI, and publishes model/reports to SageMaker output paths.
- `cloud/create_iam_files.py`: generates the trust, execution, and caller policies.
- `tests/test_sagemaker.py`: locally tests packaging, policy scope, archive handling,
  and the train/predict container contract without making AWS calls.

All defaults and resource choices are explicit in these files. No AWS resources
have been created by adding them to the repository.
