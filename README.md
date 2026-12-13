# Lifespan Predictor SDK

Survival analysis with deep learning via AWS SageMaker. This SDK provides a
Python interface to train and deploy DeepSurv survival models using
SageMaker's managed training infrastructure. Additional model types are
coming soon.

## Which product?

The algorithm is sold on AWS Marketplace as two products. **The same SDK works
with both**; only the algorithm ARN you pass it differs. The
[product page](https://kooditurva.fi/lifespan-predictor/?utm_source=github&utm_medium=sdk-readme&utm_campaign=lifespan-predictor-launch&utm_content=lifespan-predictor-sdk)
has a demo video, the free tier's listing, and a contact form for the paid product.

- **Free Tier Lifespan Predictor**: public, with no software charge. Training is
  capped at **100 units**, counted as distinct values of the `unit` column in
  your training data. Validation data, test data and inference are not capped.
  A training job over the cap fails before training starts, with a
  `FailureReason` naming the limit.
- **Lifespan Predictor**: no cap. It is offered privately: contact
  **info@kooditurva.fi**.

Subscribe to a product on AWS Marketplace, then train against its algorithm ARN
for your region. Every subscriber in a region uses the same ARN; your
subscription is what grants access to it.

| Product | Region | Algorithm ARN |
|---|---|---|
| Free Tier Lifespan Predictor | `eu-west-1` | `arn:aws:sagemaker:eu-west-1:985815980388:algorithm/free-tier-lifespan-predictor-m-61cb7b65231331099f089cbf75f4410e` |
| Lifespan Predictor | `eu-west-1` | `arn:aws:sagemaker:eu-west-1:985815980388:algorithm/lifespan-predictor-mp-1-3-0-33027b24c93538a1b3138231915c3e1d` |

To find the ARN in the AWS console instead: open **AWS Marketplace → Manage
subscriptions**, choose the product, then **Continue to configuration**, and
pick your region. The page shows the algorithm ARN.

You pay AWS for the SageMaker instances your jobs run on, with either product.

## Installation

```bash
# Install the wheel directly
pip install "https://github.com/kooditurva/lifespan-predictor-sdk/releases/download/v1.3.0/lifespan_predictor-1.3.0-py3-none-any.whl"

# Or add to an existing uv project
uv add "lifespan-predictor @ git+https://github.com/kooditurva/lifespan-predictor-sdk@v1.3.0"
```

See the [Releases page](https://github.com/kooditurva/lifespan-predictor-sdk/releases)
for other versions, and [CHANGELOG.md](./CHANGELOG.md) for what each one changed.

**Install a release.** Every tag has passed the SDK's tests and its sample
notebook against the free tier of the algorithm version it names. A tag with no
published release has passed them, but has not been released yet.

## Version Alignment

SDK version `X.Y.Z` is the algorithm version it was tested against, and works
with algorithm version `X.Y.*`. A version such as `X.Y.Z.post1` is a re-release
of the SDK alone, for the same algorithm version. A mismatched major.minor
produces a warning at training time.

## API Reference

**[kooditurva.github.io/lifespan-predictor-sdk](https://kooditurva.github.io/lifespan-predictor-sdk/)**
documents every class and function the package exports: the model's
configuration keys, how `fit()` trains once or tunes, the result types, and how
to run a hyperparameter search of your own. It is built from the latest
release.

## Quick Start

Subscribe to a product (see [Which product?](#which-product)), set your
environment variables, then train a DeepSurv model on the NASA Turbofan Engine
dataset. The ARN below is the free tier's in `eu-west-1`; use the one for your
product and region.

```bash
export SAGEMAKER_ALGORITHM_ARN='arn:aws:sagemaker:eu-west-1:985815980388:algorithm/free-tier-lifespan-predictor-m-61cb7b65231331099f089cbf75f4410e'
export SAGEMAKER_ROLE_ARN='arn:aws:iam::ACCOUNT:role/service-role/YOUR-SageMaker-ExecutionRole'
# Optional: the S3 bucket for training data and model artifacts. Without it,
# SageMaker's default bucket for your account and region is used.
export SAGEMAKER_BUCKET='your-bucket'
```

> **Need a SageMaker role?** Run
> `scripts/setup-sagemaker-role.sh [ROLE_NAME]` to create one with the
> required permissions. If you bring your own, it must be able to read and
> write your bucket and call `sagemaker:DescribeAlgorithm` and
> `sagemaker:DescribeModelPackage`: SageMaker reads a subscribed algorithm as
> this role.

```python
import os
from lifespan_predictor_sdk import SurvivalModel, download_nasa_dataset, get_nasa_train_dataframe, get_nasa_test_dataframe

# Download NASA Turbofan Engine dataset (FD001 has 100 units, within the free tier's cap)
data_dir = "data/nasa"
download_nasa_dataset(data_dir)
train_df = get_nasa_train_dataframe(data_dir, datasets=[1])
test_df, test_labels_df = get_nasa_test_dataframe(data_dir, datasets=[1])

# Train a DeepSurv model on SageMaker
model = SurvivalModel({
    "model_type": "deepsurv",
    "algorithm_arn": os.environ["SAGEMAKER_ALGORITHM_ARN"],
    "instance_type": "ml.m5.large",
    "num_nodes": [24],
    "epochs": 30,
    "rolling_means": [5, 10, 20, 30],
    "max_rul": 125,
    "calibration": None,
})

model.fit(train_df, val_split=0.2, test_df=test_df, test_labels_df=test_labels_df)

# View results
model.get_evaluation_result().report()
```

### Predicting

`deploy()` creates a model for batch transform; each prediction runs a batch
transform job. Pass `endpoint_instance_type` to host it on a real-time endpoint
instead, which answers in seconds but is billed for as long as it exists.
`delete()` removes whatever `deploy()` created.

```python
model.deploy()                                     # batch transform
mean_times = model.predict_mean(test_df)           # expected time to event
curves = model.predict(test_df)                    # survival curves, one column per row
model.delete()

model.deploy(endpoint_instance_type="ml.m5.large") # real-time endpoint
curves = model.predict(test_df)
model.delete()                                     # stops the endpoint's billing
```

> An endpoint needs your credentials to allow `sagemaker:CreateEndpointConfig`,
> `CreateEndpoint`, `DescribeEndpoint`, `InvokeEndpoint`, `DeleteEndpoint` and
> `DeleteEndpointConfig`. A real-time request is limited to 6 MB; use batch
> transform for larger inputs.

### An interpretable model: `coxph`

With few failures to learn from, a neural network is hard to trust. `"coxph"` is a
penalised linear Cox model: each feature's effect on risk is one number you can
read. `coxph_penalizer` and `coxph_l1_ratio` set its penalty, and both can be tuned.

```python
model = SurvivalModel({
    "model_type": "coxph",
    "algorithm_arn": os.environ["SAGEMAKER_ALGORITHM_ARN"],
    "max_rul": 125,
    "coxph_penalizer": 0.1,
})
model.fit(train_df, val_split=0.2, test_df=test_df, test_labels_df=test_labels_df)

effects = model.get_global_analysis()    # how the model acts on any unit
effects.feature_effects                  # each feature's effect on the log-hazard
effects.plot_hazard_ratios()

model.deploy()
model.predict(test_df)
local = model.get_local_analysis()       # what drives each predicted unit's risk
local.top_drivers(local.feature_groups())
local.cluster_units(2)                   # units at risk for the same reason
model.delete()
```

`get_global_analysis()` gives the coefficients, hazard ratios with their
intervals, and a proportional-hazards test. `get_local_analysis()` splits each
predicted unit's risk exactly into the features that raise or lower it. Its
methods group features that carry the same information, name each unit's top
driver, and cluster units whose risk has the same explanation.

## Examples

The notebooks in [`examples/free/`](examples/free) run on the free tier. Each needs
the environment variables from the [Quick Start](#quick-start) and submits billed
SageMaker jobs.

[`sagemaker_coxph_demo.ipynb`](examples/free/sagemaker_coxph_demo.ipynb) runs the
whole workflow with the `coxph` model on NASA's turbofan engine data. It tunes the
model's penalty, reads both analyses, creates a SageMaker model, runs a batch
transform and explains what drives each engine's risk, scores the predictions,
predicts through a real-time endpoint, and cleans up: three training jobs, two
batch transforms and an endpoint.

[See it with the output of the run that tested
v1.3.0](https://github.com/Kooditurva/lifespan-predictor-sdk/blob/v1.3.0/examples/free/sagemaker_coxph_demo.ipynb)
before running it yourself.

[`sagemaker_coxph_fd003_demo.ipynb`](examples/free/sagemaker_coxph_fd003_demo.ipynb)
trains the same model on FD003, whose engines fail in one of two ways, and finds
the two failure modes: it groups the sensors with `feature_groups()`, clusters
the riskiest engines by their explanations with `cluster_units()`, and checks
the clusters against the raw sensor drift. It then clusters the training
engines' explanations at failure to label each with its mode, trains one Cox
model per mode, and compares its test scores with the single model's.
`predict_cumulative_incidence()` splits each engine's failure probability
between the modes, the curves adding up to `1 − S(t)`. Two training jobs and
four batch transforms.

[`sagemaker_coxph_horizon_demo.ipynb`](examples/free/sagemaker_coxph_horizon_demo.ipynb)
lets `fit()` choose the RUL cap `max_rul` from a set of candidates, compared only on
forecasts within a `decision_horizon`: the remaining life you plan maintenance
around. One training job tunes, chooses the cap, trains and scores; nothing is
deployed.

The notebooks in [`examples/paid/`](examples/paid) need the paid product, which
trains the DeepSurv model; the free tier trains the Cox model only.

[`sagemaker_deepsurv_demo.ipynb`](examples/paid/sagemaker_deepsurv_demo.ipynb) runs the whole
workflow with the `deepsurv` model on FD001: it tunes the network, creates a
SageMaker model, runs a batch transform, scores the predictions, predicts through
a real-time endpoint, and cleans up. [See it with the output of the run that
tested v1.3.0](https://github.com/Kooditurva/lifespan-predictor-sdk/blob/v1.3.0/examples/paid/sagemaker_deepsurv_demo.ipynb).

[`sagemaker_deepsurv_fd003_modes_demo.ipynb`](examples/paid/sagemaker_deepsurv_fd003_modes_demo.ipynb)
labels FD003's training engines with the failure mode their sensors drifted
towards and trains one DeepSurv model per mode. One training job
and two batch transforms. [See it with the output of the run that tested
v1.3.0](https://github.com/Kooditurva/lifespan-predictor-sdk/blob/v1.3.0/examples/paid/sagemaker_deepsurv_fd003_modes_demo.ipynb).

## Running the Tests

The tests that need no AWS account run on every push. To run them, and the cloud
tests against a real algorithm, from your own clone:

```bash
export SAGEMAKER_ROLE_ARN='arn:aws:iam::ACCOUNT:role/service-role/YOUR-SageMaker-ExecutionRole'
export SAGEMAKER_ALGORITHM_ARN='...'   # optional: your subscription's ARN
export SAGEMAKER_BUCKET='your-bucket'  # optional
python scripts/run_cloud_tests.py
```

It builds the wheel, installs it in a fresh virtual environment, runs the local
tests, and then the cloud tests against the installed wheel. The cloud tests
start SageMaker training and batch transform jobs in your account, which are
billed. With `--notebook` it then runs the notebooks in `examples/` too, as a
release does; those in `examples/paid/` need the paid product. Without `SAGEMAKER_ALGORITHM_ARN` it uses the free tier's ARN in
`eu-west-1`. Arguments after `--` go to pytest, for example
`python scripts/run_cloud_tests.py -- -k inference`.

The `SDK Cloud Tests` workflow runs the same script, one part per job:
`build` builds the wheel and runs the local tests, then `cloud` runs the cloud
tests and `record NOTEBOOK` records one notebook, each with that wheel. To run
it in a fork, set the `AWS_ROLE_ARN` secret to a role GitHub may assume through
OIDC, the `SAGEMAKER_ROLE_ARN` secret, and optionally the
`SAGEMAKER_ALGORITHM_ARN` and `SAGEMAKER_BUCKET` repository variables.

## Release Process

The `SDK Cloud Tests` workflow, run by hand on `main`, is the only thing that
tags. It builds the wheel and runs the local tests, then runs the cloud tests and
each example notebook against the free tier, in parallel jobs that all use that
wheel. When all pass it tags `vX.Y.Z` and creates a draft release with the
tested wheel. The tag's commit adds the notebooks' recorded outputs to the tested
one. A maintainer then publishes the draft. Releases here are immutable, so a
published version never moves; until then, a rerun replaces the draft and its
tag.

If a notebook or creating the draft fails, use "Re-run failed jobs" on the run.
It reruns only the jobs that failed, with the wheel and the recordings the
others produced.

## License

MIT - see [LICENSE](LICENSE) for details.
