# Fraud Detection API

A scikit-learn logistic regression pipeline served through FastAPI. Submit 30 transaction features to receive an estimated fraud probability, a threshold-based classification, and the threshold used.

This portfolio project demonstrates startup model loading, input validation, probability checks, automated tests, Docker packaging, and CI. It is not a validated financial decision system.

## Features

- Loads `artifacts/fraud_pipeline.joblib` at application startup and reuses it for inference.
- Accepts `Time`, `V1` through `V28`, and `Amount`.
- Rejects missing or additional fields, non-finite inputs, and negative amounts.
- Checks that predicted probabilities are finite and between 0 and 1.
- Classifies transactions using `FRAUD_THRESHOLD` (default `0.5`).
- Exposes process/model health and interactive FastAPI documentation.

## Architecture

Routes pass validated features to the prediction service, which creates a pandas DataFrame in the expected feature order and calls the loaded model.

| Component | Location | Responsibility |
| --- | --- | --- |
| Application | `app/main.py` | Startup, model state, and health endpoint |
| HTTP boundary | `app/api/` | Request/response schemas and prediction route |
| Prediction | `app/services/prediction_service.py` | Inference, probability validation, and classification |
| Model loading | `app/ml/model_loader.py` | Load the serialized pipeline |
| Configuration | `app/core/config.py` | Read the decision threshold |
| Model artifact | `artifacts/fraud_pipeline.joblib` | Serialized scikit-learn pipeline |
| Quality | `tests/`, `.github/workflows/tests.yml` | Automated checks and CI |

Python 3.13 · FastAPI · Pydantic · scikit-learn · pandas · Joblib · uv · pytest · Docker · GitHub Actions

## Model evaluation and evidence

The recovered `fraud_detection_model.ipynb` records an offline evaluation on a source dataset of 284,807 transactions, including 492 fraud cases. These results came from its first fit:

| Metric | Historical random test result |
| --- | --- |
| ROC-AUC | 0.972 |
| Average precision | 0.719 |
| Fraud precision | 6.10% |
| Fraud recall | 91.84% |
| Fraud F1 | 0.114 |
| Confusion counts | TN 55,478 · FP 1,386 · FN 8 · TP 90 |

The historical split used `train_test_split(test_size=0.2, random_state=42, stratify=y)`. The notebook fitted median imputation, standard scaling, and class-weighted logistic regression together on the 227,845 training rows and scored the 56,962-row test partition with `pipeline.predict()` at the default operating point. It also plotted the precision–recall curve and computed average precision and ROC-AUC from the test scores. The random train and test partitions span nearly the full time window, and 293 exact full-feature groups cross that boundary. See notebook cells 12–24, counted from the first cell.

The notebook then split that training set again with the same seed and stratification. It refitted on 182,276 rows (315 frauds) and swept thresholds from `0.1` to `0.9` on 45,569 validation rows (79 frauds). At `0.5`, validation precision was `0.060` and recall was `0.886`. The notebook records no threshold selection rule or test evaluation of the refit before export. The shipped artifact's fitted preprocessing statistics match the smaller training subset within floating-point tolerance. The historical test scores belong to the first fit, while the API uses the exported refit and a separately configured threshold that defaults to `0.5`. See notebook cells 25–28.

### Reproduce a chronological dataset split

Place the recovered `creditcard.csv` at `data/raw/creditcard.csv`. The preparation script checks its SHA-256 (`76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`) before parsing. It then checks the 31 expected columns, 284,807 rows, finite numeric values, binary labels, and exact class counts (284,315 legitimate and 492 fraud).

From the repository root, run the following to reproduce the approved 60/20/20 benchmark. Both percentages are explicit inputs and the test partition receives the remainder.

```sh
uv sync --locked
uv run --locked python -m scripts.prepare_dataset --train-percent 60 --validation-percent 20 --output data/splits
```

The script sorts by `Time` and preserves CSV order among equal timestamps. It calculates each cut by rounding the cumulative target row count down. If a cut lands inside a tied timestamp, the whole timestamp goes into the earlier partition. The workflow requires both classes in every partition and verifies that each source row appears exactly once.

The output directory contains `train.csv`, `validation.csv`, and `test.csv` with zero-based source row IDs, excluding the CSV header. Use these IDs as positional indices into the original CSV. `manifest.json` records the input checksum, boundary timestamps, sorted row ranges, row and class counts, duplicate checks, tool versions, and membership file checksums. To verify a rerun, use a new output directory under `data/` and compare the membership checksums and split metadata. Git and Docker ignore `data/`.

| Partition | Inclusive `Time` range | Rows | Fraud |
| --- | ---: | ---: | ---: |
| Train | 0–120396 | 170,888 | 360 |
| Validation | 120397–145247 | 56,957 | 57 |
| Test | 145248–172792 | 56,962 | 75 |

The time-ordered split keeps later rows out of training and preserves each partition's observed prevalence. With 57 validation positives and 75 test positives, one additional missed fraud changes recall by about 1.75 and 1.33 percentage points, respectively. An 80/10/10 chronological split left 22 test positives. The two-day window limits what either split can establish about future performance.

#### Duplicate review

All 1,224 cross-partition groups of matching `V1`–`V28` and `Amount` agree on `Class=0`. The 3,967 matching rows have the following distribution. Each group is counted only in its exact partition combination.

| Partitions represented | Groups | Train rows | Validation rows | Test rows |
| --- | ---: | ---: | ---: | ---: |
| Train and validation | 157 | 177 | 214 | 0 |
| Train and test | 195 | 290 | 0 | 253 |
| Validation and test | 755 | 0 | 1,052 | 1,074 |
| All three | 117 | 165 | 347 | 395 |
| Total | 1,224 | 632 | 1,613 | 1,722 |

Across partitions, each match requires excluding `Time`. Within the matching groups, one pair also shares `Time` within a single partition. Across the whole dataset there are 773 repeated full-feature groups covering 1,854 rows, all confined to single partitions. The CSV has no transaction or cardholder identifier to establish whether equal features describe the same event or account. It also lacks the raw inputs needed to verify the fit scope of the published PCA features.

#### Recommended evaluation protocol

1. Freeze the 60/20/20 membership and retain all rows for the primary benchmark. Keep chronology and timestamp groups intact.
2. In Phase 2, fit preprocessing and the model from scratch on the training partition only, with `Class` excluded from the inputs. Use validation alone to choose the threshold under a decision rule agreed in advance. Freeze the fitted pipeline and threshold before scoring test.
3. Evaluate once on the full test partition. Report a predeclared sensitivity result on test rows whose `V1`–`V28` and `Amount` combination was absent from train and validation, using the same model and threshold. This subset has 55,240 rows and all 75 test frauds. Publish both results with their support, and keep the sensitivity result out of model and threshold selection.

The chronological test partition is held out from the new benchmark's fitting and selection. It shares 45,686 rows, including 63 frauds, with the notebook's first training partition. It therefore provides an internal benchmark on the recovered dataset. An independent evaluation would require a new dataset or later observation window.

### Reproduce the offline logistic regression benchmark

After preparing `data/splits` above, run the following from the repository root. Use a fresh output directory under `data/` for each run. `--split` also accepts an existing Phase 1 directory with the approved membership files.

```sh
uv run --locked python -m scripts.train_evaluate --split data/splits --output data/benchmark
```

The workflow verifies the raw CSV and all three approved membership hashes, then fits median imputation, standard scaling, and class-weighted logistic regression with `lbfgs`, seed 42, and one numerical thread using train only. The artifacts in `data/benchmark` belong to this offline experiment. The API continues to load `artifacts/fraud_pipeline.joblib` and uses its separate threshold configuration.

The threshold selection scans distinct validation scores in descending order. A row alerts when its score is greater than or equal to the cutoff, so equal scores always alert together. It permits at most `floor(validation rows / 100)` alerts, an illustrative capacity of 1%. It selects the feasible cutoff with the most true positives (equivalently the highest recall), then the fewest alerts. The cutoff is the highest candidate score for that alert set. If no feasible cutoff detects a fraud, the policy selects zero alerts and records a `null` threshold. The 1% limit applies to validation. The observed test alert rate can differ.

The workflow saves `benchmark_pipeline.joblib` and `threshold_selection.json` before scoring test. It computes one test score vector and reuses it for the default cutoff, the selected cutoff, and the unseen-feature sensitivity subset. `evaluation.json` contains metrics and confusion counts. `evaluation.md` summarizes the results. `precision_recall.csv` contains the exact test and sensitivity curve coordinates, with a blank threshold at the terminal point. The prevalence baseline assigns every transaction the training fraud prevalence as its score. The manifest records the Git revision, code and lockfile hashes, software versions, model settings, dataset and membership hashes, and output hashes. Compare the model, selection, evaluation and curve hashes to verify repeatability in the same environment. Across numerical libraries or platforms, compare scores and metrics within a stated tolerance and verify whether any decisions differ.

The [approved reference metadata](docs/phase2-reference.json) records the dataset, split, cutoff, and output hashes from the independently verified run. The evaluation Markdown hash is expected to change with disclosure text. The run manifest also changes when the Git revision or source hashes change. Git line-ending conversion can change the preparation script hash in the Phase 1 manifest while leaving the three membership file hashes identical.

## Local setup

Requirements: Python 3.13, uv, and Git.

```sh
git clone https://github.com/FawazDev-cmd/Fraud-Detection-API.git
cd Fraud-Detection-API
uv sync --locked
uv run uvicorn app.main:app --reload --no-access-log
```

Open [interactive API documentation](http://127.0.0.1:8000/docs).

Optionally create a local `.env` file:

```dotenv
FRAUD_THRESHOLD=0.5
```

Set a finite value from 0 through 1, inclusive. The application reads and validates it at startup. The cutoff controls classification without retraining the model.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Model readiness (`200` ready, `503` unready) |
| POST | `/predict` | Fraud probability and classification |
| GET | `/docs` | Interactive Swagger documentation |
| GET | `/openapi.json` | OpenAPI schema |

```sh
curl http://127.0.0.1:8000/health
```

Submit a complete synthetic example using Python's standard library:

```python
import json
from urllib.request import Request, urlopen

transaction = {"Time": 0, **{f"V{i}": 0 for i in range(1, 29)}, "Amount": 0}
request = Request(
    "http://127.0.0.1:8000/predict",
    data=json.dumps(transaction).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urlopen(request, timeout=10) as response:
    print(json.load(response))
```

The all-zero transaction demonstrates the contract, not realistic fraud evidence. Clients must supply the expected transformed `V1`–`V28` features; arbitrary raw transaction fields are not interchangeable with this schema.

| Response field | Meaning |
| --- | --- |
| `fraud_probability` | Estimated probability between 0 and 1 |
| `is_fraud` | Whether the estimate meets or exceeds the threshold |
| `threshold` | Configured decision threshold |

Use `Content-Type: application/json` or an `application/*+json` media type. Parameters such as `charset=utf-8` are supported. Numeric strings and booleans still follow the existing numeric coercion rules.

| HTTP status | Error code | Meaning |
| --- | --- | --- |
| `400` | `invalid_json` | Malformed JSON syntax or invalid JSON encoding |
| `415` | `unsupported_media_type` | A nonempty body has an unsupported or missing media type |
| `422` | `invalid_transaction` | Missing body, invalid feature values, or nonfinite numbers including `1e309` |
| `422` | `numeric_overflow` | Finite inputs overflow the fitted model's scaling step |
| `500` | `internal_error` | Unexpected inference or application failure |
| `503` | `model_unavailable` | Prediction requested while the model is unready |

Prediction errors contain an `error` object with a stable `code`, a safe `message`, and `request_id`. Schema errors can also include `fields`, a list of safe locations such as `[["body", "V1"]]`. The response omits submitted values and internal diagnostic details. `/health` retains its existing readiness body.

The application generates a fresh `X-Request-ID` for each response it handles, regardless of any client-supplied identifier. Use that ID to match an error response to the JSON request log. Request logs carry the HTTP method, route template, status, latency, and a bounded error category. The `route` field may be `null` when a route template is unavailable, including for built-in routes such as `/docs`. Startup and shutdown emit separate JSON events. Application logs omit query strings, transaction bodies, scores, credentials, and raw exception messages. The documented Uvicorn command and container disable default access logs so query strings stay out of those logs as well.

## Tests and CI

```sh
uv run python -m pytest -v
```

Pytest discovers tests only under `tests/` by default, even when `data/` contains a nested checkout. Tests cover health, schemas, input validation, prediction behaviour, invalid model probabilities, and model-loading failures. GitHub Actions runs the suite on pushes and pull requests targeting `main`. These API tests do not establish model quality or real-world fraud prevention.

The locked test environment currently reports a Starlette TestClient deprecation warning when it falls back to `httpx`. The offline training tests also report SciPy's `Unknown solver options: iprint` warning because the pinned scikit-learn L-BFGS implementation passes that option. The warnings remain visible, and the dependency lockfile is unchanged.

## Docker

```sh
docker build -t fraud-detection-api .
docker run --rm -p 8000:8000 -e FRAUD_THRESHOLD=0.5 fraud-detection-api
```

The image packages the API and model. At startup the loader checks the model bytes against the approved SHA-256 digest in `app/ml/model_loader.py` before deserializing the verified bytes. A missing artifact or digest mismatch prevents startup. Load serialized artifacts only from trusted sources.

## Deployment

The project was previously deployed on Render. The address in earlier documentation was misspelled, and a working hosted endpoint has not been confirmed. Use the local walkthrough until the deployment URL and current availability are verified. A free hosted instance may have a slower first response after inactivity.

## Limitations and next work

- Measure latency and failure behaviour under a stated workload.
- Evaluate calibration and distribution shift before considering real-world use.

## License

No license file is specified. Choose licensing explicitly before reuse or distribution.
