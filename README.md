# ChurnLens

**Transparent customer-churn scoring with PyTorch, Integrated Gradients and FastAPI.**

ChurnLens turns a customer profile into four useful things: a churn probability, a risk tier, the
factors that moved the score, and a short retention playbook. It ships with a responsive dashboard, a
documented REST API, batch CSV scoring, a reproducible training pipeline and a 56-test suite.

**Live demo:** https://provoda0.github.io/churnlens/ — runs entirely in your browser on GitHub Pages;
no server, installation or cold start is required.  
**Source:** https://github.com/Provoda0/churnlens

![Python](https://img.shields.io/badge/Python-3.12-0d2a21)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-d4533b)
![FastAPI](https://img.shields.io/badge/FastAPI-0.168-0f5d47)
![License](https://img.shields.io/badge/License-MIT-687a71)

![ChurnLens dashboard](docs/screenshots/dashboard.png)

## Why this project

Most churn demos stop at a probability. ChurnLens shows the full path from raw behavioural data to a
decision a retention team could actually discuss:

- **A real model, evaluated honestly.** A PyTorch MLP (51 → 128 → 64 → 1, 15,361 parameters) reaches
  **0.852 ROC-AUC** and **0.660 PR-AUC** on a held-out test set of 1,057 customers. A logistic baseline
  with identical features scores 0.853 ROC-AUC; that parity is reported in the UI and model card rather
  than hidden.
- **Explanations that respect feature dependencies.** Integrated Gradients are computed in the
  transformed feature space from a stable reference profile, then grouped into 20 business-readable
  drivers. They are not one-at-a-time counterfactuals that break engineered ratios.
- **From score to next step.** Top risk drivers map to a transparent rule-based playbook: term-plan
  incentives, proactive fiber service reviews, autopay switches, support bundles and more.
- **A complete serving stack, twice.** FastAPI, Pydantic validation, single and batch endpoints and CSV
  export power the server build. The public GitHub Pages demo exports the exact same weights and
  preprocessing into a small browser runtime (`web/static-model.js`) that reproduces predictions,
  Integrated Gradients, the playbook and CSV validation client-side — so the demo is free, instant and
  always online without a backend.
- **Responsible defaults.** Gender and senior-citizen status are excluded from the predictor set.
  Limitations, baseline results and attribution caveats are documented in the
  [model card](docs/MODEL_CARD.md).

## The app

| Live scorer | Batch scoring |
| --- | --- |
| ![Live scorer](docs/screenshots/scorer.png) | ![Batch scoring](docs/screenshots/batch.png) |

| Model card section | Mobile layout |
| --- | --- |
| ![Model card](docs/screenshots/model-card.png) | ![Mobile](docs/screenshots/mobile.png) |

## At a glance

| Held-out metric (test, 1,057 customers) | ChurnLens MLP | Logistic baseline |
| --- | ---: | ---: |
| ROC-AUC | 0.852 | 0.853 |
| PR-AUC | 0.660 | 0.665 |
| Accuracy | 78.8% | 74.6% |
| Precision | 58.5% | 51.2% |
| Recall | 68.9% | 81.8% |
| F1 | 0.633 | 0.630 |

- **Data:** [IBM Telco Customer Churn](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv),
  7,043 customers, 26.5% churn, 17 behavioural/service/billing features after excluding the customer ID,
  gender and senior-citizen status.
- **Split:** stratified 70 / 15 / 15 (4,929 train · 1,057 validation · 1,057 test), seed 42.
- **Training:** AdamW, BCE-with-logits, batch 64, early stopping on validation ROC-AUC (best epoch 4 of
  29 run), classification threshold 0.41 tuned for validation F1.
- **Risk tiers:** Low < 35% · Watch 35–60% · High ≥ 60% (descriptive bands, separate from the 0.41 flag threshold).
- **Artifacts:** `artifacts/churn_mlp.pt`, `artifacts/preprocessor.joblib`, `artifacts/model_card.json`.

## Architecture

**Server mode** (reference implementation, used locally and in Docker):

```text
Browser (vanilla JS dashboard, no build step)
   │  JSON /api/predict · multipart /api/predict/batch
   ▼
FastAPI + Pydantic (churnlens/api.py)
   │
   ▼
ChurnPredictor (churnlens/inference.py)
   ├── Shared preprocessor (joblib)
   │     ChurnFeatureEngineer → impute + scale + one-hot → 51 features
   ├── PyTorch MLP (51 → 128 → 64 → 1) → churn probability + risk tier
   ├── Integrated Gradients (64 steps from reference profile) → 20 grouped drivers
   └── Retention playbook rules → up to three next steps
```

**Static demo mode** (live on GitHub Pages, no backend):

```text
scripts/build_static.py
   ├── reads artifacts/churn_mlp.pt + preprocessor.joblib + model_card.json
   └── writes site/assets/model_bundle.json (weights, scaler stats, one-hot categories)
                 │
                 ▼
Browser: web/static-model.js
   ├── preprocessing + MLP forward pass + batch CSV validation
   ├── Integrated Gradients implemented by hand in JS (matches the API to 4 decimals)
   └── app.js switches to the browser runtime when window.CHURNLENS_STATIC === true
```

The browser runtime was parity-checked against the FastAPI service on 125 profiles (predictions,
tiers, summaries, drivers and actions identical) and on the 12-row sample batch (responses identical).

**Repository layout**

```text
churnlens/
├── churnlens/                 # Python package
│   ├── api.py                 # FastAPI app, routes and static serving
│   ├── config.py              # Paths, columns, reference profile, risk tiers
│   ├── features.py            # API ⇄ dataset translation, batch CSV validation
│   ├── inference.py           # Loading, prediction, Integrated Gradients, batch scoring
│   ├── model.py               # ChurnMLP architecture
│   ├── preprocessing.py       # Domain feature engineering transformer
│   ├── recommendations.py     # Rule-based retention playbook
│   ├── schemas.py             # Pydantic request/response models
│   └── training.py            # Reproducible training, evaluation, export
├── web/                       # Dashboard: HTML, CSS, vanilla JS, self-hosted fonts
│   └── static-model.js        # Browser-only inference runtime for GitHub Pages
├── artifacts/                 # Exported model, preprocessor, model card JSON
├── data/
│   ├── raw/Telco-Customer-Churn.csv
│   └── sample_batch.csv       # 12-row batch demo covering all three tiers
├── scripts/
│   ├── train.py               # Training CLI
│   ├── build_static.py        # Exports the static GitHub Pages bundle
│   └── deploy_pages.py        # Builds site/ and force-pushes it to gh-pages
├── tests/                     # 56 pytest tests
├── docs/MODEL_CARD.md         # Detailed model card
├── Dockerfile · render.yaml
├── requirements.txt · requirements-dev.txt · pytest.ini
└── README.md · LICENSE
```

## Quickstart

Requires **Python 3.12** (tested with 3.12.10).

```bash
git clone https://github.com/Provoda0/churnlens.git
cd churnlens

python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate

# CPU-only PyTorch keeps the install small
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

uvicorn churnlens.api:app --reload
```

Open **http://127.0.0.1:8000** for the dashboard and **http://127.0.0.1:8000/api/docs** for the
interactive OpenAPI documentation. Exported artifacts are committed, so training is not required to run
the app.

### Retrain from scratch

```bash
python scripts/train.py
```

This reads `data/raw/Telco-Customer-Churn.csv`, retrains the MLP and baseline with seed 42, recomputes
permutation importance and rewrites all artifacts. It takes roughly 10 seconds on CPU.

### Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The suite covers feature translation, batch CSV validation, API contracts, model invariants, risk-tier
boundaries, baseline/metadata consistency, determinism, explanation completeness, a batch-vs-single
parity check and the exported GitHub Pages bundle (weights, rewrites and static build).

### Docker

```bash
docker build -t churnlens .
docker run --rm -p 8000:8000 churnlens
```

The image installs CPU-only PyTorch, runs as a non-root user and includes a `/api/health` health check.

### Build the static browser demo

```bash
python scripts/build_static.py
python -m http.server 8081 --directory site
```

`scripts/build_static.py` exports the trained weights, scaler statistics and one-hot categories into
`site/assets/model_bundle.json`, copies the dashboard and writes a static `index.html` that loads
`web/static-model.js`. Open `http://127.0.0.1:8081` to use the same app without a backend. This is the
exact build deployed to GitHub Pages.

## API

Base URL: `http://127.0.0.1:8000`. Interactive docs: `/api/docs`.

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness and whether model artifacts are loaded |
| `GET` | `/api/model-info` | Full model card JSON: metrics, baseline, importance, reference profile |
| `POST` | `/api/predict` | Score one customer and return drivers + actions |
| `POST` | `/api/predict/batch` | Score a CSV (max 500 rows, 1 MB) and return per-row results + summary |
| `GET` | `/api/sample-batch` | Download the 12-row example CSV |

### Single prediction

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "partner": false,
    "dependents": false,
    "tenure": 2,
    "phone_service": true,
    "multiple_lines": false,
    "internet_service": "Fiber optic",
    "online_security": false,
    "online_backup": false,
    "device_protection": false,
    "tech_support": false,
    "streaming_tv": true,
    "streaming_movies": true,
    "contract": "Month-to-month",
    "paperless_billing": true,
    "payment_method": "Electronic check",
    "monthly_charges": 94.85,
    "total_charges": 188.5
  }'
```

Abridged response:

```json
{
  "probability": 0.824,
  "percent": 82.4,
  "risk_tier": "high",
  "risk_label": "High risk",
  "threshold": 0.41,
  "predicted_churn": true,
  "summary": "High churn risk: 82% probability. The largest risk drivers are Internet service and Contract.",
  "drivers": [
    {"feature": "internet_service", "label": "Internet service", "value": "Fiber optic", "impact_pp": 18.1, "direction": "increases"},
    {"feature": "contract", "label": "Contract", "value": "Month-to-month", "impact_pp": 17.2, "direction": "increases"},
    {"feature": "tenure", "label": "Tenure", "value": "2 months", "impact_pp": 16.0, "direction": "increases"}
  ],
  "actions": [
    {"title": "Run a proactive service review", "based_on": "internet_service"},
    {"title": "Offer a term-plan incentive", "based_on": "contract"},
    {"title": "Strengthen early onboarding", "based_on": "tenure"}
  ],
  "model_version": "1.0.0"
}
```

`drivers` in the real response contains all 20 groups, sorted by absolute impact. `impact_pp` is the
percentage-point contribution relative to the reference profile; positive values push risk up, negative
values pull it down. `gender` and `SeniorCitizen` are rejected as unknown fields.

### Batch CSV

```bash
curl -X POST http://127.0.0.1:8000/api/predict/batch \
  -F "file=@data/sample_batch.csv"
```

Expected columns (order does not matter, extra columns are ignored):

```text
partner, dependents, tenure, phone_service, multiple_lines, internet_service,
online_security, online_backup, device_protection, tech_support, streaming_tv,
streaming_movies, contract, paperless_billing, payment_method, monthly_charges, total_charges
```

Accepted categorical values:

- `internet_service`: `DSL`, `Fiber optic`, `No`
- `contract`: `Month-to-month`, `One year`, `Two year`
- `payment_method`: `Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)`
- Booleans: `true/false`, `yes/no`, `1/0` (case-insensitive)

The response contains a summary (total, counts per tier, average probability, high-risk share) and one
row per customer with churn risk, tier and top positive driver. Invalid rows return HTTP 422 with the CSV
row number and a short explanation (up to eight errors per upload).

## How the model works

1. **Clean and split.** `TotalCharges` is parsed numerically; 11 blank values (all tenure = 0 customers)
   become 0. Stratified 70 / 15 / 15 split with seed 42.
2. **Engineer features.** The pipeline adds billing-history signals (`avg_paid_per_month`,
   `current_vs_avg_monthly`), contract/internet/payment flags, a new-customer flag and add-on counts. All
   transformations live in `ChurnFeatureEngineer`, which is fitted inside the exported pipeline so
   training and serving cannot drift apart.
3. **Scale and encode.** Median imputation + standard scaling for 12 numeric inputs; most-frequent
   imputation + one-hot encoding for 14 categorical inputs → 51 dense inputs.
4. **Train.** `ChurnMLP` uses two hidden layers (128, 64) with BatchNorm, ReLU and dropout (0.25, 0.20).
   AdamW optimises BCE-with-logits; the best validation ROC-AUC checkpoint is restored (epoch 4).
5. **Tune and test.** The flag threshold is selected on validation F1 (0.41). The test split is scored
   once for the MLP, at 0.50 for reference, and for a regularized logistic baseline.
6. **Explain.** For each prediction, Integrated Gradients interpolate 64 steps from the transformed
   reference profile (6.7% churn probability) to the customer's transformed features. Attributions are
   summed back into 20 groups and reported in percentage points.

Detailed methodology, metrics, confusion matrices and limitations: **[docs/MODEL_CARD.md](docs/MODEL_CARD.md)**.

## Design decisions worth discussing

- **Why an MLP if logistic regression matches it?** This is a portfolio project centred on PyTorch and
  gradient-based explanations. The baseline is kept visible to show honest evaluation rather than
  selecting a more complex model for its own sake. In a real tabular system, a tree ensemble or the
  logistic model would be a strong default; the serving and explanation layer would carry over.
- **Why Integrated Gradients instead of occlusion or SHAP?** Occlusion on raw columns creates impossible
  customers (e.g. tenure = 24 with total charges = $188) and produces misleading attributions for the
  engineered ratios. Integrated Gradients are fast, deterministic, need no background dataset at request
  time, satisfy completeness, and are implemented directly in PyTorch.
- **Why a rule-based playbook?** A second learned model would add opacity and unsupported claims. The
  rules are inspectable, map cleanly to driver outputs, and are easy to replace with a causal uplift
  model later.
- **Why no build step for the frontend?** The dashboard is HTML, CSS and vanilla JavaScript with
  self-hosted fonts. It keeps the repository easy to review, starts instantly, and keeps the focus on
  the ML and API layers. The same files power both the FastAPI app and the serverless GitHub Pages
  demo; only the model runtime switches from HTTP calls to `static-model.js`.
- **Why exclude demographics?** Gender and senior-citizen status are sensitive attributes and are not
  needed for a service/billing risk demo. This does not prove fairness; proxy effects still need
  measurement.
- **Why commit artifacts?** The app runs without a training step, and anyone can retrain from the raw CSV
  with `python scripts/train.py` to reproduce the checked-in artifacts.

## Deployment notes

- **GitHub Pages (live now):** https://provoda0.github.io/churnlens/ is built from the `gh-pages` branch.
  It is a static bundle: all scoring, explanations, playbook rules and batch CSV validation run in the
  visitor's browser using the exported model, so it stays online even when no server is running.
  Rebuild and redeploy with:

  ```bash
  python scripts/build_static.py
  python scripts/deploy_pages.py   # builds site/ and force-pushes it to the gh-pages branch
  ```
- **Render:** `render.yaml` is a ready Blueprint for a Docker web service with `/api/health` checks.
  Create a new Blueprint from the repository in Render and it will build the image and expose the app.
- **Any Docker host:** build the image and set `PORT` if the platform requires a specific port.
- **AWS reference path:** push the same image to ECR, run it on App Runner or ECS Fargate behind an
  Application Load Balancer, wire `/api/health` to the target-group health check, ship logs to
  CloudWatch and store versioned artifacts in S3. Add GitHub Actions OIDC deployment and CloudWatch
  alarms before production use.
- **Runtime environment variables:** `PORT` (default 8000), `CHURNLENS_ARTIFACTS_DIR` (default
  `./artifacts`).

The README screenshots come from the running dashboard; the live GitHub Pages build adds a thin "Live
demo" note under the header explaining that inference happens in the browser.

## Limitations

ChurnLens is decision support for a portfolio demo, not a production retention system. The IBM dataset
is public and older, the split is random rather than temporal, probabilities are not post-hoc calibrated,
the risk tiers are product heuristics, and explanations are associational rather than causal. See the
model card for a fuller discussion.

## License

Code is released under the [MIT License](LICENSE). The IBM Telco Customer Churn sample is distributed
for public learning and benchmarking; check IBM's sample terms before commercial reuse.
