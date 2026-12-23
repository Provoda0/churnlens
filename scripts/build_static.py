"""Build the fully static ChurnLens demo for GitHub Pages.

The static bundle contains the dashboard, fonts and a JSON export of the trained
PyTorch MLP + preprocessing pipeline. Inference, Integrated Gradients, the
retention playbook and CSV validation all run in the visitor's browser, so the
public demo needs no server or cold starts.

Usage:
    python scripts/build_static.py
    python scripts/build_static.py --output site
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from churnlens.config import (  # noqa: E402
    CATEGORICAL_FEATURES,
    FEATURE_LABELS,
    RAW_TO_FEATURE,
    SAMPLE_BATCH_PATH,
    WEB_DIR,
)
from churnlens.inference import ChurnPredictor  # noqa: E402
from churnlens.preprocessing import ENGINEERED_NUMERIC_FEATURES  # noqa: E402

DEFAULT_OUTPUT = PROJECT_ROOT / "site"
REPO_URL = "https://github.com/Provoda0/churnlens"

STATIC_NOTE_HTML = (
    '\n    <div class="static-note" role="note">'
    "<strong>Live demo</strong> Model inference runs entirely in your browser — no server needed. "
    "The FastAPI backend and training code are in the GitHub repository."
    "</div>"
)

STATIC_NOTE_CSS = """

/* --------------------------------------------------------------------------
   Static (GitHub Pages) demo additions
   -------------------------------------------------------------------------- */

.static-note {
  padding: 9px 18px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.08);
  background: var(--forest);
  color: #cfdfd7;
  font-size: 11.5px;
  font-weight: 600;
  line-height: 1.5;
  text-align: center;
}

.static-note strong {
  margin-right: 8px;
  color: var(--lime);
  font-size: 9.5px;
  font-weight: 800;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  white-space: nowrap;
}

@media (max-width: 700px) {
  .static-note {
    padding: 8px 14px;
    font-size: 10.5px;
  }

  .static-note strong {
    display: block;
    margin: 0 0 1px;
  }
}
"""


def _flatten(tensor: Any) -> list[float]:
    return [float(value) for value in tensor.detach().cpu().reshape(-1).tolist()]


def build_model_bundle(predictor: ChurnPredictor) -> dict[str, Any]:
    """Export weights and preprocessing parameters needed by static-model.js."""

    state = predictor.model.state_dict()
    preprocessor = predictor.preprocessor
    columns = preprocessor.named_steps["columns"]
    numeric_pipeline = columns.named_transformers_["numeric"]
    scaler = numeric_pipeline.named_steps["scaler"]
    encoder = columns.named_transformers_["categorical"].named_steps["onehot"]

    categorical = []
    for raw_column, categories in zip(CATEGORICAL_FEATURES, encoder.categories_, strict=True):
        categorical.append(
            {
                "rawColumn": str(raw_column),
                "categories": [str(category) for category in categories],
            }
        )

    card = predictor.card
    return {
        "version": str(card["version"]),
        "architecture": {"input_dim": int(card["architecture"]["input_dim"])},
        "modelCard": card,
        "threshold": float(predictor.threshold),
        "riskTiers": predictor.risk_tiers,
        "featureLabels": FEATURE_LABELS,
        "featureOrder": list(FEATURE_LABELS.keys()),
        "topDriverOrder": list(RAW_TO_FEATURE.keys()),
        "groups": [
            {"name": name, "indices": [int(index) for index in indices]}
            for name, indices in predictor.groups.items()
        ],
        "referenceVector": [float(value) for value in predictor.reference_matrix[0]],
        "preprocessor": {
            "numericCount": len(ENGINEERED_NUMERIC_FEATURES),
            "centers": [float(value) for value in scaler.mean_],
            "scales": [float(value) for value in scaler.scale_],
            "categorical": categorical,
        },
        "weights": {
            "w1": _flatten(state["network.0.weight"]),
            "b1": _flatten(state["network.0.bias"]),
            "bn1Gamma": _flatten(state["network.1.weight"]),
            "bn1Beta": _flatten(state["network.1.bias"]),
            "bn1Mean": _flatten(state["network.1.running_mean"]),
            "bn1Var": _flatten(state["network.1.running_var"]),
            "w2": _flatten(state["network.4.weight"]),
            "b2": _flatten(state["network.4.bias"]),
            "bn2Gamma": _flatten(state["network.5.weight"]),
            "bn2Beta": _flatten(state["network.5.bias"]),
            "bn2Mean": _flatten(state["network.5.running_mean"]),
            "bn2Var": _flatten(state["network.5.running_var"]),
            "w3": _flatten(state["network.8.weight"]),
            "b3": _flatten(state["network.8.bias"]),
        },
    }


def build_static_index(source_html: str) -> str:
    html = source_html

    # GitHub Pages serves this project under /churnlens/, so every in-app link
    # must stay relative. API-only links point to documentation on GitHub.
    html = html.replace('href="/api/sample-batch"', 'href="assets/sample_batch.csv"')
    html = html.replace('href="/api/docs"', f'href="{REPO_URL}#api"')
    html = html.replace("API docs", "Docs &amp; API")
    html = html.replace("Explore the API", "API reference")
    html = html.replace("Interactive API docs", "API reference")

    old_scripts = (
        '<script>window.CHURNLENS_STATIC = false;</script>\n'
        '    <script src="app.js" defer></script>'
    )
    new_scripts = (
        "<script>window.CHURNLENS_STATIC = true;</script>\n"
        '    <script src="static-model.js" defer></script>\n'
        '    <script src="app.js" defer></script>'
    )
    if old_scripts not in html:
        raise RuntimeError("Could not find the script include block in web/index.html")
    html = html.replace(old_scripts, new_scripts, 1)

    if "</header>" not in html:
        raise RuntimeError("Could not find </header> in web/index.html")
    html = html.replace("</header>", "</header>" + STATIC_NOTE_HTML, 1)

    if 'href="/' in html:
        raise RuntimeError("Static index still contains an absolute root link")
    return html


def build_static_site(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    if output_dir in {PROJECT_ROOT, PROJECT_ROOT / "web", PROJECT_ROOT / "artifacts"}:
        raise RuntimeError(f"Refusing to overwrite protected directory: {output_dir}")
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    predictor = ChurnPredictor()
    bundle = build_model_bundle(predictor)

    # Assets: fonts, favicon and the exported model bundle.
    shutil.copytree(WEB_DIR / "assets", output_dir / "assets")
    (output_dir / "assets" / "model_bundle.json").write_text(
        json.dumps(bundle, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )
    shutil.copy2(SAMPLE_BATCH_PATH, output_dir / "assets" / "sample_batch.csv")

    # Frontend code.
    shutil.copy2(WEB_DIR / "static-model.js", output_dir / "static-model.js")
    shutil.copy2(WEB_DIR / "app.js", output_dir / "app.js")
    css = (WEB_DIR / "styles.css").read_text(encoding="utf-8")
    (output_dir / "styles.css").write_text(css + STATIC_NOTE_CSS, encoding="utf-8")
    (output_dir / "index.html").write_text(
        build_static_index((WEB_DIR / "index.html").read_text(encoding="utf-8")),
        encoding="utf-8",
    )
    (output_dir / ".nojekyll").write_text("", encoding="utf-8")

    files = sorted(path for path in output_dir.rglob("*") if path.is_file())
    total_bytes = sum(path.stat().st_size for path in files)
    return {
        "output": str(output_dir),
        "files": len(files),
        "bytes": total_bytes,
        "bundle_bytes": (output_dir / "assets" / "model_bundle.json").stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Directory for the static site")
    args = parser.parse_args()
    summary = build_static_site(args.output)
    print(f"Static site built: {summary['output']}")
    print(f"Files: {summary['files']} ({summary['bytes'] / 1024:.0f} KB total; model bundle {summary['bundle_bytes'] / 1024:.0f} KB)")
    print("Serve locally with: python -m http.server 8081 --directory site")


if __name__ == "__main__":
    main()
