"""Tests for the browser-only static bundle used by GitHub Pages."""

from __future__ import annotations

import json

import pytest

from churnlens.config import WEB_DIR
from churnlens.inference import ChurnPredictor
from scripts.build_static import build_model_bundle, build_static_index, build_static_site


@pytest.fixture(scope="module")
def predictor() -> ChurnPredictor:
    return ChurnPredictor()


def test_model_bundle_contains_weights_and_preprocessing(predictor: ChurnPredictor) -> None:
    bundle = build_model_bundle(predictor)
    weights = bundle["weights"]
    assert bundle["architecture"]["input_dim"] == 51
    assert len(bundle["referenceVector"]) == 51
    assert len(weights["w1"]) == 128 * 51
    assert len(weights["b1"]) == 128
    assert len(weights["w2"]) == 64 * 128
    assert len(weights["b2"]) == 64
    assert len(weights["w3"]) == 64
    assert len(weights["b3"]) == 1
    assert len(weights["bn1Mean"]) == 128 and len(weights["bn2Var"]) == 64
    assert bundle["preprocessor"]["numericCount"] == 12
    assert len(bundle["preprocessor"]["categorical"]) == 14
    assert sum(len(item["categories"]) for item in bundle["preprocessor"]["categorical"]) == 39
    assert len(bundle["groups"]) == 20
    assert sum(len(group["indices"]) for group in bundle["groups"]) == 51
    assert bundle["threshold"] == predictor.threshold
    assert bundle["modelCard"] == predictor.card
    json.dumps(bundle)  # must be JSON serialisable


def test_static_index_rewrites_paths_and_enables_browser_runtime() -> None:
    source = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    html = build_static_index(source)
    assert "window.CHURNLENS_STATIC = true;" in html
    assert "window.CHURNLENS_STATIC = false" not in html
    assert '<script src="static-model.js" defer></script>' in html
    assert html.index("static-model.js") < html.index("app.js")
    assert 'href="assets/sample_batch.csv"' in html
    assert 'href="https://github.com/Provoda0/churnlens#api"' in html
    assert 'class="static-note"' in html
    assert 'href="/' not in html
    assert "src=\"/" not in html


def test_build_static_site_writes_a_complete_bundle(tmp_path) -> None:
    output = tmp_path / "site"
    summary = build_static_site(output)

    expected_files = [
        "index.html",
        "styles.css",
        "app.js",
        "static-model.js",
        ".nojekyll",
        "assets/model_bundle.json",
        "assets/sample_batch.csv",
        "assets/favicon.svg",
        "assets/fonts/manrope.woff2",
        "assets/fonts/fraunces.woff2",
        "assets/fonts/fraunces-italic.woff2",
    ]
    for relative in expected_files:
        assert (output / relative).is_file(), relative

    bundle = json.loads((output / "assets" / "model_bundle.json").read_text(encoding="utf-8"))
    assert bundle["modelCard"]["metrics"]["mlp"]["roc_auc"] == pytest.approx(0.8522)
    assert bundle["riskTiers"]["high"]["max"] == 1.0

    css = (output / "styles.css").read_text(encoding="utf-8")
    assert '.static-note {' in css
    assert 'url("assets/fonts/manrope.woff2")' in css
    assert summary["files"] == len(expected_files)
    assert summary["bytes"] > 0


def test_static_build_refuses_to_overwrite_project_directories() -> None:
    from scripts.build_static import PROJECT_ROOT

    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        build_static_site(PROJECT_ROOT)
    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        build_static_site(WEB_DIR)


def test_static_build_reports_missing_script_anchor() -> None:
    with pytest.raises(RuntimeError, match="script include block"):
        build_static_index("<html><body>no scripts here</body></html>")
