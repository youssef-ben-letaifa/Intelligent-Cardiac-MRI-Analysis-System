"""Smoke test for the CardioQuant Streamlit local review interface."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.create_synthetic_example import main as create_synthetic_main


def test_streamlit_app_runs_without_exception() -> None:
    streamlit = pytest.importorskip("streamlit")
    _ = streamlit
    from streamlit.testing.v1 import AppTest

    bundle_pt = Path("artifacts/pretrained/ventricular_short_axis_3label/models/model.pt")
    if not bundle_pt.is_file():
        pytest.skip("Pretrained MONAI bundle not downloaded locally.")

    create_synthetic_main()
    app_path = Path(__file__).resolve().parents[1] / "cardioquant" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    assert not at.exception

    # Click the primary run button and verify metrics render cleanly
    at.button[0].click().run()
    assert not at.exception
    assert len(at.metric) == 4
