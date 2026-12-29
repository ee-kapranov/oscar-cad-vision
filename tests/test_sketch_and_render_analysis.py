"""Synthetic ground-truth tests for uncalibrated sketch and model render analysis."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from mcp.types import CallToolResult

from oscar_vision.schemas import (
    AnalyzeModelRendersInput,
    AnalyzeModelRendersOutput,
    AnalyzeSketchImageInput,
    AnalyzeSketchImageOutput,
)
from oscar_vision.server import analyze_model_renders, analyze_sketch_image


def test_analyze_sketch_image_extracts_topology_and_crops(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("OSCAR_CACHE_DIR", str(tmp_path / "cache"))
    img = np.full((600, 800, 3), 255, dtype=np.uint8)
    # Outer rectangle
    cv2.rectangle(img, (150, 120), (650, 480), (20, 20, 20), 4)
    # Two symmetric holes inside
    cv2.circle(img, (260, 300), 32, (20, 20, 20), 4)
    cv2.circle(img, (540, 300), 32, (20, 20, 20), 4)
    # Dimension annotations outside/along edges
    cv2.putText(img, "120 mm", (340, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 2)
    cv2.putText(img, "D12", (230, 365), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (10, 10, 10), 2)

    sketch_path = tmp_path / "user_sketch.png"
    assert cv2.imwrite(str(sketch_path), img)

    res = analyze_sketch_image(
        AnalyzeSketchImageInput(
            image_path=str(sketch_path),
            kind="sketch",
            include_crops=False,
        )
    )
    assert isinstance(res, AnalyzeSketchImageOutput)
    assert res.width_px == 800
    assert res.height_px == 600
    assert res.outline_bbox_norm is not None
    assert len(res.holes) >= 2
    assert len(res.dimension_crops) >= 1
    assert res.crops_included is False
    for crop in res.dimension_crops:
        assert Path(crop.crop_path).is_file()

    # Re-run by asset_id with include_crops=True to verify compact Image payload
    res_with_crops = analyze_sketch_image(
        AnalyzeSketchImageInput(
            session_id=res.session_id,
            asset_id=res.source_asset_id,
            kind="sketch",
            include_crops=True,
        )
    )
    assert isinstance(res_with_crops, CallToolResult)
    assert any(item.type == "image" for item in res_with_crops.content)


def test_analyze_model_renders_detects_blank_and_diffs(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("OSCAR_CACHE_DIR", str(tmp_path / "cache"))
    blank = np.full((300, 400, 3), 240, dtype=np.uint8)
    before = np.full((300, 400, 3), 240, dtype=np.uint8)
    cv2.rectangle(before, (80, 60), (320, 240), (60, 60, 60), -1)
    after = before.copy()
    cv2.circle(after, (200, 150), 28, (240, 240, 240), -1)

    blank_p = tmp_path / "blank.png"
    before_p = tmp_path / "before.png"
    after_p = tmp_path / "after.png"
    assert cv2.imwrite(str(blank_p), blank)
    assert cv2.imwrite(str(before_p), before)
    assert cv2.imwrite(str(after_p), after)

    blank_res = analyze_model_renders(
        AnalyzeModelRendersInput(render_paths=[str(blank_p)])
    )
    assert isinstance(blank_res, AnalyzeModelRendersOutput)
    assert blank_res.any_blank is True
    assert blank_res.renders[0].is_blank is True

    diff_res = analyze_model_renders(
        AnalyzeModelRendersInput(
            render_paths=[str(after_p)],
            baseline_paths=[str(before_p)],
            include_crops=False,
        )
    )
    assert isinstance(diff_res, AnalyzeModelRendersOutput)
    assert diff_res.any_blank is False
    assert diff_res.crops_included is False
    assert len(diff_res.diffs) == 1
    d = diff_res.diffs[0]
    assert not d.identical
    assert d.changed_fraction > 0.01
    assert len(d.regions) >= 1
    assert Path(d.regions[0].crop_path).is_file()
