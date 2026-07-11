"""Model export helpers — extensible across output formats."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

SUPPORTED_FORMATS: dict[str, dict[str, Any]] = {
    "onnx": {"simplify": True, "opset": 12},
}


def supported_formats() -> tuple[str, ...]:
    return tuple(SUPPORTED_FORMATS.keys())


def export_model(
    weights: Path,
    fmt: str,
    *,
    imgsz: int = 640,
    device: str = "",
    output: Path | None = None,
) -> Path:
    if fmt not in SUPPORTED_FORMATS:
        supported = ", ".join(SUPPORTED_FORMATS)
        raise ValueError(f"Unsupported format: {fmt!r}. Supported: {supported}")

    if not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")

    from ultralytics import YOLO

    model = YOLO(str(weights))
    export_kwargs = dict(SUPPORTED_FORMATS[fmt])
    exported = Path(
        model.export(
            format=fmt,
            imgsz=imgsz,
            device=device,
            **export_kwargs,
        )
    )

    if output is None:
        return exported.resolve()

    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != output:
        shutil.copy2(exported, output)
    return output