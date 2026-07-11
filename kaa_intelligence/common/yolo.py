"""YOLO dataset helpers shared across detection tasks."""

from __future__ import annotations

from pathlib import Path

import yaml


def xywh_to_yolo(
    x: int,
    y: int,
    width: int,
    height: int,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    x_center = (x + width / 2) / image_width
    y_center = (y + height / 2) / image_height
    return (
        x_center,
        y_center,
        width / image_width,
        height / image_height,
    )


def write_data_yaml(output_dir: Path, class_name: str) -> Path:
    data = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: class_name},
    }
    yaml_path = output_dir / "data.yaml"
    yaml_path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return yaml_path