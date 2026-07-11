"""Commu event button detection — dataset build, train, and evaluate."""

from __future__ import annotations

import json
import random
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from kaa_intelligence import PROJECT_ROOT
from kaa_intelligence.common.export import export_model, supported_formats
from kaa_intelligence.common.preprocess import HueRandomizeStep, PreprocessStep
from kaa_intelligence.common.yolo import write_data_yaml, xywh_to_yolo

TASK_NAME = "commu-event-buttons"
CLASS_ID = 0
CLASS_NAME = "commu_event_button"
LOG_FILE = "commu-event-buttons.log"
IMG_PATTERN = re.compile(r"^rect_\d+_[12]_[a-f0-9]+\.png$")

DEFAULT_OUTPUT = PROJECT_ROOT / "datasets" / "commu-event-buttons"
DEFAULT_DATA = DEFAULT_OUTPUT / "data.yaml"
DEFAULT_RUNS = PROJECT_ROOT / "runs" / TASK_NAME
DEFAULT_WEIGHTS = DEFAULT_RUNS / "train" / "weights" / "best.pt"
DEFAULT_EXPORT_OUTPUT = PROJECT_ROOT / "weights" / TASK_NAME / "best.onnx"
DEFAULT_MODEL = "yolo11n.pt"
EXPORT_FORMATS = supported_formats()


@dataclass(frozen=True)
class TraceRecord:
    image: str
    rect_count: int
    rects: list[list[int]]
    annotated_image: str | None = None

    @property
    def is_positive(self) -> bool:
        return self.rect_count in (2, 3)

    @property
    def is_negative(self) -> bool:
        return self.rect_count in (0, 1)


@dataclass
class BuildConfig:
    source_dir: Path
    output_dir: Path = DEFAULT_OUTPUT
    val_ratio: float = 0.2
    seed: int = 42
    hue_variants: int = 3
    hue_max_shift: int = 30


@dataclass
class BuildStats:
    source_records: int
    positive_records: int
    negative_records: int
    train_images: int
    val_images: int
    train_positive: int
    val_positive: int


@dataclass
class TrainConfig:
    data: Path = DEFAULT_DATA
    model: str = DEFAULT_MODEL
    epochs: int = 100
    imgsz: int = 640
    batch: int = 8
    device: str = ""
    project: Path = DEFAULT_RUNS
    name: str = "train"
    workers: int = 2
    patience: int = 30


@dataclass
class TestConfig:
    weights: Path = DEFAULT_WEIGHTS
    data: Path = DEFAULT_DATA
    imgsz: int = 640
    device: str = ""
    conf: float = 0.25
    iou: float = 0.5
    project: Path = DEFAULT_RUNS
    name: str = "val"
    predict_dir: Path | None = None


@dataclass
class ExportConfig:
    weights: Path = DEFAULT_WEIGHTS
    format: str = "onnx"
    imgsz: int = 640
    device: str = ""
    output: Path = DEFAULT_EXPORT_OUTPUT


def parse_log(log_path: Path) -> list[TraceRecord]:
    lines = [
        line.strip()
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    records: list[TraceRecord] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if not IMG_PATTERN.match(line) or "_1_" not in line:
            index += 1
            continue

        image = line
        index += 1

        annotated_image: str | None = None
        if index < len(lines) and IMG_PATTERN.match(lines[index]) and "_2_" in lines[index]:
            annotated_image = lines[index]
            index += 1

        if index >= len(lines) or not lines[index].startswith("{"):
            raise ValueError(f"Missing metadata JSON after image entry: {image}")

        payload = json.loads(lines[index])
        index += 1

        records.append(
            TraceRecord(
                image=image,
                annotated_image=annotated_image,
                rect_count=int(payload["rect_count"]),
                rects=[list(rect) for rect in payload.get("rects", [])],
            )
        )

    return records


def _record_to_yolo_lines(
    record: TraceRecord,
    image_width: int,
    image_height: int,
) -> list[str]:
    if not record.is_positive:
        return []

    lines: list[str] = []
    for rect in record.rects:
        x, y, width, height = rect
        x_center, y_center, box_width, box_height = xywh_to_yolo(
            x, y, width, height, image_width, image_height
        )
        lines.append(
            f"{CLASS_ID} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"
        )
    return lines


def _split_records(
    records: list[TraceRecord],
    val_ratio: float,
    seed: int,
) -> tuple[list[TraceRecord], list[TraceRecord]]:
    positives = [record for record in records if record.is_positive]
    negatives = [record for record in records if record.is_negative]

    rng = random.Random(seed)
    rng.shuffle(positives)
    rng.shuffle(negatives)

    def split_group(group: list[TraceRecord]) -> tuple[list[TraceRecord], list[TraceRecord]]:
        if len(group) <= 1:
            return group, []
        val_count = max(1, round(len(group) * val_ratio))
        val_count = min(val_count, len(group) - 1)
        return group[val_count:], group[:val_count]

    train_pos, val_pos = split_group(positives)
    train_neg, val_neg = split_group(negatives)
    return train_pos + train_neg, val_pos + val_neg


def _write_sample(
    image: Image.Image,
    label_lines: list[str],
    stem: str,
    split: str,
    output_dir: Path,
) -> None:
    image_dir = output_dir / "images" / split
    label_dir = output_dir / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    image.save(image_dir / f"{stem}.png")
    label_path = label_dir / f"{stem}.txt"
    label_path.write_text(
        "\n".join(label_lines) + ("\n" if label_lines else ""),
        encoding="utf-8",
    )


def _emit_record_variants(
    record: TraceRecord,
    source_dir: Path,
    split: str,
    output_dir: Path,
    hue_variants: int,
    steps: list[PreprocessStep],
    seed: int,
) -> None:
    image_path = source_dir / record.image
    if not image_path.exists():
        raise FileNotFoundError(f"Source image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    label_lines = _record_to_yolo_lines(record, width, height)

    match = re.match(r"rect_\d+_1_([a-f0-9]+)\.png$", record.image)
    if not match:
        raise ValueError(f"Unexpected image filename format: {record.image}")
    trace_id = match.group(1)

    _write_sample(image, label_lines, trace_id, split, output_dir)

    if hue_variants <= 0:
        return

    rng = np.random.default_rng((seed ^ hash(trace_id)) & 0xFFFFFFFF)
    for variant_index in range(hue_variants):
        augmented = image.copy()
        for step in steps:
            augmented = step.apply(augmented, rng)
        _write_sample(augmented, label_lines, f"{trace_id}_hue{variant_index}", split, output_dir)


def build_dataset(config: BuildConfig) -> tuple[Path, BuildStats]:
    log_path = config.source_dir / LOG_FILE
    records = parse_log(log_path)

    if config.output_dir.exists():
        shutil.rmtree(config.output_dir)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    steps = [HueRandomizeStep(max_shift=config.hue_max_shift)]
    train_records, val_records = _split_records(records, config.val_ratio, config.seed)

    for index, record in enumerate(train_records):
        _emit_record_variants(
            record,
            config.source_dir,
            "train",
            config.output_dir,
            config.hue_variants,
            steps,
            config.seed + index,
        )

    for index, record in enumerate(val_records):
        _emit_record_variants(
            record,
            config.source_dir,
            "val",
            config.output_dir,
            0,
            steps,
            config.seed + 10_000 + index,
        )

    yaml_path = write_data_yaml(config.output_dir, CLASS_NAME)
    stats = BuildStats(
        source_records=len(records),
        positive_records=sum(1 for record in records if record.is_positive),
        negative_records=sum(1 for record in records if record.is_negative),
        train_images=len(list((config.output_dir / "images" / "train").glob("*.png"))),
        val_images=len(list((config.output_dir / "images" / "val").glob("*.png"))),
        train_positive=sum(1 for record in train_records if record.is_positive),
        val_positive=sum(1 for record in val_records if record.is_positive),
    )

    (config.output_dir / "build_stats.json").write_text(
        json.dumps(asdict(stats), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return yaml_path, stats


def train(config: TrainConfig | None = None) -> None:
    from ultralytics import YOLO

    config = config or TrainConfig()
    if not config.data.exists():
        raise FileNotFoundError(
            f"Dataset config not found: {config.data}. "
            f"Run `kaai build {TASK_NAME}` first."
        )

    model = YOLO(config.model)
    model.train(
        data=str(config.data.resolve()),
        epochs=config.epochs,
        imgsz=config.imgsz,
        batch=config.batch,
        device=config.device,
        project=str(config.project),
        name=config.name,
        workers=config.workers,
        patience=config.patience,
        hsv_h=0.0,
        hsv_s=0.2,
        hsv_v=0.2,
        mosaic=0.5,
        flipud=0.0,
        fliplr=0.0,
        scale=0.2,
        translate=0.05,
    )


def test(config: TestConfig | None = None) -> None:
    from ultralytics import YOLO

    config = config or TestConfig()
    if not config.weights.exists():
        raise FileNotFoundError(f"Weights not found: {config.weights}")

    model = YOLO(str(config.weights))

    if config.predict_dir is not None:
        model.predict(
            source=str(config.predict_dir),
            imgsz=config.imgsz,
            device=config.device,
            conf=config.conf,
            iou=config.iou,
            project=str(config.project),
            name=f"{config.name}_predict",
            save=True,
        )
        return

    if not config.data.exists():
        raise FileNotFoundError(
            f"Dataset config not found: {config.data}. "
            f"Run `kaai build {TASK_NAME}` first."
        )

    model.val(
        data=str(config.data.resolve()),
        imgsz=config.imgsz,
        device=config.device,
        conf=config.conf,
        iou=config.iou,
        project=str(config.project),
        name=config.name,
    )


def export(config: ExportConfig | None = None) -> Path:
    config = config or ExportConfig()
    return export_model(
        config.weights,
        config.format,
        imgsz=config.imgsz,
        device=config.device,
        output=config.output,
    )