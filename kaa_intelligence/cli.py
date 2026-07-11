"""Unified CLI for kaa-intelligence."""

from __future__ import annotations

from pathlib import Path

import click

from kaa_intelligence.common.export import supported_formats
from kaa_intelligence.tasks import commu_event_buttons

TASKS = {
    "commu-event-buttons": commu_event_buttons,
}

TASK_CHOICE = click.Choice(list(TASKS.keys()))


@click.group()
def cli() -> None:
    """KAA vision model training toolkit."""


@cli.command()
@click.argument("task", type=TASK_CHOICE)
@click.option(
    "--source",
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    required=True,
    help="Trace directory containing log file and screenshots.",
)
@click.option("--output", type=click.Path(path_type=Path), default=None)
@click.option("--val-ratio", type=float, default=0.2, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--hue-variants", type=int, default=3, show_default=True)
@click.option("--hue-max-shift", type=int, default=30, show_default=True)
def build(
    task: str,
    source: Path,
    output: Path | None,
    val_ratio: float,
    seed: int,
    hue_variants: int,
    hue_max_shift: int,
) -> None:
    """Build a YOLO dataset from trace data."""
    mod = TASKS[task]
    config = mod.BuildConfig(
        source_dir=source,
        output_dir=output or mod.DEFAULT_OUTPUT,
        val_ratio=val_ratio,
        seed=seed,
        hue_variants=hue_variants,
        hue_max_shift=hue_max_shift,
    )
    yaml_path, stats = mod.build_dataset(config)
    click.echo(f"Dataset written to: {config.output_dir.resolve()}")
    click.echo(f"data.yaml: {yaml_path.resolve()}")
    click.echo(
        "stats: "
        f"source={stats.source_records} "
        f"positive={stats.positive_records} "
        f"negative={stats.negative_records} "
        f"train_images={stats.train_images} "
        f"val_images={stats.val_images} "
        f"train_positive={stats.train_positive} "
        f"val_positive={stats.val_positive}"
    )


@cli.command()
@click.argument("task", type=TASK_CHOICE)
@click.option("--data", type=click.Path(path_type=Path), default=None)
@click.option("--model", default=None)
@click.option("--epochs", type=int, default=100, show_default=True)
@click.option("--imgsz", type=int, default=640, show_default=True)
@click.option("--batch", type=int, default=8, show_default=True)
@click.option("--device", default="", show_default="auto")
@click.option("--project", type=click.Path(path_type=Path), default=None)
@click.option("--name", default="train", show_default=True)
@click.option("--workers", type=int, default=2, show_default=True)
@click.option("--patience", type=int, default=30, show_default=True)
def train(
    task: str,
    data: Path | None,
    model: str | None,
    epochs: int,
    imgsz: int,
    batch: int,
    device: str,
    project: Path | None,
    name: str,
    workers: int,
    patience: int,
) -> None:
    """Train a detection model."""
    mod = TASKS[task]
    config = mod.TrainConfig(
        data=data or mod.DEFAULT_DATA,
        model=model or mod.DEFAULT_MODEL,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project or mod.DEFAULT_RUNS,
        name=name,
        workers=workers,
        patience=patience,
    )
    mod.train(config)


@cli.command()
@click.argument("task", type=TASK_CHOICE)
@click.option("--weights", type=click.Path(path_type=Path), default=None)
@click.option("--data", type=click.Path(path_type=Path), default=None)
@click.option("--imgsz", type=int, default=640, show_default=True)
@click.option("--device", default="", show_default="auto")
@click.option("--conf", type=float, default=0.25, show_default=True)
@click.option("--iou", type=float, default=0.5, show_default=True)
@click.option("--project", type=click.Path(path_type=Path), default=None)
@click.option("--name", default="val", show_default=True)
@click.option("--predict-dir", type=click.Path(path_type=Path), default=None)
def test(
    task: str,
    weights: Path | None,
    data: Path | None,
    imgsz: int,
    device: str,
    conf: float,
    iou: float,
    project: Path | None,
    name: str,
    predict_dir: Path | None,
) -> None:
    """Validate or run inference on images."""
    mod = TASKS[task]
    config = mod.TestConfig(
        weights=weights or mod.DEFAULT_WEIGHTS,
        data=data or mod.DEFAULT_DATA,
        imgsz=imgsz,
        device=device,
        conf=conf,
        iou=iou,
        project=project or mod.DEFAULT_RUNS,
        name=name,
        predict_dir=predict_dir,
    )
    mod.test(config)


@cli.command()
@click.argument("task", type=TASK_CHOICE)
@click.option("--weights", type=click.Path(path_type=Path), default=None)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(supported_formats()),
    default="onnx",
    show_default=True,
)
@click.option("--imgsz", type=int, default=640, show_default=True)
@click.option("--device", default="", show_default="auto")
@click.option("--output", type=click.Path(path_type=Path), default=None)
def export(
    task: str,
    weights: Path | None,
    fmt: str,
    imgsz: int,
    device: str,
    output: Path | None,
) -> None:
    """Export a trained model."""
    mod = TASKS[task]
    config = mod.ExportConfig(
        weights=weights or mod.DEFAULT_WEIGHTS,
        format=fmt,
        imgsz=imgsz,
        device=device,
        output=output or mod.DEFAULT_EXPORT_OUTPUT,
    )
    output_path = mod.export(config)
    click.echo(f"Exported to: {output_path}")


def main(argv: list[str] | None = None) -> None:
    cli.main(args=argv, prog_name="kaai")