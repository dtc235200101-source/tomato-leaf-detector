"""Dataset explorer endpoints: split stats, image manifests and image files.

Reads the generated split manifests (data/splits/*.txt) and the processed
YOLO layout (data/processed/tomato_yolo/images/<split>) so the web UI can
browse train/val/test images without touching the filesystem directly.
"""

from __future__ import annotations

import json
import mimetypes
import os
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, RedirectResponse

from tomato_det.common.classes import load_classes
from tomato_det.common.paths import config_path, project_root
from tomato_det.serving.schemas import (
    DatasetClassStats,
    DatasetImagePage,
    DatasetSourceStats,
    DatasetSplitsResponse,
    DatasetStatsResponse,
    SplitCount,
    SplitSummary,
)

router = APIRouter(tags=["dataset"])

PROCESSED_IMAGES = project_root() / "data" / "processed" / "tomato_yolo" / "images"
PROCESSED_LABELS = project_root() / "data" / "processed" / "tomato_yolo" / "labels"
SPLITS_DIR = project_root() / "data" / "splits"
EXPANSION_REPORT = project_root() / "reports" / "dataset_expansion_report.json"
SPLIT_NAMES = ("train", "val", "test")


def _read_split(name: str) -> list[str]:
    manifest = SPLITS_DIR / f"{name}.txt"
    if not manifest.is_file():
        return []
    image_ids: list[str] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        image_id = line.strip()
        if image_id:
            image_ids.append(image_id)
    return image_ids


def _image_file(split: str, name: str) -> Path:
    safe = Path(name).name
    candidate = PROCESSED_IMAGES / split / safe
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="image not found")
    return candidate


@router.get("/api/dataset/splits", response_model=DatasetSplitsResponse)
def splits() -> DatasetSplitsResponse:
    summary = [
        SplitSummary(
            name=name,
            count=len(_read_split(name)),
            samples=_read_split(name)[:24],
        )
        for name in SPLIT_NAMES
    ]
    return DatasetSplitsResponse(splits=summary)


@router.get("/api/dataset/images/{split}", response_model=DatasetImagePage)
def images(
    split: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=24, ge=1, le=200),
) -> DatasetImagePage:
    """Return one gallery page (preview = 24, full view loads 120 at a time)."""
    if split not in SPLIT_NAMES:
        raise HTTPException(status_code=404, detail="unknown split")
    image_ids = _read_split(split)
    return DatasetImagePage(
        split=split,
        total=len(image_ids),
        offset=offset,
        images=image_ids[offset : offset + limit],
    )


@router.get("/api/dataset/stats", response_model=DatasetStatsResponse)
def stats() -> DatasetStatsResponse:
    """Count images and boxes straight from the exported YOLO labels, never from constants."""
    classes = load_classes(config_path("classes.yaml"))
    boxes: dict[str, Counter[int]] = {name: Counter() for name in SPLIT_NAMES}
    images: dict[str, Counter[int]] = {name: Counter() for name in SPLIT_NAMES}
    for split in SPLIT_NAMES:
        labels_dir = PROCESSED_LABELS / split
        if not labels_dir.is_dir():
            continue
        for label_path in sorted(labels_dir.glob("*.txt")):
            present: set[int] = set()
            for line in label_path.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if not fields:
                    continue
                try:
                    class_id = int(fields[0])
                except ValueError:
                    continue
                boxes[split][class_id] += 1
                present.add(class_id)
            for class_id in present:
                images[split][class_id] += 1
    split_counts = {
        name: SplitCount(
            images=sum(
                1
                for path in (PROCESSED_IMAGES / name).glob("*")
                if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            )
            if (PROCESSED_IMAGES / name).is_dir()
            else 0,
            boxes=sum(boxes[name].values()),
        )
        for name in SPLIT_NAMES
    }
    per_class = [
        DatasetClassStats(
            class_id=item.id,
            slug=item.slug,
            boxes_by_split={name: boxes[name][item.id] for name in SPLIT_NAMES},
            images_by_split={name: images[name][item.id] for name in SPLIT_NAMES},
        )
        for item in classes
    ]
    return DatasetStatsResponse(
        totals=SplitCount(
            images=sum(count.images for count in split_counts.values()),
            boxes=sum(count.boxes for count in split_counts.values()),
        ),
        classes=len(classes),
        splits=split_counts,
        per_class=per_class,
        sources=_source_stats(split_counts),
    )


def _source_stats(split_counts: dict[str, SplitCount]) -> list[DatasetSourceStats]:
    """Attribute images to their source, falling back to PlantDoc when no expansion ran."""
    plantdoc = DatasetSourceStats(
        source_id="plantdoc_object_detection",
        license="CC BY 4.0",
        source_url="https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset",
        images=sum(count.images for count in split_counts.values()),
    )
    if not EXPANSION_REPORT.is_file():
        return [plantdoc]
    try:
        report = json.loads(EXPANSION_REPORT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [plantdoc]
    counts = report.get("split_counts", {})
    plantdoc_images = sum(int(value.get("plantdoc_images", 0)) for value in counts.values())
    external_images = sum(int(value.get("external_images", 0)) for value in counts.values())
    if not external_images:
        return [plantdoc]
    external = report.get("sources", {}).get("external", {})
    return [
        plantdoc.model_copy(update={"images": plantdoc_images}),
        DatasetSourceStats(
            source_id=str(external.get("source_id", "external")),
            license=external.get("license"),
            source_url=external.get("source_url"),
            images=external_images,
        ),
    ]


@router.get("/api/dataset/image/{split}", response_model=None)
def image(split: str, name: str) -> FileResponse | RedirectResponse:
    if split not in SPLIT_NAMES:
        raise HTTPException(status_code=404, detail="unknown split")
    base_url = os.environ.get("TDET_DATASET_BASE_URL", "").strip().rstrip("/")
    if base_url:
        if not base_url.startswith("https://"):
            raise HTTPException(status_code=503, detail="dataset storage URL must use HTTPS")
        if name not in {Path(item).name for item in _read_split(split)}:
            raise HTTPException(status_code=404, detail="image not found")
        return RedirectResponse(f"{base_url}/{quote(split, safe='')}/{quote(name, safe='')}")
    path = _image_file(split, name)
    media_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    return FileResponse(path, media_type=media_type)
