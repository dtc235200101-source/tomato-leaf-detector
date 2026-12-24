"""Planning and safety checks for externally sourced tomato detection data."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, UnidentifiedImageError

from tomato_det.common.classes import ClassSpec


@dataclass(frozen=True, slots=True)
class SourceAudit:
    source_id: str
    accepted: bool
    image_count: int
    labelled_image_count: int
    box_count: int
    issues: list[str]


def load_expansion_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Expansion config must be a YAML mapping")
    targets = config.get("target_primary_class_images")
    if not isinstance(targets, dict) or not targets:
        raise ValueError("target_primary_class_images is required")
    if sum(targets.values()) != config.get("target_images"):
        raise ValueError("target_primary_class_images must sum to target_images")
    ratios = config.get("split_ratio")
    if not isinstance(ratios, dict) or abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("split_ratio must sum to 1")
    return config


def build_expansion_plan(
    config: dict[str, Any], current_primary_counts: Counter[str]
) -> dict[str, Any]:
    """Report exact class deficits without claiming proposed sources are acquired."""
    targets = config["target_primary_class_images"]
    target_images = int(config["target_images"])
    classes = {
        slug: {
            "current": int(current_primary_counts.get(slug, 0)),
            "target": int(target),
            "to_collect": max(0, int(target) - int(current_primary_counts.get(slug, 0))),
        }
        for slug, target in targets.items()
    }
    total_current = sum(item["current"] for item in classes.values())
    return {
        "target_images": target_images,
        "current_images_counted_by_primary_class": total_current,
        "images_to_collect": max(0, target_images - total_current),
        "classes": classes,
        "target_splits": {
            name: round(target_images * float(ratio))
            for name, ratio in config["split_ratio"].items()
        },
        "evaluation_policy": config["evaluation_policy"],
    }


def primary_class_counts_from_yolo(
    processed_yolo_dir: Path, classes: list[ClassSpec]
) -> Counter[str]:
    """Count each current YOLO image once by its deterministic primary class.

    The primary class is the class with most labelled boxes; ties use the lower
    configured class ID. This is used only to plan image collection quotas,
    never to change image labels or detector annotations.
    """
    id_to_slug = {item.id: item.slug for item in classes}
    counts: Counter[str] = Counter()
    for split in ("train", "val", "test"):
        labels_dir = processed_yolo_dir / "labels" / split
        if not labels_dir.is_dir():
            continue
        for label_path in sorted(labels_dir.glob("*.txt")):
            class_counts: Counter[int] = Counter()
            for line in label_path.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if not fields:
                    continue
                try:
                    class_id = int(fields[0])
                except ValueError:
                    continue
                if class_id in id_to_slug:
                    class_counts[class_id] += 1
            if class_counts:
                primary_id = min(
                    class_counts, key=lambda class_id: (-class_counts[class_id], class_id)
                )
                counts[id_to_slug[primary_id]] += 1
    return counts


def _parse_yolo_label(label_path: Path, allowed_ids: set[int]) -> tuple[int, list[str]]:
    boxes = 0
    issues: list[str] = []
    lines = label_path.read_text(encoding="utf-8").splitlines()
    for line_number, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) != 5:
            issues.append(f"{label_path.name}:{line_number}: expected 5 YOLO fields")
            continue
        try:
            class_id = int(parts[0])
            x, y, width, height = (float(value) for value in parts[1:])
        except ValueError:
            issues.append(f"{label_path.name}:{line_number}: non-numeric YOLO value")
            continue
        if class_id not in allowed_ids:
            issues.append(f"{label_path.name}:{line_number}: unmapped source class {class_id}")
            continue
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
            issues.append(f"{label_path.name}:{line_number}: invalid normalized box")
            continue
        if x - width / 2 < 0 or x + width / 2 > 1 or y - height / 2 < 0 or y + height / 2 > 1:
            issues.append(f"{label_path.name}:{line_number}: box exceeds image bounds")
            continue
        boxes += 1
    return boxes, issues


def audit_external_yolo_source(source_dir: Path, classes: list[ClassSpec]) -> SourceAudit:
    """Audit an external source before any merge/export takes place."""
    manifest_path = source_dir / "source.yaml"
    if not manifest_path.is_file():
        return SourceAudit(source_dir.name, False, 0, 0, 0, ["Missing source.yaml"])
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = yaml.safe_load(stream)
    if not isinstance(manifest, dict):
        return SourceAudit(source_dir.name, False, 0, 0, 0, ["source.yaml must be a mapping"])
    required = {"source_id", "source_url", "license", "annotation_format", "label_mapping"}
    issues = [f"Missing required field: {field}" for field in sorted(required.difference(manifest))]
    if manifest.get("annotation_format") != "yolo_xywh_normalized":
        issues.append("annotation_format must be yolo_xywh_normalized")
    allowed_slugs = {item.slug for item in classes}
    mapping = manifest.get("label_mapping")
    if not isinstance(mapping, dict):
        issues.append("label_mapping must be a mapping of source id to project slug")
        mapping = {}
    normalized_mapping: dict[int, str] = {}
    for source_id, slug in mapping.items():
        try:
            class_id = int(source_id)
        except (TypeError, ValueError):
            issues.append(f"Invalid source class id: {source_id}")
            continue
        if slug not in allowed_slugs:
            issues.append(f"Unknown project class slug in mapping: {slug}")
            continue
        normalized_mapping[class_id] = slug
    images_dir = source_dir / str(manifest.get("images_dir", "images"))
    labels_dir = source_dir / str(manifest.get("labels_dir", "labels"))
    if not images_dir.is_dir():
        issues.append(f"Missing images directory: {images_dir}")
    if not labels_dir.is_dir():
        issues.append(f"Missing labels directory: {labels_dir}")
    if issues:
        return SourceAudit(str(manifest.get("source_id", source_dir.name)), False, 0, 0, 0, issues)
    image_extensions = {".jpg", ".jpeg", ".png", ".webp"}
    image_paths = sorted(
        path for path in images_dir.rglob("*") if path.suffix.lower() in image_extensions
    )
    labelled_images = 0
    boxes = 0
    for image_path in image_paths:
        try:
            with Image.open(image_path) as image:
                image.verify()
        except (UnidentifiedImageError, OSError):
            issues.append(f"Corrupt image: {image_path.relative_to(source_dir)}")
            continue
        label_path = labels_dir / image_path.relative_to(images_dir).with_suffix(".txt")
        if not label_path.is_file():
            issues.append(f"Missing label: {label_path.relative_to(source_dir)}")
            continue
        valid_boxes, label_issues = _parse_yolo_label(label_path, set(normalized_mapping))
        issues.extend(label_issues)
        if valid_boxes:
            labelled_images += 1
            boxes += valid_boxes
        else:
            issues.append(f"No valid boxes: {label_path.relative_to(source_dir)}")
    return SourceAudit(
        str(manifest["source_id"]), not issues, len(image_paths), labelled_images, boxes, issues
    )


def audit_as_dict(source_dir: Path, classes: list[ClassSpec]) -> dict[str, Any]:
    return asdict(audit_external_yolo_source(source_dir, classes))
