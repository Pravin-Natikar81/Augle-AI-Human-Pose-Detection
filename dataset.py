"""COCO reader, validator, and OpenCV preprocessing with geometry-safe augmentation."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class CocoFormatError(ValueError):
    pass


def validate_coco_json(coco_path: str | Path) -> dict[str, Any]:
    """Validate core COCO detection keys and annotation references."""
    path = Path(coco_path)
    if not path.exists():
        raise FileNotFoundError(f"COCO JSON not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("images", "annotations", "categories"):
        if key not in data or not isinstance(data[key], list):
            raise CocoFormatError(f"COCO file must contain a list named '{key}'.")
    image_ids = set()
    for image in data["images"]:
        for key in ("id", "file_name", "width", "height"):
            if key not in image:
                raise CocoFormatError(f"Image entry missing '{key}': {image}")
        if image["id"] in image_ids:
            raise CocoFormatError(f"Duplicate image id: {image['id']}")
        image_ids.add(image["id"])
    category_ids = {category["id"] for category in data["categories"]}
    annotation_ids = set()
    for ann in data["annotations"]:
        for key in ("id", "image_id", "category_id", "bbox", "area", "iscrowd"):
            if key not in ann:
                raise CocoFormatError(f"Annotation missing '{key}': {ann}")
        if ann["id"] in annotation_ids:
            raise CocoFormatError(f"Duplicate annotation id: {ann['id']}")
        annotation_ids.add(ann["id"])
        if ann["image_id"] not in image_ids:
            raise CocoFormatError(f"Annotation references missing image id {ann['image_id']}")
        if ann["category_id"] not in category_ids:
            raise CocoFormatError(f"Annotation references missing category id {ann['category_id']}")
        bbox = ann["bbox"]
        if not isinstance(bbox, list) or len(bbox) != 4 or any(float(v) < 0 for v in bbox):
            raise CocoFormatError(f"Invalid COCO xywh bbox: {bbox}")
        if float(bbox[2]) <= 0 or float(bbox[3]) <= 0:
            raise CocoFormatError(f"Non-positive bbox dimensions: {bbox}")
    return data


def transform_bbox_xywh(bbox: list[float], matrix: np.ndarray, width: int, height: int) -> list[float]:
    """Apply a 2x3 affine matrix to all four bbox corners, then clip to image."""
    x, y, box_w, box_h = [float(v) for v in bbox]
    corners = np.array(
        [[[x, y], [x + box_w, y], [x, y + box_h], [x + box_w, y + box_h]]],
        dtype=np.float32,
    )
    transformed = cv2.transform(corners, matrix)[0]
    x1 = float(np.clip(transformed[:, 0].min(), 0, width - 1))
    y1 = float(np.clip(transformed[:, 1].min(), 0, height - 1))
    x2 = float(np.clip(transformed[:, 0].max(), 0, width))
    y2 = float(np.clip(transformed[:, 1].max(), 0, height))
    if x2 <= x1 or y2 <= y1:
        return [0.0, 0.0, 0.0, 0.0]
    return [x1, y1, x2 - x1, y2 - y1]


class CocoPoseDataset(Dataset):
    """One sample per image; uses the largest person box as regression target."""

    def __init__(
        self,
        coco_json: str | Path,
        image_root: str | Path,
        image_size: int = 224,
        augment: bool = False,
    ) -> None:
        self.coco = validate_coco_json(coco_json)
        self.image_root = Path(image_root)
        self.image_size = int(image_size)
        self.augment = bool(augment)
        anns_by_image: dict[int, list[dict[str, Any]]] = {}
        for ann in self.coco["annotations"]:
            anns_by_image.setdefault(int(ann["image_id"]), []).append(ann)
        self.samples = []
        for image in self.coco["images"]:
            anns = anns_by_image.get(int(image["id"]), [])
            if not anns:
                continue
            target_ann = max(anns, key=lambda ann: float(ann["bbox"][2]) * float(ann["bbox"][3]))
            self.samples.append((image, target_ann["bbox"]))
        if not self.samples:
            raise ValueError("No annotated person boxes found. Run collect_and_annotate.py with Grounding DINO first.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_info, original_bbox = self.samples[index]
        image_path = self.image_root / image_info["file_name"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        old_h, old_w = image.shape[:2]
        size = self.image_size
        scale_x, scale_y = size / old_w, size / old_h
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        x, y, w, h = [float(v) for v in original_bbox]
        bbox = [x * scale_x, y * scale_y, w * scale_x, h * scale_y]

        if self.augment:
            # Horizontal flip: x changes to W - (x + width).
            if random.random() < 0.5:
                image = cv2.flip(image, 1)
                bbox[0] = size - (bbox[0] + bbox[2])
            # Small rotation and translation; transform all four box corners.
            if random.random() < 0.7:
                angle = random.uniform(-10.0, 10.0)
                tx = random.uniform(-0.04, 0.04) * size
                ty = random.uniform(-0.04, 0.04) * size
                matrix = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1.0)
                matrix[0, 2] += tx
                matrix[1, 2] += ty
                image = cv2.warpAffine(image, matrix, (size, size), borderMode=cv2.BORDER_REFLECT_101)
                bbox = transform_bbox_xywh(bbox, matrix, size, size)
            if bbox[2] <= 1 or bbox[3] <= 1:
                # Rare crop-out: retry the same sample without random geometry.
                return self._get_without_augment(index)

        image = image.astype(np.float32) / 255.0
        image = (image - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )
        image = np.transpose(image, (2, 0, 1)).copy()
        cx = (bbox[0] + bbox[2] / 2) / size
        cy = (bbox[1] + bbox[3] / 2) / size
        bw = bbox[2] / size
        bh = bbox[3] / size
        target = torch.tensor([cx, cy, bw, bh], dtype=torch.float32).clamp(0.0, 1.0)
        return torch.from_numpy(image), target

    def _get_without_augment(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_info, original_bbox = self.samples[index]
        image_path = self.image_root / image_info["file_name"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        old_h, old_w = image.shape[:2]
        size = self.image_size
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        x, y, w, h = [float(v) for v in original_bbox]
        bbox = [x * size / old_w, y * size / old_h, w * size / old_w, h * size / old_h]
        image = image.astype(np.float32) / 255.0
        image = (image - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )
        image = np.transpose(image, (2, 0, 1)).copy()
        target = torch.tensor(
            [(bbox[0] + bbox[2] / 2) / size, (bbox[1] + bbox[3] / 2) / size, bbox[2] / size, bbox[3] / size],
            dtype=torch.float32,
        ).clamp(0.0, 1.0)
        return torch.from_numpy(image), target
