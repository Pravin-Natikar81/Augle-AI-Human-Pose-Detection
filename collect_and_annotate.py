"""Collect human-posture images from Wikimedia Commons and annotate with Grounding DINO.

Example:
    python collect_and_annotate.py --limit 150
    python collect_and_annotate.py --limit 20 --download-only
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "dataset" / "images"
ANNOTATION_DIR = ROOT / "dataset" / "annotations"
COCO_PATH = ANNOTATION_DIR / "instances_default.json"
API_URL = "https://commons.wikimedia.org/w/api.php"
CATEGORY_URL = "https://commons.wikimedia.org/wiki/Category:Human_postures"
USER_AGENT = "AugleAI-HumanPoseStudentProject/1.0 (educational dataset collection)"


def safe_json(response: Any) -> dict[str, Any] | None:
    """Parse a Playwright API response safely; skip empty/non-JSON responses."""
    try:
        if not response.ok:
            print(f"  HTTP {response.status}; skipping response")
            return None
        body = response.text()
        if not body.strip():
            print("  Empty response; skipping")
            return None
        return json.loads(body)
    except (PlaywrightError, json.JSONDecodeError, ValueError) as exc:
        print(f"  Could not parse API response: {exc}")
        return None


def fetch_category_files(request: Any, category: str, limit: int) -> list[str]:
    """Return Wikimedia file titles, following the API continuation token."""
    titles: list[str] = []
    continuation: dict[str, str] = {}
    while len(titles) < limit:
        params: dict[str, str] = {
            "action": "query",
            "format": "json",
            "list": "categorymembers",
            "cmtitle": category,
            "cmtype": "file",
            "cmlimit": "max",
        }
        params.update(continuation)
        response = request.get(API_URL, params=params, timeout=60000)
        payload = safe_json(response)
        if not payload:
            break
        members = payload.get("query", {}).get("categorymembers", [])
        titles.extend(item["title"] for item in members if item.get("title"))
        continuation = payload.get("continue", {})
        if not continuation or not members:
            break
    # Preserve order and remove duplicates.
    return list(dict.fromkeys(titles))[:limit]


def fetch_image_metadata(request: Any, titles: list[str]) -> list[dict[str, Any]]:
    """Fetch image URLs and dimensions in batches of 25 file titles."""
    results: list[dict[str, Any]] = []
    for start in range(0, len(titles), 25):
        batch = titles[start : start + 25]
        response = request.get(
            API_URL,
            params={
                "action": "query",
                "format": "json",
                "titles": "|".join(batch),
                "prop": "imageinfo",
                "iiprop": "url|size|extmetadata",
            },
            timeout=60000,
        )
        payload = safe_json(response)
        if not payload:
            continue
        pages = payload.get("query", {}).get("pages", {})
        page_values = pages.values() if isinstance(pages, dict) else pages
        for page in page_values:
            info = page.get("imageinfo", [])
            if not info:
                continue
            item = info[0]
            if not item.get("url"):
                continue
            results.append(
                {
                    "title": page.get("title", "image"),
                    "url": item["url"],
                    "width": int(item.get("width", 0)),
                    "height": int(item.get("height", 0)),
                    "description_url": item.get("descriptionurl", ""),
                    "license": item.get("extmetadata", {}).get("LicenseShortName", {}).get("value", ""),
                }
            )
    return results


class GroundingDINOAnnotator:
    """Zero-shot person detector using the Hugging Face Grounding DINO checkpoint."""

    def __init__(self, model_id: str, box_threshold: float, text_threshold: float) -> None:
        try:
            import torch
            from PIL import Image
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Install the pinned requirements before annotation. "
                "See README.md for the Python 3.14 setup."
            ) from exc

        self.torch = torch
        self.Image = Image
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading Grounding DINO model {model_id} on {self.device}...")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold

    def detect(self, image_path: Path) -> list[list[float]]:
        image = self.Image.open(image_path).convert("RGB")
        width, height = image.size
        inputs = self.processor(images=image, text="person.", return_tensors="pt")
        inputs = {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        processed = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[(height, width)],
        )[0]
        boxes: list[list[float]] = []
        for box in processed.get("boxes", []).detach().cpu().tolist():
            x1, y1, x2, y2 = [float(v) for v in box]
            x1 = max(0.0, min(x1, width - 1.0))
            y1 = max(0.0, min(y1, height - 1.0))
            x2 = max(0.0, min(x2, width))
            y2 = max(0.0, min(y2, height))
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2 - x1, y2 - y1])
        return boxes


def save_coco(data: dict[str, Any]) -> None:
    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
    temporary = COCO_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(COCO_PATH)


def collect(args: argparse.Namespace) -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)

    annotator = None
    if not args.download_only:
        annotator = GroundingDINOAnnotator(
            args.model_id, args.box_threshold, args.text_threshold
        )

    coco: dict[str, Any] = {
        "info": {
            "description": "Human postures dataset collected from Wikimedia Commons",
            "version": "1.0",
            "year": 2026,
            "contributor": "Augle AI Human Pose project",
            "source_category": args.category,
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "person", "supercategory": "person"}],
    }
    image_id = 1
    annotation_id = 1

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(CATEGORY_URL, wait_until="domcontentloaded", timeout=60000)
        print(f"Opened Wikimedia category page: {CATEGORY_URL}")
        browser.close()

        request = playwright.request.new_context(
            extra_http_headers={"User-Agent": USER_AGENT}
        )
        try:
            print(f"Reading category: {args.category}")
            titles = fetch_category_files(request, args.category, args.max_candidates)
            print(f"Found {len(titles)} file entries in the category API.")
            metadata = fetch_image_metadata(request, titles)
            metadata.sort(key=lambda item: item["width"] * item["height"], reverse=True)
            downloaded = 0
            for item in metadata:
                if downloaded >= args.limit:
                    break
                if item["width"] < args.min_width or item["height"] < args.min_height:
                    continue
                suffix = Path(urlparse(item["url"]).path).suffix.lower()
                if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
                    suffix = ".jpg"
                stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(item["title"]).stem)[:60]
                filename = f"human_posture_{downloaded + 1:04d}_{stem}{suffix}"
                destination = IMAGE_DIR / filename
                if destination.exists() and destination.stat().st_size > 0:
                    image_bytes = destination.read_bytes()
                else:
                    try:
                        image_response = request.get(item["url"], timeout=90000)
                        if not image_response.ok:
                            print(f"Skipping {item['title']}: HTTP {image_response.status}")
                            continue
                        image_bytes = image_response.body()
                        if not image_bytes:
                            print(f"Skipping empty file: {item['title']}")
                            continue
                        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
                        decoded = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
                        if decoded is None:
                            print(f"Skipping unreadable image: {item['title']}")
                            continue
                        actual_height, actual_width = decoded.shape[:2]
                        if actual_width < args.min_width or actual_height < args.min_height:
                            continue
                        destination.write_bytes(image_bytes)
                    except (PlaywrightError, OSError) as exc:
                        print(f"Download failed for {item['title']}: {exc}")
                        continue

                decoded = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if decoded is None:
                    continue
                height, width = decoded.shape[:2]
                coco_image = {
                    "id": image_id,
                    "file_name": filename,
                    "width": width,
                    "height": height,
                    "source_url": item["description_url"],
                    "license": item["license"],
                }
                coco["images"].append(coco_image)
                if annotator is not None:
                    boxes = annotator.detect(destination)
                    for x, y, box_width, box_height in boxes:
                        coco["annotations"].append(
                            {
                                "id": annotation_id,
                                "image_id": image_id,
                                "category_id": 1,
                                "bbox": [round(x, 2), round(y, 2), round(box_width, 2), round(box_height, 2)],
                                "area": round(box_width * box_height, 2),
                                "iscrowd": 0,
                                "segmentation": [],
                            }
                        )
                        annotation_id += 1
                downloaded += 1
                image_id += 1
                print(f"Saved {downloaded}/{args.limit}: {filename}")
                if downloaded % 5 == 0:
                    save_coco(coco)
                time.sleep(0.15)  # polite request pacing
            save_coco(coco)
            print(f"\nFinished. Images saved: {downloaded}")
            print(f"Person boxes saved: {len(coco['annotations'])}")
            print(f"COCO JSON: {COCO_PATH}")
            if downloaded < args.limit:
                print("NOTE: The selected category did not provide the requested count. Add more Commons categories or search results.")
            if args.download_only:
                print("Download-only mode: no model annotations were generated.")
        finally:
            request.dispose()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect and auto-annotate human-posture images.")
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--max-candidates", type=int, default=1000)
    parser.add_argument("--category", default="Category:Human_postures")
    parser.add_argument("--min-width", type=int, default=800)
    parser.add_argument("--min-height", type=int, default=600)
    parser.add_argument("--model-id", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--box-threshold", type=float, default=0.25)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--download-only", action="store_true", help="Download images without model inference.")
    return parser.parse_args()


if __name__ == "__main__":
    collect(parse_args())
