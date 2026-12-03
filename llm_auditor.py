"""RAG auditor for COCO annotations and training metrics, using Ollama tool calling."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import requests
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
COCO_PATH = ROOT / "dataset" / "annotations" / "instances_default.json"
METRICS_PATH = ROOT / "outputs" / "training_metrics.csv"
INDEX_DIR = ROOT / "outputs" / "rag_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_documents(coco_path: Path, metrics_path: Path) -> list[str]:
    documents: list[str] = []
    if coco_path.exists():
        coco = json.loads(coco_path.read_text(encoding="utf-8"))
        anns_by_image: dict[int, list[dict[str, Any]]] = {}
        for ann in coco.get("annotations", []):
            anns_by_image.setdefault(int(ann["image_id"]), []).append(ann)
        categories = {int(cat["id"]): cat["name"] for cat in coco.get("categories", [])}
        for image in coco.get("images", []):
            anns = anns_by_image.get(int(image["id"]), [])
            ann_text = []
            for ann in anns:
                x, y, w, h = ann["bbox"]
                name = categories.get(int(ann["category_id"]), "unknown")
                ann_text.append(f"class={name}; bbox_xywh=({x:.1f},{y:.1f},{w:.1f},{h:.1f}); area={float(ann.get('area', w*h)):.1f}")
            documents.append(
                f"COCO image id={image['id']}; file={image.get('file_name')}; dimensions={image.get('width')}x{image.get('height')}; annotations: "
                + (" | ".join(ann_text) if ann_text else "no detected person box")
            )
        documents.append(
            f"COCO summary: {len(coco.get('images', []))} images, {len(coco.get('annotations', []))} annotations, "
            f"categories={list(categories.values())}."
        )
    else:
        documents.append("COCO annotation file is not available yet.")

    if metrics_path.exists():
        with metrics_path.open("r", newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        for row in rows:
            documents.append("Training metric record: " + ", ".join(f"{key}={value}" for key, value in row.items()))
        if rows:
            last = rows[-1]
            documents.append(f"Latest training metrics: epoch={last.get('epoch')}, train_loss={last.get('train_loss')}, val_loss={last.get('val_loss')}, lr={last.get('learning_rate')}.")
    else:
        documents.append("Training metrics CSV is not available yet.")
    return documents


def build_vector_store(documents: list[str]) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    encoder = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = encoder.encode(documents, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
    np.save(INDEX_DIR / "embeddings.npy", embeddings.astype(np.float32))
    (INDEX_DIR / "chunks.json").write_text(json.dumps(documents, indent=2), encoding="utf-8")
    (INDEX_DIR / "model.txt").write_text(EMBEDDING_MODEL, encoding="utf-8")
    print(f"Built dense vector index with {len(documents)} chunks at {INDEX_DIR}")


def retrieve_context(question: str, top_k: int = 5) -> list[str]:
    embeddings_path = INDEX_DIR / "embeddings.npy"
    chunks_path = INDEX_DIR / "chunks.json"
    if not embeddings_path.exists() or not chunks_path.exists():
        build_vector_store(load_documents(COCO_PATH, METRICS_PATH))
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    embeddings = np.load(embeddings_path)
    encoder = SentenceTransformer(EMBEDDING_MODEL)
    query = encoder.encode([question], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
    scores = embeddings @ query
    best_indices = np.argsort(scores)[::-1][: min(top_k, len(chunks))]
    return [chunks[int(index)] for index in best_indices]


def bbox_area_statistics(coco_path: Path = COCO_PATH) -> dict[str, Any]:
    """Tool 1: compute person bounding-box area statistics and flag tiny boxes."""
    data = json.loads(coco_path.read_text(encoding="utf-8"))
    areas = [float(ann.get("area", ann["bbox"][2] * ann["bbox"][3])) for ann in data.get("annotations", [])]
    if not areas:
        return {"annotation_count": 0, "message": "No bounding boxes are present in the COCO file."}
    threshold = 32 * 32
    tiny = [area for area in areas if area < threshold]
    return {
        "annotation_count": len(areas),
        "minimum_area_px": round(min(areas), 2),
        "median_area_px": round(float(np.median(areas)), 2),
        "maximum_area_px": round(max(areas), 2),
        "tiny_box_threshold_px": threshold,
        "tiny_box_count": len(tiny),
        "tiny_box_fraction": round(len(tiny) / len(areas), 4),
    }


def class_distribution(coco_path: Path = COCO_PATH) -> dict[str, Any]:
    """Tool 2: compute annotation counts per COCO category."""
    data = json.loads(coco_path.read_text(encoding="utf-8"))
    names = {int(category["id"]): category["name"] for category in data.get("categories", [])}
    counts = {name: 0 for name in names.values()}
    for ann in data.get("annotations", []):
        name = names.get(int(ann["category_id"]), "unknown")
        counts[name] = counts.get(name, 0) + 1
    total = sum(counts.values())
    return {"annotation_count": total, "counts_by_class": counts, "class_fractions": {k: round(v / total, 4) if total else 0.0 for k, v in counts.items()}}


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bbox_area_statistics",
            "description": "Compute bounding box area statistics and count suspiciously small boxes from the COCO JSON.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "class_distribution",
            "description": "Calculate the annotation count and class balance from the COCO JSON.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


def ask_ollama(question: str, context: list[str], base_url: str, model: str) -> str:
    system_prompt = (
        "You are a dataset quality auditor. Answer only from the retrieved context and executed tool outputs. "
        "When asked about small boxes, call bbox_area_statistics. When asked about class balance or imbalance, "
        "call class_distribution. State when the data is missing; never invent metrics."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt + "\nRetrieved context:\n" + "\n".join(context)},
        {"role": "user", "content": question},
    ]
    response = requests.post(
        f"{base_url.rstrip('/')}/chat",
        json={"model": model, "messages": messages, "tools": TOOLS, "stream": False},
        timeout=180,
    )
    response.raise_for_status()
    assistant_message = response.json().get("message", {})
    tool_calls = assistant_message.get("tool_calls", [])
    if not tool_calls:
        return assistant_message.get("content", "The LLM returned no text.")

    messages.append(assistant_message)
    tool_results: list[dict[str, Any]] = []
    for call in tool_calls:
        name = call.get("function", {}).get("name")
        if name == "bbox_area_statistics":
            result = bbox_area_statistics()
        elif name == "class_distribution":
            result = class_distribution()
        else:
            result = {"error": f"Unknown tool requested: {name}"}
        tool_results.append({"tool": name, "result": result})
        messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result)})

    followup = requests.post(
        f"{base_url.rstrip('/')}/chat",
        json={"model": model, "messages": messages, "tools": TOOLS, "stream": False},
        timeout=180,
    )
    followup.raise_for_status()
    answer = followup.json().get("message", {}).get("content", "No final answer returned.")
    return answer + "\n\nExecuted tool results:\n" + json.dumps(tool_results, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask grounded questions about the COCO dataset and training metrics.")
    parser.add_argument("--build-index", action="store_true", help="Rebuild the local dense embedding index.")
    parser.add_argument("--query", type=str, help="Natural-language dataset health question.")
    parser.add_argument("--model", default="qwen2.5:3b", help="Ollama model with tool-calling support.")
    parser.add_argument("--ollama-url", default="http://localhost:11434/api")
    args = parser.parse_args()

    documents = load_documents(COCO_PATH, METRICS_PATH)
    if args.build_index:
        build_vector_store(documents)
        if not args.query:
            return
    if not args.query:
        parser.error("Provide --query or --build-index.")
    context = retrieve_context(args.query)
    print("Retrieved evidence:")
    for item in context:
        print("- " + item)
    try:
        answer = ask_ollama(args.query, context, args.ollama_url, args.model)
    except requests.RequestException as exc:
        print("\nCould not contact Ollama. Install/start Ollama and pull the model first.")
        print("Commands: ollama pull qwen2.5:3b")
        print(f"Connection detail: {exc}")
        print("\nLocal Python tool results (fallback):")
        if any(word in args.query.lower() for word in ("small", "area", "box")):
            print(json.dumps(bbox_area_statistics(), indent=2))
        if any(word in args.query.lower() for word in ("class", "imbalance", "balance", "distribution")):
            print(json.dumps(class_distribution(), indent=2))
        return
    print("\nAuditor answer:\n" + answer)


if __name__ == "__main__":
    main()
