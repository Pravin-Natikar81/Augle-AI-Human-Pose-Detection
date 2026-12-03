# Augle AI – Human Pose / Human Posture Dataset Pipeline

This repository provides a three-phase implementation scaffold for the Augle AI AI/ML Engineering assignment. It covers Wikimedia Commons collection, Grounding DINO person-box annotation in COCO JSON, OpenCV preprocessing, a from-scratch PyTorch box-regression CNN, TensorBoard tracking, and a local RAG auditor with Ollama function tools.

> **Important status note:** Source code is provided for all three phases, but the complete pipeline is not considered complete until you run it on your machine, verify a dataset of at least 150 high-resolution images, inspect annotations, train the model, and execute both RAG tool-call demos. A script being present is not evidence that its output has been generated or validated.

## 1. Environment

Use **Python 3.14 (64-bit)** for the most consistent dependency compatibility across the current Windows vision and embedding stack. The earlier setup used Python 3.15; the full Transformers / Sentence Transformers stack does not consistently list 3.15 as a tested classifier yet. PyTorch's Windows install guidance lists Python 3.10–3.14. See the official docs before choosing a CUDA build:

- PyTorch install selector: https://pytorch.org/get-started/locally/
- Grounding DINO model: https://huggingface.co/IDEA-Research/grounding-dino-tiny
- Ollama: https://ollama.com/

Create a virtual environment from a Python 3.14 installation:

```powershell
py -3.14 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

Install PyTorch and TorchVision using the PyTorch selector for your NVIDIA CUDA version (or choose CPU). Then install the remaining pinned packages:

```powershell
pip install -r requirements.txt
python -m playwright install chromium
```

If the PyTorch selector recommends a different torch/torchvision command for your CUDA build, use that official command and record the exact versions in your submission.

## 2. Phase 1 – Collection and zero-shot annotation

```powershell
python collect_and_annotate.py --limit 150
```

The script uses Playwright to open the Wikimedia Commons category and query its public API for image files in `Category:Human_postures`. It filters for high-resolution files (default 800×600), saves image files to `dataset/images/`, and uses the Hugging Face `IDEA-Research/grounding-dino-tiny` zero-shot model with the text prompt `person.` to produce person bounding boxes.

The COCO-format output is written to:

`dataset/annotations/instances_default.json`

To test collection without downloading the detector model:

```powershell
python collect_and_annotate.py --limit 15 --download-only
```

Download-only mode does **not** generate person annotations and is not sufficient for the training phase. If the selected Commons category contains fewer than 150 suitable images, extend `--category` / the collection source and document the source choice; do not claim 150 until the downloaded file count is verified.

## 3. Phase 2 – COCO Dataset, OpenCV geometry, and custom CNN

Validate the COCO file by importing and calling `validate_coco_json` from `dataset.py`, or start training (training validates it automatically):

```powershell
python train.py --epochs 20 --batch-size 4
```

`CocoPoseDataset` reads COCO images and person boxes, resizes images, normalizes RGB channels, and applies optional horizontal-flip plus affine rotation/translation. The four bbox corners are transformed by the same affine matrix as the image, then clipped to image bounds. The custom CNN is trained from scratch to regress the largest person box per image as normalized `(cx, cy, width, height)` values. The loss combines Smooth-L1 regression with an IoU penalty. The manual loop includes AdamW, a ReduceLROnPlateau scheduler, early stopping, and TensorBoard scalar/image logging.

Outputs:

- Best checkpoint: `models/pose_box_cnn_best.pth`
- Metrics CSV: `outputs/training_metrics.csv`
- TensorBoard logs: `logs/tensorboard/`

Open TensorBoard with:

```powershell
tensorboard --logdir logs/tensorboard
```

This is a bounding-box regression baseline, not a keypoint pose-estimation network. The assignment's selected category is human poses/postures; the supplied Grounding DINO annotation prompt detects people, not anatomical joints. State this design choice accurately in any report.

## 4. Phase 3 – RAG dataset auditor and function tools

Install and start Ollama, then pull a small local model:

```powershell
ollama pull qwen2.5:3b
```

Build the embedding index from COCO annotations and training metrics:

```powershell
python llm_auditor.py --build-index
```

Run two distinct tool-call scenarios:

```powershell
python llm_auditor.py --query "Are there suspiciously small person bounding boxes? Give the area statistics."
python llm_auditor.py --query "What is the class distribution and is the dataset imbalanced?"
```

The auditor uses `sentence-transformers/all-MiniLM-L6-v2` embeddings and a persisted NumPy cosine-similarity vector index for retrieval. It passes two custom tools to Ollama's `/api/chat` interface: `bbox_area_statistics` and `class_distribution`. Ollama must be running with a model that supports tool calling. The code prints retrieved evidence and tool results to keep answers grounded in the actual COCO/metrics files.

## 5. Reproducibility and validation checklist

- [ ] At least 150 high-resolution source images exist in `dataset/images/`.
- [ ] COCO JSON contains image records and valid person boxes; validate every annotation and inspect sample overlays.
- [ ] Run the custom CNN training loop and confirm checkpoint, CSV, and TensorBoard outputs.
- [ ] Rebuild the RAG index after updating annotations or metrics.
- [ ] Run both tool-call scenarios and retain terminal output/screenshots as demo evidence.
- [ ] Keep source image license/attribution information where available and verify reuse permissions before public redistribution.

## Project structure

```text
Augle-AI-Human-Pose-Detection/
├── collect_and_annotate.py
├── dataset.py
├── train.py
├── llm_auditor.py
├── requirements.txt
├── README.md
├── dataset/
│   ├── images/
│   └── annotations/
├── models/
├── outputs/
└── logs/
```
