# AISX VisionIQ v1.0.0
Enterprise computer vision and multimodal intelligence | AISX LLC

A production-oriented, end-to-end Python reference application. The self-contained CPU profile performs real image inspection, shape classification trained on synthetic images, bounding boxes, instance/semantic masks, frame tracking, motion labels, visual search, structured visual question answering, anomaly heuristics, OCR, and evidence reports. It is **not a validated general-purpose industrial detector**. Optional integrations require approved local artifacts and dependency installation.

## Architecture
```mermaid
flowchart TD
  A[Image upload or authorized sampled frames] --> B[API identity scopes rate and bounds]
  B --> C[Sanitize / decode / preprocess]
  C --> D[CPU shape model]
  C --> E[Optional YOLO SAM CLIP VLM]
  D --> F[Detection classification segmentation]
  D --> G[Tracking / motion / anomaly / OCR]
  E --> F
  F --> H[Structured question / workflow]
  G --> H
  H --> I[Evidence report and human review]
  D --> J[Tenant-scoped gallery]
  E --> J
  J --> H
  B -.-> K[Metadata-only audit and health]
  H -.-> K
  L[Offline training and holdout] --> M[Versioned JSON model and metrics]
  M --> D
```
Architectural decisions: default pipeline is deterministic, bounded and local; no model downloads or paid API required. Optional deep models configured at startup from trusted local paths, with separate deep scope. Media is decoded in-memory, previews returned to caller; gallery retains embeddings and IDs, not raw media; metadata audit retains actor, action, outcome, duration and time. No identity recognition, live CCTV monitoring, or automatic safety-critical actuation. External semantic systems can consume authorized REST endpoints or the optional read-only MCP bridge.

## Quickstart
Python 3.12; from extracted project root:
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m examples.start
```
Open http://127.0.0.1:8080, paste temporary token, select Load synthetic scene, Run analysis. Expected three shapes (circle, rectangle, triangle). Try Visual question "How many circles?" or the seven-stage Agent workflow. Register a gallery image, then search it. Select multiple sequential images in Track mode. OCR requires system Tesseract. Demo database disappears on exit.

## Actual evaluation
`python -m benchmarks.train` regenerates model and benchmark from training seed 123 (600 images) and holdout seed 987 (180 images). Tests are separate. Results in benchmarks/results.json, benchmarks/run.log, docs/test-results.txt. This uses intentionally simple colored shapes with light backgrounds. It is not COCO, industrial defect, video deepfake or safety performance. Report precision/recall at bbox IoU .5, mean bbox/mask IoU, classification report, p50/p95/p99 local elapsed processing incl. preview. No GPU/hardware measurements. For public data use optional benchmarks/coco.py with operator-provided COCO annotations/images and approved matching YOLO weights, noting label coverage, digest and subset; no public dataset has been run here.

## APIs
All /v1 routes require Authorization: Bearer token. JSON image is raw base64 (not data URL). Unknown keys rejected. IDs 1-64 safe characters. Body 8 MB, decoded single image 3 MB / 4M pixels, PNG/JPEG/WEBP single frame, up to 12 frames with 12M total pixels. Gallery quota 1000 per tenant, 20 max search results. Baseline processing downscales to 512; mask RLE row-major, starts with background, instance mask bbox/canvas coordinates working resolution; detection bbox original image coordinates (after EXIF transpose). Semantic masks are per-label working-resolution masks. No global semantic classifier.
| Endpoint | Scope | Payload / result |
|---|---|---|
| POST /v1/analyze | infer | image -> objects, masks, classification, anomaly, preview |
| POST /v1/ask | infer or deep | image, question, engine baseline or vlm -> structured evidence or unverified VLM |
| POST /v1/workflow | infer | image, question -> 7 stages, evidence summary, similarity |
| POST /v1/track | infer | frames array -> per-frame objects, track IDs, motion |
| POST /v1/ocr | infer | image -> text for human review |
| POST /v1/deep | deep | image, segment boolean -> YOLO objects / optional SAM masks |
| PUT /v1/gallery | gallery (+deep for clip) | image, id, profile baseline or clip |
| POST /v1/search | infer (+deep for clip) | image, top_k, profile |
| DELETE /v1/gallery/{id} | gallery | deletes own tenant record |
| GET /v1/audit | audit | last 100 tenant events |
| GET /health, /ready, / | public | probes, console |
422 invalid media/request or unavailable optional capability; 401/403 auth; 413 body too large; 429 rate/concurrency; 503 internal failure. No raw media in logs by design; disable ingress/body logging. Never treat output as trusted instructions.

## Persistent deployment
`python -m examples.configure --output .env` produces private config and token. `python -m examples.serve` reads KEY=VALUE file as data and binds localhost. VISION_DB defaults visioniq.db; set absolute writable path. VISION_PRINCIPALS JSON list {actor,tenant,scopes,sha256}; scopes infer/gallery/audit/deep; use distinct high-entropy bearer tokens, store only digests, restart to revoke. VISION_RATE 60/min per token, VISION_CONCURRENCY 2 per process. VISION_MODEL path to trusted JSON artifact; VISION_MODEL_SHA256 optional expected digest. Do not use untrusted model artifacts or configuration. TLS/identity federation, resource limits, encryption/backup, incident response and independent review required before exposure.

Docker / Kubernetes profiles: see docs/DEPLOYMENT.md. Single replica SQLite only; no horizontal autoscaling. GitHub Actions test/compile/build profile supplied, not run remotely. 
## Optional profiles (not locally validated)
- Install only needed approved packages from requirements-optional.txt. GPU drivers/versions and model licenses must be separately verified.
- VISION_YOLO_WEIGHTS and VISION_SAM_WEIGHTS local approved checkpoints; POST /v1/deep, segment=true for SAM. VISION_CLIP_DIR local HF CLIP model; use profile clip for gallery/search. Do not mix different CLIP artifacts within an index; delete/rebuild on change. VISION_VLM_DIR local compatible HF image-text-to-text checkpoint; engine vlm with /v1/ask, output not grounded. Validate model compatibility and ensure no automatic network fetch: HF_HUB_OFFLINE=1 and network-deny policy. Do not use untrusted weights (pickle execution risk). Baseline image decode is bounded, but external deep models may need additional resource controls.
- VISION_LANGGRAPH=1 switches deterministic seven stages to LangGraph StateGraph. Still not autonomous LLM agents; video stage intentionally not applicable in still-image workflow; /track handles sequences.
- examples/video.py samples local approved clips via FFmpeg; examples/camera.py samples an authorized OpenCV device. No always-on live stream or remote URL ingestion. CLI media must be trusted; sandbox FFmpeg/OCR for production.
- examples/train_yolo.py supports operator-run supervised fine-tuning; local approved dataset YAML and weights; no training in API.
- examples/export_onnx.py exports the shape linear classifier, not the entire pipeline, and checks inference parity with ONNX Runtime. TensorRT/Jetson optimization is a future validated hardware profile.
- examples/mcp_server.py and mcp_client.py read-only stdio tools; server uses approved API token and fixed destination. Limit agent access independently.
- examples/mlflow_log.py records benchmark and model artifact in configured MLflow environment; external registry lifecycle not included.
- PostgreSQL, Qdrant, Redis, Prometheus/Grafana, TensorRT and durable distributed workflow infrastructure are recommended production extensions, not implemented services. Current gallery uses bounded local vectors, storage and counters with SQLite. No user-facing face recognition or person identity matching.
