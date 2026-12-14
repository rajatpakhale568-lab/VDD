# VDD — Remaining Work Plan (`remeningplan.md`)

> Tracks every remaining task required to take VDD from ~85% code completion to a 100% end-to-end production-ready system, and records pushes to `https://github.com/rajatpakhale568-lab/VDD.git`.

---

## Status Overview

- **Completed earlier:** Phase 0–4 ML pipelines, FastAPI core API + SQLite + ReportLab PDF, Next.js 14 pages, Docs, GitHub Actions CI, and removal of Docker setup.
- **Remaining focus:**
  1. **Phase R1 — Backend & Multi-Image/Admin API Completion**
  2. **Phase R2 — Frontend Results, Bounding Boxes, PDF Download, Dashboard & Admin UI**
  3. **Phase R3 — Full GPU Model Training (YOLOv8 Detection + EfficientNet-B0 Severity)**
  4. **Phase R4 — Final E2E Verification & GitHub Push**

---

## Phase R1 — Backend API & Storage Polish

- [x] Store web-accessible image paths (`/uploads/<filename>`) in `AssessmentImage.file_url` so the Next.js frontend can render uploaded photos directly via FastAPI `StaticFiles(/uploads)`.
- [x] Improve `GET /assessments/{id}` / `_serialize_assessment` to include `cost.decision`, `cost.city_tier`, `feedback`, and image-linked detections (`image_index`).
- [x] Add `GET /admin/parts` and `PATCH /admin/parts/{part_id}` in `backend/app/routers/admin.py` for live parts price catalog management.
- [x] Add pytest coverage in `backend/tests/test_backend.py` for `/uploads` URL generation, assessment detail retrieval, PDF download endpoint, feedback submission, and admin parts editor.

---

## Phase R2 — Frontend Results, Dashboard & Admin Completion

- [x] **Results Page (`/results`):**
  - Load assessment by `?id=` query param via `GET /assessments/{id}` (so page reloads and `/dashboard` links work seamlessly without relying only on `sessionStorage`).
  - Render uploaded vehicle image(s) with an interactive **Bounding Box Overlay Toggle** (drawing scaled boxes + labels for `damage_type`, `severity`, and `confidence`).
  - Replace `window.print()` with a real **Download PDF Report** button calling `GET /assessments/{id}/report` with JWT auth headers (plus keep print option).
  - Add **User Feedback Widget** (`POST /assessments/{id}/feedback` — "Was this estimate accurate?").
- [x] **Dashboard Page (`/dashboard`):**
  - Add search/status filter and clickable **View Results** link (`/results?id=<id>`) on every assessment row.
- [x] **Admin Page (`/admin`):**
  - Display and allow inline price / `replace_or_repair` editing for `parts_price_catalog` via `/admin/parts`.
- [x] Verify clean production build (`npm run build --prefix frontend`).

---

## Phase R3 — Full GPU Model Training (Colab / Kaggle GPU)

> Local machine has no CUDA GPU (`CUDA: False`) and `ml/data/processed/` contains `7,458` train / `2,131` val / `1,065` test images, so full training requires a GPU runtime.

- [ ] Run `ml/notebooks/02_train_colab.ipynb` on Colab/Kaggle GPU (100 epochs, `yolov8s.pt`, `imgsz=640`) until `mAP@50 >= 0.70`, then export ONNX and place `yolov8_damage_best.pt` + `yolov8_damage.onnx` in `ml/models/`.
- [ ] Run `ml/notebooks/03_severity_colab.ipynb` (`make_crops.py` -> `review_labels.py` -> `train.py` -> `evaluate.py` -> `gradcam.py`) until weighted `F1 >= 0.80`, then place `severity_best.pt` in `ml/models/`.
- [ ] Update `.env` (`YOLO_MODEL_PATH`, `SEVERITY_MODEL_PATH`) and verify live end-to-end prediction on a real vehicle photo.

---

## Phase R4 — Final Verification & GitHub Push

- [x] Run full backend + ML test suite (`pytest backend/tests ml/tests -v`).
- [x] Run Next.js production build (`npm run build --prefix frontend`).
- [ ] Commit cleanly (without committing `.env`, `vdd_dev.db`, `uploads/`, or raw/large datasets) and push to `https://github.com/rajatpakhale568-lab/VDD.git` (`master`).
