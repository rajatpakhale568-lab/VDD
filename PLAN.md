# VDD — AI Vehicle Damage Detection & Repair Cost Estimation

> This file is the single source of truth for the project. AI agents (Copilot / Claude / Cursor) must read it fully before writing any code, and must follow the rules in Section 1.

---

## 1. Rules for the AI Agent

1. Work **one phase at a time**. Do not start the next phase until I confirm.
2. Write clean, modular, production-quality code with type hints and comments.
3. Never hardcode secrets. Use `.env` + `.env.example`.
4. Give exact commands to run after each step (install, run, test).
5. After finishing a phase, update the checklist in Section 12 (`[ ]` -> `[x]`).
6. If something is unclear, ask **one** short question, then proceed with a sensible default.
7. Keep folder structure exactly as in Section 5.
8. Add basic tests for every module you create.

---

## 2. Project Overview

**Goal:** A professional web app where a user uploads photos of a damaged vehicle and gets:

1. Detected damages (type + location/part) with bounding boxes / masks
2. Severity (minor / moderate / severe)
3. Repair cost estimate in INR (with min-max range and breakdown)
4. A downloadable PDF report

**Target users:** Vehicle owners, insurance agents, garages, admins.

**Success criteria**
- Detection mAP@50 >= 0.70 on the test set
- Severity classifier weighted F1 >= 0.80
- Cost estimate MAPE <= 20% on the synthetic/validation set
- End-to-end response time < 5 seconds for a single image
- Modern, responsive UI with light/dark mode

---

## 3. Tech Stack

| Layer | Technology |
|---|---|
| Damage detection | YOLOv8 (Ultralytics), PyTorch |
| Severity classification | EfficientNet-B0 / ResNet50 (transfer learning) + rule-based features |
| Cost estimation | XGBoost / LightGBM + rule-based parts price table |
| Explainability | Grad-CAM, SHAP |
| Backend | FastAPI, Pydantic v2, SQLAlchemy, Alembic |
| Database | PostgreSQL (SQLite for early dev) |
| Storage | Local `uploads/` in dev; S3 / Cloudinary in prod |
| Frontend | Next.js 14 (App Router), TypeScript, Tailwind CSS, shadcn/ui, Framer Motion, Recharts |
| Auth | JWT (access + refresh) |
| PDF reports | ReportLab or WeasyPrint |
| DevOps | Docker, docker-compose, GitHub Actions |

---

## 4. Core Features

### MVP
- [ ] Multi-image upload (drag & drop, preview)
- [ ] Damage detection with bounding boxes
- [ ] Severity estimation
- [ ] Repair cost estimate (INR) with breakdown
- [ ] PDF report download

### Phase 2
- [ ] User authentication (register / login)
- [ ] Vehicle details form (make, model, year, fuel type)
- [ ] Assessment history dashboard with filters
- [ ] Admin panel (users, parts price editor, model stats)

### Advanced
- [ ] Damage segmentation with area percentage
- [ ] Number plate OCR
- [ ] Duplicate / fraud image detection
- [ ] Grad-CAM explainability view
- [ ] Hindi / English language toggle
- [ ] User feedback loop ("Was this estimate accurate?")

---

## 5. Folder Structure

```
VDD/
├── PLAN.md
├── README.md
├── docker-compose.yml
├── .env.example
├── .gitignore
│
├── ml/
│   ├── data/
│   │   ├── raw/
│   │   ├── processed/
│   │   └── data.yaml
│   ├── notebooks/
│   │   └── 01_eda.ipynb
│   ├── src/
│   │   ├── dataset/        # download, convert, split, augment
│   │   ├── detection/      # train.py, evaluate.py, infer.py, export_onnx.py
│   │   ├── severity/       # dataset.py, train.py, gradcam.py, rules.py
│   │   └── cost/           # synth_data.py, features.py, train.py, predict.py
│   ├── models/             # saved weights (gitignored)
│   ├── configs/
│   └── requirements.txt
│
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── core/           # config, security, logging
│   │   ├── db/             # session, base, seed
│   │   ├── models/         # SQLAlchemy models
│   │   ├── schemas/        # Pydantic schemas
│   │   ├── routers/        # auth, assessments, admin, health
│   │   ├── services/       # inference, cost, report, storage
│   │   └── utils/
│   ├── alembic/
│   ├── tests/
│   ├── Dockerfile
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── app/            # pages (landing, login, upload, results, dashboard, admin)
│   │   ├── components/     # ui, layout, charts, upload, results
│   │   ├── lib/            # api client, utils, validators
│   │   └── hooks/
│   ├── public/
│   ├── Dockerfile
│   └── package.json
│
└── docs/
    ├── architecture.md
    ├── api.md
    ├── dataset.md
    └── report/
```

---

## 6. Data & Classes

### Damage classes (detection)
`scratch`, `dent`, `crack`, `glass_shatter`, `lamp_broken`, `tire_flat`

### Part classes (optional second model / mapping)
`bumper`, `hood`, `door`, `fender`, `windshield`, `headlight`, `taillight`, `mirror`, `wheel`, `roof`, `trunk`

### Severity classes
`minor`, `moderate`, `severe`

### Datasets to evaluate
- CarDD (Car Damage Detection)
- Kaggle car damage datasets
- Roboflow Universe vehicle damage datasets
- Check **license** of each dataset before use and record it in `docs/dataset.md`

### Data pipeline tasks
- [ ] Download and organize datasets
- [ ] Convert annotations (COCO / VOC -> YOLO format)
- [ ] Remove duplicates and corrupt images
- [ ] Split 70 / 20 / 10 (train / val / test), stratified
- [ ] Generate `data.yaml`
- [ ] EDA notebook (class distribution, image sizes, bbox stats)
- [ ] Augmentation with Albumentations (brightness, blur, rain, rotation, mosaic)
- [ ] Handle class imbalance (class weights / oversampling)

---

## 7. ML Pipeline

### 7.1 Damage Detection (YOLOv8)
- Start from `yolov8s` or `yolov8m` pretrained weights (segmentation variant for mask area)
- Image size 640, early stopping, cosine LR schedule
- Train on Colab / Kaggle GPU; track with Weights & Biases or TensorBoard
- Evaluate: mAP@50, mAP@50-95, precision, recall, F1, confusion matrix, per-class AP
- Export best model to ONNX
- Inference output (JSON):

```json
{
  "detections": [
    {
      "damage_type": "dent",
      "part": "door",
      "confidence": 0.91,
      "bbox": [x1, y1, x2, y2],
      "area_ratio": 0.12
    }
  ]
}
```

### 7.2 Severity Estimation
- **Approach A (rules):** area ratio, damage type weight, number of damages, confidence
- **Approach B (DL):** EfficientNet-B0 on cropped damage regions (3 classes)
- Final function: `get_severity(damage_crop, damage_type, area_ratio) -> (label, confidence)`
- Metrics: accuracy, weighted F1, confusion matrix; Grad-CAM for explainability

### 7.3 Repair Cost Estimation (INR)
- Hybrid: rule-based parts + labour + paint table, plus ML regressor (XGBoost / LightGBM)
- Features: make, model, year, part, damage type, severity, area ratio, city tier
- No perfect public dataset exists -> build a **synthetic data generator** with realistic pricing, noise, and documented assumptions; later replace with real garage / insurance data
- Output breakdown: parts cost, labour cost, paint cost, GST (18%), total, min-max range
- Repair vs replace decision logic
- Tuning with Optuna; metrics MAE, RMSE, R2, MAPE; SHAP for feature importance
- Save with joblib; expose `predict_cost(...)`

---

## 8. Database Design (PostgreSQL)

| Table | Key columns |
|---|---|
| `users` | id, name, email, password_hash, role, created_at |
| `vehicles` | id, user_id, make, model, year, fuel_type, plate_number |
| `assessments` | id, user_id, vehicle_id, status, total_cost, created_at |
| `images` | id, assessment_id, file_url, annotated_url, uploaded_at |
| `detections` | id, image_id, damage_type, part_name, severity, confidence, bbox, area_ratio |
| `cost_estimates` | id, assessment_id, parts_cost, labour_cost, paint_cost, gst, total_min, total_max |
| `parts_price_catalog` | id, make, model, part_name, price, replace_or_repair |
| `labour_rates` | id, city_tier, part_category, rate |
| `model_versions` | id, name, version, metrics, created_at |
| `audit_logs` | id, user_id, action, metadata, created_at |

Deliverables: ER diagram (Mermaid), SQLAlchemy models, Alembic migrations, seed script, indexes on foreign keys and `created_at`.

---

## 9. Backend API (FastAPI)

| Method | Endpoint | Description |
|---|---|---|
| POST | `/auth/register` | Create account |
| POST | `/auth/login` | JWT login |
| POST | `/assessments` | Upload images + vehicle info, run pipeline |
| GET | `/assessments` | List current user's assessments |
| GET | `/assessments/{id}` | Detail with detections and cost |
| GET | `/assessments/{id}/report` | Download PDF |
| POST | `/assessments/{id}/feedback` | Accuracy feedback |
| GET | `/admin/stats` | Admin statistics |
| GET | `/health` | Health check |

Requirements: Pydantic v2 validation, models loaded once at startup, image validation (type, size < 10 MB), CORS, rate limiting, logging, global error handler, pytest tests, Dockerfile.

---

## 10. Frontend (Next.js)

**Design:** modern insurtech look, deep blue `#1E40AF` primary, emerald accent, neutral grays, Inter font, glassmorphism cards, subtle gradients, smooth Framer Motion animations, light/dark mode, mobile first, WCAG accessible.

**Pages**
1. **Landing:** hero + CTA, "How it works" (3 steps), features grid, demo preview, stats counters, testimonials, FAQ, footer
2. **Login / Register:** react-hook-form + zod validation
3. **Upload:** drag & drop, multi-image preview, vehicle form, progress bar, mobile camera capture
4. **Results:** image with bounding box / mask overlay toggle, damage list with severity badges, cost breakdown card, donut chart, min-max range, PDF download
5. **Dashboard:** history table with search / filters, cost trend and damage distribution charts
6. **Admin:** users, model performance, parts price editor

**Common:** skeleton loaders, toasts, empty states, error pages, React Query + axios API client.

---

## 11. Testing, Deployment & Docs

**Testing**
- ML: preprocessing tests, inference format tests, robustness checks (night, rain, blur, angles)
- Backend: pytest + httpx, Locust load test
- Frontend: Jest + React Testing Library, Playwright E2E

**Deployment**
- Docker for frontend, backend, ML service; `docker-compose` for local full stack
- GitHub Actions CI (lint, test, build)
- Cheap option: Vercel + Render/Railway + Supabase; scalable option: AWS (ECS + S3 + RDS)
- Monitoring: Sentry, Prometheus / Grafana

**Documentation**
- README with badges, screenshots, architecture diagram, setup steps
- Project report (abstract, literature review, methodology, results, future scope)
- 12-slide presentation outline, viva questions, resume bullet points

---

## 12. Roadmap & Checklist

| Phase | Goal | Status |
|---|---|---|
| 0 | Project setup (repo, folders, env, git) | [x] |
| 1 | Dataset collection, cleaning, EDA | [x] |
| 2 | Train and evaluate YOLOv8 detection model | [x] |
| 3 | Severity module (rules + classifier) | [x] |
| 4 | Cost estimation (synthetic data + model) | [x] |
| 5 | Database schema, models, migrations, seed | [x] |
| 6 | FastAPI backend with inference pipeline | [x] |
| 7 | PDF report generation | [x] |
| 8 | Frontend (landing, upload, results) | [x] |
| 9 | Auth, dashboard, admin panel | [x] |
| 10 | Testing and bug fixing | [x] |
| 11 | Docker, CI/CD, deployment | [x] |
| 12 | Documentation, report, PPT | [x] |

---

## 13. How to Use This Plan with Copilot (Agent mode)

Start each session with a prompt like:

```
Read PLAN.md fully. Implement Phase 0 only: create the folder structure from
Section 5, .gitignore, .env.example, and a basic README. Then stop and wait.
```

Next phases:

```
Read PLAN.md. Implement Phase 1 (dataset pipeline in ml/src/dataset). Give run
commands. Update the checklist when done.
```

If you hit an error, paste the full error message and ask: *"Fix this and explain the root cause."*

---

## 14. Notes & Assumptions

- Currency is INR; GST is 18%.
- Cost values are **estimates**, not official insurance quotes; show a disclaimer in the UI and PDF.
- Replace synthetic pricing with real garage quotes (3-4 local garages) as soon as possible.
- Always record dataset licenses and model versions.
