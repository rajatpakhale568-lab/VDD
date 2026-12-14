# VDD Architecture

## System Overview

```mermaid
flowchart LR
    U[User] --> F[Next.js Frontend]
    F -->|JWT + multipart API| B[FastAPI Backend]
    B --> S[(SQLAlchemy Database)]
    B --> I[Image Storage]
    B --> D[YOLOv8 Detection]
    D --> V[Severity Rules + EfficientNet]
    V --> C[Cost Rules + LightGBM]
    C --> R[ReportLab PDF]
    R --> F
```

## Components

- **Frontend:** landing, authentication, upload, results, dashboard and admin UI.
- **Backend:** Pydantic request validation, JWT auth, SQLAlchemy persistence, assessment pipeline and PDF reports.
- **ML:** YOLOv8 detection, hybrid severity scoring and hybrid repair cost prediction.
- **Storage:** local uploads in development; replace with S3 or Cloudinary in production.

## Database ER Diagram

```mermaid
erDiagram
    USERS ||--o{ VEHICLES : owns
    USERS ||--o{ ASSESSMENTS : creates
    VEHICLES ||--o{ ASSESSMENTS : assessed
    ASSESSMENTS ||--o{ IMAGES : contains
    IMAGES ||--o{ DETECTIONS : contains
    ASSESSMENTS ||--o| COST_ESTIMATES : has

    USERS {
      int id PK
      string email UK
      string password_hash
      string role
    }
    VEHICLES {
      int id PK
      int user_id FK
      string make
      string model
      int year
    }
    ASSESSMENTS {
      int id PK
      int user_id FK
      int vehicle_id FK
      string status
      float total_cost
    }
    IMAGES {
      int id PK
      int assessment_id FK
      string file_url
    }
    DETECTIONS {
      int id PK
      int image_id FK
      string damage_type
      string part_name
      string severity
      float confidence
    }
    COST_ESTIMATES {
      int id PK
      int assessment_id FK
      float parts_cost
      float labour_cost
      float paint_cost
      float gst
      float total
    }
```
