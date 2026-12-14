from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")


@lru_cache(maxsize=1)
def get_settings() -> dict[str, object]:
    return {
        "app_name": os.getenv("APP_NAME", "VDD"),
        "app_env": os.getenv("APP_ENV", "development"),
        "debug": os.getenv("DEBUG", "true").lower() == "true",
        "database_url": os.getenv("DATABASE_URL", f"sqlite:///{PROJECT_ROOT / 'vdd_dev.db'}"),
        "jwt_secret": os.getenv("JWT_SECRET_KEY", "change-me-to-a-long-random-secret"),
        "jwt_algorithm": os.getenv("JWT_ALGORITHM", "HS256"),
        "access_minutes": int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30")),
        "refresh_days": int(os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "7")),
        "cors_origins": list(dict.fromkeys(
            value.strip()
            for value in os.getenv(
                "CORS_ORIGINS",
                "http://localhost:3000,http://127.0.0.1:3000",
            ).split(",")
            if value.strip()
        )),
        "upload_dir": Path(os.getenv("UPLOAD_DIR", str(PROJECT_ROOT / "uploads"))),
        "max_upload_mb": int(os.getenv("MAX_UPLOAD_SIZE_MB", "10")),
        "yolo_weights": PROJECT_ROOT / os.getenv("YOLO_MODEL_PATH", "ml/models/yolov8_damage.onnx").replace("\\", "/"),
        "severity_weights": PROJECT_ROOT / os.getenv("SEVERITY_MODEL_PATH", "ml/models/severity_efficientnet.pth").replace("\\", "/"),
        "cost_model": PROJECT_ROOT / os.getenv("COST_MODEL_PATH", "ml/models/cost_model.joblib").replace("\\", "/"),
        "conf_threshold": float(os.getenv("DETECTION_CONF_THRESHOLD", "0.25")),
        "device": os.getenv("INFERENCE_DEVICE", "cpu"),
    }

