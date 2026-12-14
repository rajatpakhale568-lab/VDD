from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import UploadFile

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}


async def save_upload(file: UploadFile, upload_dir: Path, max_bytes: int) -> tuple[Path, str]:
    if file.content_type not in ALLOWED_TYPES:
        raise ValueError("Only JPEG, PNG and WebP images are supported")
    suffix = Path(file.filename or "upload.jpg").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise ValueError("Invalid image extension")
    upload_dir.mkdir(parents=True, exist_ok=True)
    destination = upload_dir / f"{uuid.uuid4().hex}{suffix}"
    written = 0
    with destination.open("wb") as output:
        while chunk := await file.read(1024 * 1024):
            written += len(chunk)
            if written > max_bytes:
                destination.unlink(missing_ok=True)
                raise ValueError(f"Image exceeds {max_bytes // (1024 * 1024)} MB")
            output.write(chunk)
    return destination, file.content_type
