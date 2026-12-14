from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.app.db.session import get_db
from backend.app.models.models import Assessment, ModelVersion, PartsPriceCatalog, User, UserRole
from backend.app.routers.auth import get_current_user

router = APIRouter(prefix="/admin", tags=["admin"])


class PartUpdateRequest(BaseModel):
    price: float | None = Field(default=None, gt=0)
    replace_or_repair: str | None = Field(default=None, pattern="^(repair|replace)$")


def require_admin(user: User = Depends(get_current_user)) -> User:
    if user.role != UserRole.admin:
        raise HTTPException(status_code=403, detail="Admin privileges required")
    return user


@router.get("/stats")
def stats(db: Session = Depends(get_db), _admin: User = Depends(require_admin)) -> dict:
    return {
        "users": db.query(func.count(User.id)).scalar() or 0,
        "assessments": db.query(func.count(Assessment.id)).scalar() or 0,
        "total_estimated_cost": db.query(func.coalesce(func.sum(Assessment.total_cost), 0)).scalar() or 0,
        "parts_catalog": db.query(func.count(PartsPriceCatalog.id)).scalar() or 0,
        "model_versions": db.query(func.count(ModelVersion.id)).scalar() or 0,
    }


@router.get("/parts")
def list_parts(db: Session = Depends(get_db), _admin: User = Depends(require_admin)) -> list[dict]:
    rows = db.query(PartsPriceCatalog).order_by(PartsPriceCatalog.id.asc()).all()
    return [
        {
            "id": row.id,
            "make": row.make,
            "model": row.model,
            "part_name": row.part_name,
            "price": row.price,
            "replace_or_repair": row.replace_or_repair,
        }
        for row in rows
    ]


@router.patch("/parts/{part_id}")
def update_part(
    part_id: int,
    payload: PartUpdateRequest,
    db: Session = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> dict:
    part = db.query(PartsPriceCatalog).filter(PartsPriceCatalog.id == part_id).first()
    if part is None:
        raise HTTPException(status_code=404, detail="Part catalog item not found")
    if payload.price is not None:
        part.price = float(payload.price)
    if payload.replace_or_repair is not None:
        part.replace_or_repair = payload.replace_or_repair
    db.commit()
    db.refresh(part)
    return {
        "id": part.id,
        "make": part.make,
        "model": part.model,
        "part_name": part.part_name,
        "price": part.price,
        "replace_or_repair": part.replace_or_repair,
    }
