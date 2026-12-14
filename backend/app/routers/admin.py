from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.app.db.session import get_db
from backend.app.models.models import Assessment, ModelVersion, PartsPriceCatalog, User, UserRole
from backend.app.routers.auth import get_current_user

router = APIRouter(prefix="/admin", tags=["admin"])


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
