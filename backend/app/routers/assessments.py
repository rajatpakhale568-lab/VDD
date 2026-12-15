from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile, File
from fastapi.responses import Response
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.db.session import get_db
from backend.app.models.models import Assessment, AssessmentImage, AssessmentStatus, CostEstimate, Detection, User, Vehicle
from backend.app.routers.auth import get_current_user
from backend.app.services.inference import run_pipeline
from backend.app.services.report import generate_assessment_pdf
from backend.app.services.storage import save_upload

router = APIRouter(prefix="/assessments", tags=["assessments"])


def _public_image_url(raw_url: str) -> str:
    if raw_url.startswith("/uploads/") or raw_url.startswith("http"):
        return raw_url
    return f"/uploads/{Path(raw_url).name}"


def _serialize_assessment(db: Session, assessment: Assessment) -> dict:
    detections = [
        {
            "damage_type": item.damage_type,
            "part": item.part_name,
            "severity": item.severity,
            "confidence": item.confidence,
            "bbox": item.bbox,
            "area_ratio": item.area_ratio,
            "image_index": img_idx,
        }
        for img_idx, image in enumerate(assessment.images)
        for item in image.detections
    ]
    cost = assessment.cost_estimate
    cost_payload = None
    if cost is not None:
        breakdown = cost.breakdown or []
        decisions = {str(item.get("decision")) for item in breakdown if item.get("decision")}
        if decisions == {"replace"}:
            overall_decision = "replace"
        elif decisions == {"repair"}:
            overall_decision = "repair"
        elif not decisions:
            overall_decision = "none"
        else:
            overall_decision = "mixed"
        pipeline_status = "ready"
        warnings: list[str] = []
        if assessment.error_message:
            if assessment.error_message.startswith("pipeline_status="):
                marker, _, message = assessment.error_message.partition(": ")
                pipeline_status = marker.removeprefix("pipeline_status=")
                warnings = [message] if message else []
            else:
                pipeline_status = "unavailable"
                warnings = [assessment.error_message]
        cost_payload = {
            "currency": "INR",
            "vehicle": {
                "make": assessment.vehicle.make if assessment.vehicle else "maruti",
                "model": assessment.vehicle.model if assessment.vehicle else "swift",
                "year": assessment.vehicle.year if assessment.vehicle else 2022,
            },
            "city_tier": "tier_1",
            "decision": overall_decision,
            "parts_cost": cost.parts_cost,
            "labour_cost": cost.labour_cost,
            "paint_cost": cost.paint_cost,
            "gst": cost.gst,
            "total": cost.total,
            "total_min": cost.total_min,
            "total_max": cost.total_max,
            "breakdown": breakdown,
            "model_used": "pipeline",
            "disclaimer": "Estimated cost in INR (18% GST included). Not an official insurance quote.",
            "pipeline_status": pipeline_status,
            "warnings": warnings,
        }
    return {
        "id": assessment.id,
        "status": assessment.status.value,
        "vehicle": {
            "make": assessment.vehicle.make,
            "model": assessment.vehicle.model,
            "year": assessment.vehicle.year,
            "fuel_type": assessment.vehicle.fuel_type,
            "plate_number": assessment.vehicle.plate_number,
        } if assessment.vehicle else None,
        "detections": detections,
        "cost": cost_payload,
        "images": [_public_image_url(image.file_url) for image in assessment.images],
        "feedback": assessment.feedback,
        "created_at": assessment.created_at,
    }


@router.post("", status_code=201)
async def create_assessment(
    files: list[UploadFile] = File(...),
    make: str = Form("maruti"),
    model: str = Form("swift"),
    year: int = Form(2022),
    fuel_type: str | None = Form(None),
    plate_number: str | None = Form(None),
    city_tier: str = Form("tier_1"),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="At least one image is required")
    settings = get_settings()
    vehicle = Vehicle(user_id=user.id, make=make.strip() or "maruti", model=model.strip() or "swift", year=year, fuel_type=fuel_type, plate_number=plate_number)
    assessment = Assessment(user_id=user.id, vehicle=vehicle, status=AssessmentStatus.processing)
    db.add_all([vehicle, assessment])
    db.flush()

    image_paths = []
    try:
        for uploaded in files:
            path, _ = await save_upload(uploaded, settings["upload_dir"], int(settings["max_upload_mb"]) * 1024 * 1024)
            image_paths.append(path)
            db.add(AssessmentImage(assessment_id=assessment.id, file_url=f"/uploads/{path.name}"))
        db.flush()

        detections, cost = run_pipeline(
            image_paths=image_paths,
            vehicle_info={"make": vehicle.make, "model": vehicle.model, "year": vehicle.year},
            city_tier=city_tier,
            conf_threshold=float(settings["conf_threshold"]),
        )
        if cost.get("pipeline_status") in {"unavailable", "error", "fallback", "partial"} and cost.get("warnings"):
            assessment.error_message = (
                f"pipeline_status={cost['pipeline_status']}: "
                + " ".join(str(warning) for warning in cost["warnings"])
            )

        for image, item_list in zip(
            db.query(AssessmentImage).filter(AssessmentImage.assessment_id == assessment.id).all(),
            _split_detections_by_image(detections, len(image_paths)),
        ):
            for item in item_list:
                db.add(Detection(
                    image_id=image.id,
                    damage_type=item["damage_type"],
                    part_name=item.get("part"),
                    severity=item.get("severity"),
                    confidence=float(item["confidence"]),
                    bbox=item.get("bbox"),
                    area_ratio=float(item["area_ratio"]),
                ))
        db.add(CostEstimate(
            assessment_id=assessment.id,
            parts_cost=cost["parts_cost"],
            labour_cost=cost["labour_cost"],
            paint_cost=cost["paint_cost"],
            gst=cost["gst"],
            total=cost["total"],
            total_min=cost["total_min"],
            total_max=cost["total_max"],
            breakdown=cost["breakdown"],
        ))
        assessment.status = AssessmentStatus.completed
        assessment.total_cost = cost["total"]
        db.commit()
        db.refresh(assessment)
        return _serialize_assessment(db, assessment)
    except Exception as exc:
        assessment.status = AssessmentStatus.failed
        assessment.error_message = str(exc)
        db.commit()
        raise HTTPException(status_code=422, detail=str(exc))


def _split_detections_by_image(detections: list[dict], image_count: int) -> list[list[dict]]:
    if image_count == 0:
        return []
    result: list[list[dict]] = [[] for _ in range(image_count)]
    for index, detection in enumerate(detections):
        raw_idx = detection.get("image_index")
        target_idx = int(raw_idx) if isinstance(raw_idx, int) and 0 <= raw_idx < image_count else (index % image_count)
        result[target_idx].append(detection)
    return result


@router.get("")
def list_assessments(db: Session = Depends(get_db), user: User = Depends(get_current_user)) -> list[dict]:
    assessments = db.query(Assessment).filter(Assessment.user_id == user.id).order_by(Assessment.created_at.desc()).all()
    return [_serialize_assessment(db, item) for item in assessments]


@router.get("/{assessment_id}")
def get_assessment(assessment_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)) -> dict:
    assessment = db.query(Assessment).filter(Assessment.id == assessment_id, Assessment.user_id == user.id).first()
    if assessment is None:
        raise HTTPException(status_code=404, detail="Assessment not found")
    return _serialize_assessment(db, assessment)


@router.get("/{assessment_id}/report")
def download_report(assessment_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)) -> Response:
    assessment = db.query(Assessment).filter(Assessment.id == assessment_id, Assessment.user_id == user.id).first()
    if assessment is None:
        raise HTTPException(status_code=404, detail="Assessment not found")
    if assessment.cost_estimate is None:
        raise HTTPException(status_code=409, detail="Assessment is not ready")
    payload = _serialize_assessment(db, assessment)
    pdf = generate_assessment_pdf(assessment.id, payload["vehicle"] or {}, payload["detections"], payload["cost"])
    return Response(content=pdf, media_type="application/pdf", headers={"Content-Disposition": f"attachment; filename=vdd-assessment-{assessment.id}.pdf"})


@router.post("/{assessment_id}/feedback")
def submit_feedback(assessment_id: int, accurate: bool = Form(...), comment: str | None = Form(None), db: Session = Depends(get_db), user: User = Depends(get_current_user)) -> dict:
    assessment = db.query(Assessment).filter(Assessment.id == assessment_id, Assessment.user_id == user.id).first()
    if assessment is None:
        raise HTTPException(status_code=404, detail="Assessment not found")
    assessment.feedback = f"{'accurate' if accurate else 'inaccurate'}: {comment or ''}".strip()
    db.commit()
    return {"id": assessment.id, "feedback": assessment.feedback}
