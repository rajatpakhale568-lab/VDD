from __future__ import annotations

import enum
from datetime import datetime

from sqlalchemy import JSON, Enum, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.base import Base


class UserRole(str, enum.Enum):
    user = "user"
    admin = "admin"


class AssessmentStatus(str, enum.Enum):
    pending = "pending"
    processing = "processing"
    completed = "completed"
    failed = "failed"


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[UserRole] = mapped_column(Enum(UserRole), default=UserRole.user)
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)
    vehicles: Mapped[list["Vehicle"]] = relationship(back_populates="user")
    assessments: Mapped[list["Assessment"]] = relationship(back_populates="user")


class Vehicle(Base):
    __tablename__ = "vehicles"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    make: Mapped[str] = mapped_column(String(80))
    model: Mapped[str] = mapped_column(String(80))
    year: Mapped[int] = mapped_column(Integer)
    fuel_type: Mapped[str | None] = mapped_column(String(40), nullable=True)
    plate_number: Mapped[str | None] = mapped_column(String(20), nullable=True)
    user: Mapped["User"] = relationship(back_populates="vehicles")
    assessments: Mapped[list["Assessment"]] = relationship(back_populates="vehicle")


class Assessment(Base):
    __tablename__ = "assessments"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    vehicle_id: Mapped[int | None] = mapped_column(ForeignKey("vehicles.id"), nullable=True, index=True)
    status: Mapped[AssessmentStatus] = mapped_column(Enum(AssessmentStatus), default=AssessmentStatus.processing)
    total_cost: Mapped[float] = mapped_column(Float, default=0.0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow, index=True)
    user: Mapped["User"] = relationship(back_populates="assessments")
    vehicle: Mapped["Vehicle | None"] = relationship(back_populates="assessments")
    images: Mapped[list["AssessmentImage"]] = relationship(back_populates="assessment", cascade="all, delete-orphan")
    cost_estimate: Mapped["CostEstimate | None"] = relationship(back_populates="assessment", uselist=False, cascade="all, delete-orphan")
    feedback: Mapped[str | None] = mapped_column(Text, nullable=True)


class AssessmentImage(Base):
    __tablename__ = "images"
    id: Mapped[int] = mapped_column(primary_key=True)
    assessment_id: Mapped[int] = mapped_column(ForeignKey("assessments.id"), index=True)
    file_url: Mapped[str] = mapped_column(String(500))
    annotated_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    uploaded_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)
    assessment: Mapped["Assessment"] = relationship(back_populates="images")
    detections: Mapped[list["Detection"]] = relationship(back_populates="image", cascade="all, delete-orphan")


class Detection(Base):
    __tablename__ = "detections"
    id: Mapped[int] = mapped_column(primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id"), index=True)
    damage_type: Mapped[str] = mapped_column(String(40))
    part_name: Mapped[str | None] = mapped_column(String(40), nullable=True)
    severity: Mapped[str | None] = mapped_column(String(20), nullable=True)
    confidence: Mapped[float] = mapped_column(Float)
    bbox: Mapped[list[float] | None] = mapped_column(JSON, nullable=True)
    area_ratio: Mapped[float] = mapped_column(Float)
    image: Mapped["AssessmentImage"] = relationship(back_populates="detections")


class CostEstimate(Base):
    __tablename__ = "cost_estimates"
    id: Mapped[int] = mapped_column(primary_key=True)
    assessment_id: Mapped[int] = mapped_column(ForeignKey("assessments.id"), unique=True, index=True)
    parts_cost: Mapped[float] = mapped_column(Float)
    labour_cost: Mapped[float] = mapped_column(Float)
    paint_cost: Mapped[float] = mapped_column(Float)
    gst: Mapped[float] = mapped_column(Float)
    total_min: Mapped[float] = mapped_column(Float)
    total_max: Mapped[float] = mapped_column(Float)
    total: Mapped[float] = mapped_column(Float)
    breakdown: Mapped[list[dict] | None] = mapped_column(JSON, nullable=True)
    assessment: Mapped["Assessment"] = relationship(back_populates="cost_estimate")


class PartsPriceCatalog(Base):
    __tablename__ = "parts_price_catalog"
    id: Mapped[int] = mapped_column(primary_key=True)
    make: Mapped[str] = mapped_column(String(80), index=True)
    model: Mapped[str] = mapped_column(String(80), index=True)
    part_name: Mapped[str] = mapped_column(String(40), index=True)
    price: Mapped[float] = mapped_column(Float)
    replace_or_repair: Mapped[str] = mapped_column(String(20))


class LabourRate(Base):
    __tablename__ = "labour_rates"
    id: Mapped[int] = mapped_column(primary_key=True)
    city_tier: Mapped[str] = mapped_column(String(20), index=True)
    part_category: Mapped[str] = mapped_column(String(40), index=True)
    rate: Mapped[float] = mapped_column(Float)


class ModelVersion(Base):
    __tablename__ = "model_versions"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(80), index=True)
    version: Mapped[str] = mapped_column(String(40))
    metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)


class AuditLog(Base):
    __tablename__ = "audit_logs"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True, index=True)
    action: Mapped[str] = mapped_column(String(80), index=True)
    audit_metadata: Mapped[dict | None] = mapped_column("metadata", JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow, index=True)

