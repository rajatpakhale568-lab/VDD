from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, EmailStr, Field


class RegisterRequest(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class UserResponse(BaseModel):
    id: int
    name: str
    email: str
    role: str

    model_config = {"from_attributes": True}


class VehicleRequest(BaseModel):
    make: str = Field(default="maruti", max_length=80)
    model: str = Field(default="swift", max_length=80)
    year: int = Field(default=2022, ge=1900, le=2100)
    fuel_type: str | None = None
    plate_number: str | None = None


class DetectionResponse(BaseModel):
    damage_type: str
    part: str | None = None
    severity: str | None = None
    confidence: float
    bbox: list[float] | None = None
    area_ratio: float


class CostItemResponse(BaseModel):
    part: str
    damage_type: str
    severity: str
    area_ratio: float
    decision: str
    parts: float
    labour: float
    paint: float
    gst: float
    total: float
    total_min: float
    total_max: float


class CostResponse(BaseModel):
    currency: str = "INR"
    vehicle: dict[str, Any]
    city_tier: str
    decision: str
    parts_cost: float
    labour_cost: float
    paint_cost: float
    gst: float
    total: float
    total_min: float
    total_max: float
    breakdown: list[CostItemResponse]
    disclaimer: str
    model_used: str


class AssessmentResponse(BaseModel):
    id: int
    status: str
    vehicle: dict[str, Any] | None
    detections: list[DetectionResponse]
    cost: CostResponse | None
    images: list[str]
    created_at: datetime

