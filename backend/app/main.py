from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.core.config import get_settings
from backend.app.db.session import Base, engine
from backend.app.db.seed import seed_database
from backend.app.models import models
from backend.app.db.session import SessionLocal
from backend.app.routers.admin import router as admin_router
from backend.app.routers.assessments import router as assessments_router
from backend.app.routers.auth import router as auth_router
from backend.app.routers.health import router as health_router

settings = get_settings()
app = FastAPI(title=str(settings["app_name"]), version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings["cors_origins"]),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(HTTPException)
async def http_error_handler(request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.on_event("startup")
def startup() -> None:
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed_database(db)
    finally:
        db.close()


app.include_router(health_router)
app.include_router(auth_router)
app.include_router(assessments_router)
app.include_router(admin_router)
