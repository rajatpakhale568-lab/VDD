from sqlalchemy.orm import Session

from backend.app.core.security import hash_password
from backend.app.models.models import LabourRate, PartsPriceCatalog, User, UserRole


def seed_database(db: Session) -> None:
    demo_users = [
        ("Demo Admin", "admin@example.com", "Admin123!", UserRole.admin),
        ("Demo User", "demo@example.com", "Demo123!", UserRole.user),
    ]
    for name, email, password, role in demo_users:
        existing = db.query(User).filter(User.email == email).first()
        if existing is None:
            db.add(User(name=name, email=email, password_hash=hash_password(password), role=role))
    if db.query(PartsPriceCatalog).count() == 0:
        for part in ("bumper", "hood", "door", "fender", "windshield", "headlight", "taillight", "mirror", "wheel", "roof", "trunk"):
            db.add(PartsPriceCatalog(make="generic", model="all", part_name=part, price=5000.0, replace_or_repair="repair"))
    if db.query(LabourRate).count() == 0:
        for tier in ("tier_1", "tier_2", "tier_3"):
            for category in ("panel", "glass", "electrical", "wheel"):
                db.add(LabourRate(city_tier=tier, part_category=category, rate=1200.0))
    db.commit()

