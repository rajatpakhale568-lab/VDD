"""Create initial VDD database schema.

Revision ID: 20261211_001
Revises:
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

from backend.app.db.base import Base
from backend.app.models import models

revision: str = "20261211_001"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    Base.metadata.create_all(bind=op.get_bind())


def downgrade() -> None:
    Base.metadata.drop_all(bind=op.get_bind())
