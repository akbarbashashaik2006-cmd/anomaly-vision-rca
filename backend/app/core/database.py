"""SQLAlchemy models. Works on SQLite (default) and PostgreSQL (set DATABASE_URL)."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
from sqlalchemy import (JSON, Boolean, DateTime, Float, Integer, LargeBinary, String,
                        Text, create_engine)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.types import TypeDecorator

from .config import settings

settings.ensure_dirs()
_connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=_connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class UTCDateTime(TypeDecorator):
    """Timestamps are stored in UTC. SQLite keeps no time zone, so rows came back as plain "06:17" and the
    browser showed that as local time (hours off). Store UTC, and hand values back marked as UTC."""
    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is not None and value.tzinfo is not None:
            value = value.astimezone(timezone.utc)
        return value

    def process_result_value(self, value, dialect):
        if value is not None and value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value


class Base(DeclarativeBase):
    pass


class Inspection(Base):
    """One analysed image: detection result, agent outputs and the report."""
    __tablename__ = "inspections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, index=True)
    source: Mapped[str] = mapped_column(String(16), default="upload", index=True)  # upload | seed
    filename: Mapped[str] = mapped_column(String(255))
    category: Mapped[str] = mapped_column(String(64), index=True)
    category_confidence: Mapped[float] = mapped_column(Float, default=1.0)

    # Detection
    anomaly_score: Mapped[float] = mapped_column(Float)
    is_anomalous: Mapped[bool] = mapped_column(Boolean, index=True)
    severity: Mapped[str] = mapped_column(String(16), default="none", index=True)
    defect_area_pct: Mapped[float] = mapped_column(Float, default=0.0)

    # Classification
    defect_type: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    defect_family: Mapped[str | None] = mapped_column(String(64), nullable=True)
    defect_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    true_label: Mapped[str | None] = mapped_column(String(64), nullable=True)  # known / confirmed label

    # Root cause
    root_cause: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    root_cause_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    confirmed: Mapped[bool] = mapped_column(Boolean, default=False)

    # Context metadata
    machine_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    production_line: Mapped[str | None] = mapped_column(String(64), nullable=True)
    shift: Mapped[str | None] = mapped_column(String(16), nullable=True)
    operator: Mapped[str | None] = mapped_column(String(64), nullable=True)
    temperature_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    humidity_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    hours_since_maintenance: Mapped[float | None] = mapped_column(Float, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Artefacts
    image_url: Mapped[str] = mapped_column(String(255))
    heatmap_url: Mapped[str] = mapped_column(String(255))
    overlay_url: Mapped[str] = mapped_column(String(255))
    heat_rgba_url: Mapped[str] = mapped_column(String(255))
    report_url: Mapped[str | None] = mapped_column(String(255), nullable=True)
    embedding: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    processing_ms: Mapped[float] = mapped_column(Float, default=0.0)
    result: Mapped[dict] = mapped_column(JSON, default=dict)  # full agent output

    def embedding_array(self) -> np.ndarray | None:
        return None if self.embedding is None else np.frombuffer(self.embedding, np.float32)

    def summary(self) -> dict:
        return {
            "id": self.id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "source": self.source,
            "filename": self.filename,
            "category": self.category,
            "anomaly_score": round(self.anomaly_score, 4),
            "is_anomalous": self.is_anomalous,
            "severity": self.severity,
            "defect_area_pct": round(self.defect_area_pct, 3),
            "defect_type": self.defect_type,
            "defect_family": self.defect_family,
            "defect_confidence": self.defect_confidence,
            "true_label": self.true_label,
            "root_cause": self.root_cause,
            "root_cause_confidence": self.root_cause_confidence,
            "confirmed": self.confirmed,
            "machine_id": self.machine_id,
            "production_line": self.production_line,
            "shift": self.shift,
            "image_url": self.image_url,
            "overlay_url": self.overlay_url,
            "report_url": self.report_url,
        }


def init_db() -> None:
    Base.metadata.create_all(engine)
