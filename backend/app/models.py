from sqlalchemy import Column, Integer, String, Float, DateTime, Text
from datetime import datetime

from backend.app.database import Base


class AnalysisResult(Base):

    __tablename__ = "analysis_results"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    filename = Column(
        String,
        nullable=False
    )

    quality_score = Column(
        Integer,
        nullable=False
    )

    quality_label = Column(
        String,
        nullable=False
    )

    predicted_class = Column(
        String,
        nullable=False
    )

    confidence = Column(
        Float,
        nullable=False
    )

    issues = Column(
        Text,
        nullable=True
    )

    image_statistics = Column(
        Text,
        nullable=True
    )

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )