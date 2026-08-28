from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from sqlalchemy.orm import Session
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import json

from backend.app.database import engine, get_db
from backend.app.models import Base, AnalysisResult

from backend.app.services.image_features import (
    extract_features_from_image
)

from backend.app.services.predictor import (
    predict_quality
)

from backend.app.services.quality_score import (
    calculate_quality_score
)


# ============================================================
# DATABASE
# ============================================================

Base.metadata.create_all(bind=engine)


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="VisionGuard AI",
    description="AI-powered image quality and defect detection API",
    version="1.0.0"
)


# ============================================================
# FRONTEND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]
FRONTEND_DIR = BASE_DIR / "frontend"

app.mount(
    "/frontend",
    StaticFiles(directory=FRONTEND_DIR),
    name="frontend"
)


# ============================================================
# ALLOWED IMAGE TYPES
# ============================================================

ALLOWED_TYPES = {
    "image/jpeg",
    "image/png",
    "image/jpg"
}


# ============================================================
# FRONTEND
# ============================================================

@app.get("/app")
def frontend():
    return FileResponse(
        FRONTEND_DIR / "index.html"
    )


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():
    return {
        "message": "VisionGuard AI API is running"
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "VisionGuard AI"
    }


# ============================================================
# IMAGE ANALYSIS
# ============================================================

@app.post("/api/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload an image and receive an AI-powered
    quality assessment.
    """

    # --------------------------------------------------------
    # Validate file type
    # --------------------------------------------------------

    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=(
                "Invalid file type. "
                "Only JPG and PNG images are allowed."
            )
        )

    # --------------------------------------------------------
    # Read uploaded file
    # --------------------------------------------------------

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    # --------------------------------------------------------
    # Convert bytes to OpenCV image
    # --------------------------------------------------------

    image_array = np.frombuffer(
        contents,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image."
        )

    # --------------------------------------------------------
    # Extract image features
    # --------------------------------------------------------

    try:

        features = extract_features_from_image(
            image
        )

    except Exception as error:

        raise HTTPException(
            status_code=422,
            detail=f"Image analysis failed: {str(error)}"
        )

    # --------------------------------------------------------
    # ML prediction
    # --------------------------------------------------------

    try:

        prediction = predict_quality(
            features
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Model prediction failed: {str(error)}"
        )

    # --------------------------------------------------------
    # Calculate quality score
    # --------------------------------------------------------

    quality_result = calculate_quality_score(
        features,
        prediction
    )

    # --------------------------------------------------------
    # Save result to database
    # --------------------------------------------------------

    database_result = AnalysisResult(
        filename=file.filename,
        quality_score=quality_result["quality_score"],
        quality_label=quality_result["quality_label"],
        predicted_class=prediction["label"],
        confidence=prediction["confidence"],
        issues=json.dumps(
            quality_result["issues"]
        ),
        image_statistics=json.dumps(
            features
        ),
        created_at=datetime.utcnow()
    )

    db.add(database_result)
    db.commit()
    db.refresh(database_result)

    # --------------------------------------------------------
    # Return complete analysis
    # --------------------------------------------------------

    return {
        "id": database_result.id,

        "filename": file.filename,

        "quality_score": quality_result[
            "quality_score"
        ],

        "quality_label": quality_result[
            "quality_label"
        ],

        "issues": quality_result[
            "issues"
        ],

        "prediction": {
            "label": prediction["label"],
            "confidence": round(
                prediction["confidence"],
                4
            )
        },

        "probabilities": prediction[
            "probabilities"
        ],

        "image_statistics": {
            key: round(value, 4)
            for key, value in features.items()
        },

        "created_at": database_result.created_at
    }


# ============================================================
# ANALYSIS HISTORY
# ============================================================

@app.get("/api/history")
def get_history(
    db: Session = Depends(get_db)
):
    """
    Retrieve previous image analyses.
    """

    results = (
        db.query(AnalysisResult)
        .order_by(
            AnalysisResult.created_at.desc()
        )
        .all()
    )

    history = []

    for result in results:

        history.append({
            "id": result.id,
            "filename": result.filename,
            "quality_score": result.quality_score,
            "quality_label": result.quality_label,
            "predicted_class": result.predicted_class,
            "confidence": round(
                result.confidence,
                4
            ),
            "issues": json.loads(
                result.issues
            ) if result.issues else [],
            "image_statistics": json.loads(
                result.image_statistics
            ) if result.image_statistics else {},
            "created_at": result.created_at
        })

    return {
        "count": len(history),
        "results": history
    }