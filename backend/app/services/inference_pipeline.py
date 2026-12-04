"""Adapter from API jobs to the optional AI Core predictor."""
import logging
import time
from pathlib import Path
from sqlalchemy.orm import Session
from backend.app.models import Analysis, DiagnosisDetail

logger = logging.getLogger(__name__)
CLASS_NAMES = ("MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC")


def run_analysis(analysis_id: int, image_path: str, database_url: str | None = None):
    """Run inference in an isolated session; unavailable models produce an explicit failed job."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from backend.app.core.config import DATABASE_URL
    from backend.app.database.session import Base
    from backend.app.models import entities  # noqa: F401
    url = database_url or DATABASE_URL
    engine = create_engine(url, connect_args={"check_same_thread": False} if url.startswith("sqlite") else {})
    Session = sessionmaker(bind=engine, expire_on_commit=False)
    db: Session = Session()
    started = time.perf_counter()
    try:
        row = db.get(Analysis, int(analysis_id))
        if row is None: return
        row.analysis_status = "processing"; db.commit()
        try:
            from ai_core.inference.predictor import Predictor
            from backend.app.core.config import PROJECT_DIR
            predictor = Predictor.from_checkpoint("resnet18", PROJECT_DIR / "models")
            result = predictor.predict(Path(image_path))
            row.predicted_label = result.predicted_class
            row.confidence_score = float(result.confidence)
            row.model_name = result.model_name
            row.risk_level = "review_required"
            row.analysis_status = "completed"
            row.processing_time_ms = int((time.perf_counter() - started) * 1000)
            for name, value in result.probabilities.items():
                db.add(DiagnosisDetail(analysis_id=int(row.id), class_code=str(name), class_name=str(name), probability=float(value)))
        except Exception as exc:
            logger.info("Inference unavailable for analysis %s: %s", analysis_id, exc)
            row.analysis_status = "failed"
            row.model_name = "unavailable"
            row.processing_time_ms = int((time.perf_counter() - started) * 1000)
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Analysis job failed for %s", analysis_id)
    finally:
        db.close(); engine.dispose()

