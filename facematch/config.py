from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    api_key: str
    db_path: str = str(ROOT / "facematch.db")
    models_dir: str = str(ROOT / "models")
    # Cosine similarity at or above this counts as the same person. 0.363 is the value the OpenCV
    # authors recommend for SFace; raise it to make false matches rarer at the cost of more misses.
    match_threshold: float = 0.363
    # YuNet confidence below this is treated as "no face" rather than a weak guess.
    min_face_score: float = 0.8
    max_upload_bytes: int = 5 * 1024 * 1024
    max_photos_per_person: int = 5

    @staticmethod
    def from_env() -> "Settings":
        key = os.environ.get("FACEMATCH_API_KEY", "").strip()
        if len(key) < 16:
            raise RuntimeError("FACEMATCH_API_KEY must be set to at least 16 characters")
        return Settings(
            api_key=key,
            db_path=os.environ.get("FACEMATCH_DB", Settings.db_path),
            models_dir=os.environ.get("FACEMATCH_MODELS", Settings.models_dir),
            match_threshold=float(os.environ.get("FACEMATCH_THRESHOLD", Settings.match_threshold)),
        )
