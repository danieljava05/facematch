"""Run with: uvicorn facematch.main:app   (needs FACEMATCH_API_KEY, see README)."""
from .api import create_app
from .config import Settings
from .engine import OpenCvEngine
from .store import Store

_settings = Settings.from_env()
app = create_app(_settings, OpenCvEngine(_settings.models_dir, _settings.min_face_score), Store(_settings.db_path))
