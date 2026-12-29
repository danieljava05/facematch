import hashlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from facematch.api import create_app
from facematch.config import Settings
from facematch.engine import EMBEDDING_SIZE, MultipleFaces, NoFace, normalise
from facematch.store import Store

KEY = "test-key-0123456789"


class FakeEngine:
    """Stands in for the real models. A photo is the text 'who' or 'who#variant':
    the same 'who' gives nearby vectors, different people give unrelated ones."""

    def embed(self, image_bytes: bytes) -> np.ndarray:
        text = image_bytes.decode()
        if text == "noface":
            raise NoFace("No face was found in the photo")
        if text == "crowd":
            raise MultipleFaces("2 faces were found; send a photo of one person")
        who, _, variant = text.partition("#")
        base = np.random.default_rng(int(hashlib.sha256(who.encode()).hexdigest(), 16) % 2**32).normal(size=EMBEDDING_SIZE)
        noise = np.random.default_rng(int(hashlib.sha256(text.encode()).hexdigest(), 16) % 2**32).normal(size=EMBEDDING_SIZE)
        return normalise(base + (0.15 * noise if variant else 0))


@pytest.fixture()
def store(tmp_path):
    s = Store(str(tmp_path / "test.db"))
    yield s
    s.close()


@pytest.fixture()
def client(store):
    app = create_app(Settings(api_key=KEY), FakeEngine(), store)
    return TestClient(app, headers={"X-Api-Key": KEY})


def photo(text: str, content_type: str = "image/jpeg"):
    return {"photo": ("p.jpg", text.encode(), content_type)}
