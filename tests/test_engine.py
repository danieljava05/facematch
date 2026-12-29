"""Checks the real OpenCV engine on images that need no personal photos."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from facematch.config import ROOT
from facematch.engine import BadImage, NoFace, OpenCvEngine

pytestmark = pytest.mark.skipif(not (Path(ROOT) / "models" / "face_recognition_sface_2021dec.onnx").is_file(),
                                reason="models not downloaded: python scripts/download_models.py")


@pytest.fixture(scope="module")
def engine():
    return OpenCvEngine(str(ROOT / "models"))


def test_bytes_that_are_not_an_image_are_refused(engine):
    with pytest.raises(BadImage):
        engine.embed(b"definitely not an image")


def test_a_picture_without_a_face_is_refused(engine):
    canvas = np.full((480, 640, 3), 200, np.uint8)
    cv2.circle(canvas, (320, 240), 90, (30, 90, 160), -1)
    ok, png = cv2.imencode(".png", canvas)
    assert ok
    with pytest.raises(NoFace):
        engine.embed(png.tobytes())
