from __future__ import annotations

from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

DETECTOR_FILE = "face_detection_yunet_2023mar.onnx"
RECOGNIZER_FILE = "face_recognition_sface_2021dec.onnx"
EMBEDDING_SIZE = 128
_MAX_SIDE = 1280  # larger photos are scaled down first; detection quality does not need more


class FaceError(Exception):
    """The photo cannot be used. The message is safe to show to the caller."""


class BadImage(FaceError):
    pass


class NoFace(FaceError):
    pass


class MultipleFaces(FaceError):
    pass


class FaceEngine(Protocol):
    def embed(self, image_bytes: bytes) -> np.ndarray:
        """Return a unit-length float32 vector for the single face in the photo."""


class OpenCvEngine:
    """YuNet finds the face, SFace turns the aligned crop into a 128-number embedding."""

    def __init__(self, models_dir: str, min_face_score: float = 0.8):
        detector = Path(models_dir) / DETECTOR_FILE
        recognizer = Path(models_dir) / RECOGNIZER_FILE
        for model in (detector, recognizer):
            if not model.is_file():
                raise FileNotFoundError(f"{model} is missing; run: python scripts/download_models.py")
        self._detector = cv2.FaceDetectorYN.create(str(detector), "", (320, 320), min_face_score, 0.3, 5000)
        self._recognizer = cv2.FaceRecognizerSF.create(str(recognizer), "")

    def embed(self, image_bytes: bytes) -> np.ndarray:
        image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise BadImage("The upload is not a readable image")
        height, width = image.shape[:2]
        scale = min(1.0, _MAX_SIDE / max(height, width))
        if scale < 1.0:
            image = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
            height, width = image.shape[:2]
        self._detector.setInputSize((width, height))
        _, faces = self._detector.detect(image)
        if faces is None or len(faces) == 0:
            # Dim or backlit photos often fail on the first pass; retry once with the shadows lifted.
            image = _lift_shadows(image)
            _, faces = self._detector.detect(image)
        if faces is None or len(faces) == 0:
            raise NoFace("No face was found in the photo")
        if len(faces) > 1:
            raise MultipleFaces(f"{len(faces)} faces were found; send a photo of one person")
        aligned = self._recognizer.alignCrop(image, faces[0])
        return normalise(self._recognizer.feature(aligned).reshape(-1))


def _lift_shadows(image: np.ndarray) -> np.ndarray:
    table = (255 * (np.arange(256) / 255.0) ** 0.5).astype(np.uint8)
    return cv2.LUT(image, table)


def normalise(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    length = float(np.linalg.norm(vector))
    if length == 0.0:
        raise FaceError("The face produced an empty embedding")
    return vector / length
