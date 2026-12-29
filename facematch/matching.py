from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Candidate:
    person_id: str
    name: str
    score: float


def rank(query: np.ndarray, gallery: list[tuple[str, str, np.ndarray]], threshold: float, limit: int = 3) -> list[Candidate]:
    """Best cosine similarity per person, at or above the threshold, highest first.

    Vectors are unit length, so the dot product is the cosine similarity. A person with several
    enrolled photos is scored by their closest photo.
    """
    best: dict[str, Candidate] = {}
    for person_id, name, vector in gallery:
        score = float(np.dot(query, vector))
        if score >= threshold and (person_id not in best or score > best[person_id].score):
            best[person_id] = Candidate(person_id, name, round(score, 4))
    return sorted(best.values(), key=lambda c: c.score, reverse=True)[:limit]
