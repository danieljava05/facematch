import numpy as np

from facematch.engine import normalise
from facematch.matching import rank


def unit(*values):
    return normalise(np.array(values, dtype=np.float32))


def test_orders_by_score_and_drops_anything_below_the_threshold():
    gallery = [("a", "Ada", unit(1, 0)), ("b", "Bola", unit(1, 1)), ("c", "Chi", unit(0, 1))]
    result = rank(unit(1, 0.1), gallery, threshold=0.5)
    assert [c.person_id for c in result] == ["a", "b"]


def test_a_person_with_several_photos_is_scored_by_the_closest_one_and_listed_once():
    gallery = [("a", "Ada", unit(0, 1)), ("a", "Ada", unit(1, 0))]
    result = rank(unit(1, 0), gallery, threshold=0.5)
    assert len(result) == 1 and result[0].score == 1.0


def test_the_threshold_is_inclusive_and_the_list_is_limited():
    gallery = [(str(i), str(i), unit(1, 0)) for i in range(5)]
    assert len(rank(unit(1, 0), gallery, threshold=1.0, limit=3)) == 3
    assert rank(unit(0, 1), gallery, threshold=0.1) == []
