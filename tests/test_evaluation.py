import numpy as np

from footballvision.evaluation import best_permutation_accuracy, iou_matrix, match, match_iou, summarise


def test_iou_and_matching_threshold():
    a = np.array([[0, 0, 10, 10.0], [50, 50, 60, 60.0]]); b = np.array([[1, 0, 11, 10.0], [100, 100, 110, 110.0]])
    assert abs(iou_matrix(a, b)[0, 0] - 9 / 11) < 1e-9
    assert match_iou(a, b, 0.5) == [(0, 0)] and match_iou(a, b, 0.95) == []


def test_match_gates_by_distance():
    c = np.array([[0.5, 9.0], [9.0, 4.0]])
    assert match(c, 1.0) == [(0, 0)] and set(match(c, 5.0)) == {(0, 0), (1, 1)}


def test_team_accuracy_is_permutation_invariant_and_penalises_unknown():
    swapped = [(0, 1)] * 8 + [(1, 0)] * 8
    acc, m = best_permutation_accuracy(swapped); assert acc == 1.0 and m == {0: 1, 1: 0}
    acc2, _ = best_permutation_accuracy([(0, 0)] * 6 + [(1, 1)] * 6 + [(-2, 0)] * 4); assert abs(acc2 - 0.75) < 1e-9


def test_summarise():
    s = summarise(np.array([1.0, 2.0, 3.0, 10.0])); assert s["n"] == 4 and s["median"] == 2.5 and s["within_5m"] == 0.75
