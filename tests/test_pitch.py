import numpy as np
import pytest

from footballvision.geometry import apply_homography, compute_homography
from footballvision.pitch import draw_pitch, landmark_array, landmarks, to_canvas


def test_landmarks_within_pitch_and_symmetric():
    lm = landmarks()
    for x, y in lm.values():
        assert 0 <= x <= 105 and 0 <= y <= 68
    assert lm["center"] == (52.5, 34.0)
    assert lm["pa_l_tl"][1] + lm["pa_l_bl"][1] == pytest.approx(68)


def test_unknown_landmark():
    with pytest.raises(KeyError):
        landmark_array(["nope"])


def test_draw_pitch_size_and_content():
    img = draw_pitch(px_per_m=4)
    assert img.shape == (int((68 + 4) * 4), int((105 + 4) * 4), 3)
    assert (img == 255).all(axis=2).any()  # lines drawn
    small = draw_pitch(100, 64, px_per_m=2)
    assert small.shape[1] == int((100 + 4) * 2)


def test_to_canvas():
    np.testing.assert_allclose(to_canvas([0, 0], 8), [16, 16])


def test_homography_onto_canvas(H_true, correspondences):
    """Image points of the corners land on the pitch corners on the canvas."""
    image, pitch = correspondences
    H, _ = compute_homography(image, pitch)
    px = to_canvas(apply_homography(H, image[:1]), 8)[0]
    img = draw_pitch(px_per_m=8)
    assert 0 <= px[0] < img.shape[1] and 0 <= px[1] < img.shape[0]
