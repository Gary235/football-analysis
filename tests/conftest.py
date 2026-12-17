import numpy as np
import pytest

from footballvision.geometry import apply_homography
from footballvision.pitch import landmark_array

NAMES = ["corner_tl", "corner_tr", "corner_bl", "corner_br", "halfway_t", "halfway_b", "center", "pa_l_tr"]


@pytest.fixture
def H_true():
    """A plausible pitch(m) -> image(px) projective transform (camera on the touchline)."""
    return np.array([[14.0, 6.0, 150.0], [1.5, 9.0, 120.0], [0.0006, 0.004, 1.0]])


@pytest.fixture
def correspondences(H_true):
    pitch = landmark_array(NAMES)
    image = apply_homography(H_true, pitch)
    return image, pitch
