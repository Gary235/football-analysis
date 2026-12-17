import json

import numpy as np
import pytest

from footballvision.config import load_config
from footballvision.teams import TeamClassifier, jersey_color, torso_crop


def _player_img(color_bgr, grass=(60, 140, 60)):
    img = np.zeros((100, 40, 3), np.uint8)
    img[:] = grass
    img[10:60, 10:30] = color_bgr
    return img


def test_jersey_color_ignores_grass():
    img = _player_img((0, 0, 220))
    box = np.array([0, 0, 40, 100])
    c = jersey_color(torso_crop(img, box))
    red = jersey_color(np.full((5, 5, 3), (0, 0, 220), np.uint8))
    np.testing.assert_allclose(c, red, atol=15)


def test_team_clustering_and_track_vote():
    box = np.array([[0, 0, 40, 100.0]])
    tc = TeamClassifier(2, warmup_samples=10)
    red, blue = _player_img((0, 0, 220)), _player_img((220, 40, 0))
    for _ in range(6):
        tc.add_samples(tc.colors_for(red, box))
        tc.add_samples(tc.colors_for(blue, box))
    assert tc.fitted
    t_red = tc.assign(tc.colors_for(red, box), np.array([1]))[0]
    t_blue = tc.assign(tc.colors_for(blue, box), np.array([2]))[0]
    assert t_red != t_blue and {t_red, t_blue} == {0, 1}
    # a single bad frame (blue-looking) on track 1 doesn't flip it: majority vote
    for _ in range(4):
        tc.assign(tc.colors_for(red, box), np.array([1]))
    assert tc.assign(tc.colors_for(blue, box), np.array([1]))[0] == t_red


def test_unfitted_returns_unknown():
    tc = TeamClassifier()
    assert tc.assign(np.zeros((2, 3)), np.array([1, 2])).tolist() == [-1, -1]


def test_config_defaults_and_override(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("video:\n  stride: 5\npitch:\n  length_m: 100\n")
    cfg = load_config(p, {"output": {"out_dir": "x"}})
    assert cfg.video.stride == 5 and cfg.pitch.length_m == 100 and cfg.output.out_dir == "x"
    assert cfg.pitch.width_m == 68
    with pytest.raises(ValueError):
        load_config(None, {"video": {"bogus": 1}})
