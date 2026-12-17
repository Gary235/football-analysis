import numpy as np
import pytest

from footballvision.geometry import (
    HomographySmoother, apply_homography, bbox_centers, bbox_foot_points, compute_homography,
    inside_pitch, invert_homography, reprojection_error,
)


def test_recovers_homography_exactly(correspondences):
    image, pitch = correspondences
    H, mask = compute_homography(image, pitch)
    assert mask.all()
    assert reprojection_error(H, image, pitch) < 1e-3


def test_generalises_to_unseen_points(H_true, correspondences):
    image, pitch = correspondences
    H, _ = compute_homography(image, pitch)
    probe_pitch = np.array([[10.0, 10.0], [52.5, 34.0], [90.0, 60.0]])
    probe_img = apply_homography(H_true, probe_pitch)
    np.testing.assert_allclose(apply_homography(H, probe_img), probe_pitch, atol=1e-5)


def test_roundtrip_with_inverse(correspondences):
    image, pitch = correspondences
    H, _ = compute_homography(image, pitch)
    back = apply_homography(invert_homography(H), apply_homography(H, image))
    np.testing.assert_allclose(back, image, atol=1e-6)


def test_noise_small_error(correspondences):
    image, pitch = correspondences
    rng = np.random.default_rng(0)
    H, _ = compute_homography(image + rng.normal(0, 1.0, image.shape), pitch)
    assert reprojection_error(H, image, pitch) < 1.5  # metres


def test_ransac_rejects_outlier(correspondences):
    image, pitch = correspondences
    bad = image.copy()
    bad[3] += [400, -300]  # one wildly wrong keypoint
    H, mask = compute_homography(bad, pitch, ransac_threshold=3.0)
    assert not mask[3]
    good = np.arange(len(image)) != 3
    assert reprojection_error(H, image[good], pitch[good]) < 0.05


def test_needs_four_points():
    with pytest.raises(ValueError):
        compute_homography(np.zeros((3, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError):
        compute_homography(np.zeros((4, 2)), np.zeros((5, 2)))


def test_apply_empty():
    assert apply_homography(np.eye(3), np.zeros((0, 2))).shape == (0, 2)


def test_bbox_points():
    b = np.array([[10, 20, 30, 60.0]])
    np.testing.assert_allclose(bbox_foot_points(b), [[20, 60]])
    np.testing.assert_allclose(bbox_centers(b), [[20, 40]])


def test_inside_pitch():
    pts = np.array([[0, 0], [105, 68], [-1, 10], [50, 71]])
    assert inside_pitch(pts).tolist() == [True, True, False, False]
    assert inside_pitch(pts, margin=2).tolist() == [True, True, True, False]


def test_foot_point_maps_to_known_pitch_position(H_true, correspondences):
    """Player standing at (30, 20) m: simulate their bbox, map foot back."""
    image, pitch = correspondences
    H, _ = compute_homography(image, pitch)
    foot_img = apply_homography(H_true, np.array([[30.0, 20.0]]))[0]
    box = np.array([[foot_img[0] - 10, foot_img[1] - 50, foot_img[0] + 10, foot_img[1]]])
    got = apply_homography(H, bbox_foot_points(box))[0]
    np.testing.assert_allclose(got, [30, 20], atol=1e-5)


def test_smoother_reduces_jitter(correspondences):
    image, pitch = correspondences
    rng = np.random.default_rng(1)
    sm = HomographySmoother(alpha=0.2)
    raw_err, smooth_err = [], []
    probe = np.array([[960.0, 540.0]])
    truth, _ = compute_homography(image, pitch)
    t = apply_homography(truth, probe)
    for _ in range(60):
        H, _ = compute_homography(image + rng.normal(0, 2.0, image.shape), pitch)
        raw_err.append(np.linalg.norm(apply_homography(H, probe) - t))
        smooth_err.append(np.linalg.norm(apply_homography(sm.update(H), probe) - t))
    assert np.mean(smooth_err[10:]) < np.mean(raw_err[10:])


def test_smoother_resets_on_jump_and_holds_on_none(correspondences):
    image, pitch = correspondences
    H1, _ = compute_homography(image, pitch)
    sm = HomographySmoother()
    sm.update(H1)
    assert np.allclose(sm.update(None), H1 / H1[2, 2])
    H2, _ = compute_homography(image[:, ::-1] * 0.5 + 300, pitch)  # very different view (cut)
    out = sm.update(H2)
    assert np.allclose(out, H2 / H2[2, 2])
