"""Tests for curb_geometry (accurate curb line). Synthetic pictures only - no model files needed, except the last test."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from curb_geometry import GeometryParams, fit_curb_line, to_probs  # noqa: E402

W, H = 640, 360
# true curb FOOT line (where the curb meets the road), picture pixels
A = np.array([380.0, 30.0])
B = np.array([580.0, 150.0])


def _picture():
    """asphalt (150) lower-left of the foot line, dark curb face (90) 14 px wide above it, bright curb top (210) beyond."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = (B - A) / np.linalg.norm(B - A)
    n = np.array([-u[1], u[0]])                      # points to the lower-left = road side
    d = (xx - A[0]) * n[0] + (yy - A[1]) * n[1]      # >0 road side, <0 curb side
    g = np.full((H, W), 150, np.float32)
    g[(d < 0) & (d >= -14)] = 90
    g[d < -14] = 210
    img = np.dstack([g, g, g]).astype(np.uint8)
    rng = np.random.default_rng(5)
    img = np.clip(img.astype(np.int16) + rng.integers(-3, 4, img.shape), 0, 255).astype(np.uint8)
    return img, d


def _probs(d, seed_t=(0.40, 0.65), extra_noise=0, strong=True):
    """network output that only marks a SHORT FRAGMENT of the curb face as 'curb' (like the real model does)."""
    p = np.zeros((4, H, W), np.float32)
    p[0] = 1.0                                      # background
    p[1][d >= 0] = 1.0; p[0][d >= 0] = 0.0          # road
    u = (B - A) / np.linalg.norm(B - A)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    t = ((xx - A[0]) * u[0] + (yy - A[1]) * u[1]) / np.linalg.norm(B - A)
    frag = (d < -2) & (d > -10) & (t > seed_t[0]) & (t < seed_t[1])
    if strong:
        p[2][frag] = 0.9; p[0][frag] = 0.1; p[1][frag] = 0.0
    else:
        p[2][frag] = 0.3; p[0][frag] = 0.7; p[1][frag] = 0.0     # weak only: never wins the argmax
    rng = np.random.default_rng(1)
    for _ in range(extra_noise):                     # stray curb pixels far away (the old code turned these into spikes)
        x, y = rng.integers(40, 340), rng.integers(200, 340)
        p[2, y:y + 2, x:x + 2] = 0.9; p[0, y:y + 2, x:x + 2] = 0.1; p[1, y:y + 2, x:x + 2] = 0.0
    return p


PROF = {"min_pixels": 12, "bottom_roi": 1.0}


def _lateral_err(contour):
    u = (B - A) / np.linalg.norm(B - A); n = np.array([-u[1], u[0]])
    return float(np.mean([abs((np.array(p, float) - A) @ n) for p in contour]))


def test_fragment_becomes_full_accurate_line():
    img, d = _picture()
    fit = fit_curb_line(_probs(d), img, PROF, W, H)
    assert fit is not None and len(fit.contour) >= 2
    assert _lateral_err(fit.contour) <= 3.0, fit.contour             # sits on the curb FOOT, not on the top edge
    seg = np.linalg.norm(np.array(fit.contour[0], float) - np.array(fit.contour[-1], float))
    assert seg >= 0.8 * np.linalg.norm(B - A), seg                    # extended far beyond the 25 % fragment the network marked
    assert 0.0 < fit.confidence <= 1.0


def test_stray_pixels_do_not_bend_the_line():
    img, d = _picture()
    fit = fit_curb_line(_probs(d, extra_noise=6), img, PROF, W, H)
    assert fit is not None and _lateral_err(fit.contour) <= 3.0


def test_network_never_said_curb_means_no_curb():
    img, d = _picture()
    assert fit_curb_line(_probs(d, strong=False), img, PROF, W, H) is None      # weak probabilities alone must not invent a curb


def test_scattered_pixels_are_not_a_line():
    img, d = _picture()
    p = _probs(d); p[2] = 0.0; p[0] = 1.0; p[1] = 0.0
    rng = np.random.default_rng(3)
    for _ in range(60):
        x, y = rng.integers(10, W - 10), rng.integers(10, H - 10)
        p[2, y:y + 2, x:x + 2] = 0.9; p[0, y:y + 2, x:x + 2] = 0.1
    assert fit_curb_line(p, img, PROF, W, H) is None


def test_horizon_limits_the_extension():
    img, d = _picture()
    free = fit_curb_line(_probs(d), img, PROF, W, H)
    capped = fit_curb_line(_probs(d), img, dict(PROF, horizon_y_frac=0.25), W, H)     # 0.25*360 = row 90
    assert free is not None and capped is not None
    assert min(p[1] for p in capped.contour) >= 0.25 * H - 2
    assert min(p[1] for p in free.contour) < 0.25 * H


def _plain_boundary_picture():
    """same geometry, but only ONE edge (asphalt | grass), no curb face and no bright top: like a road/verge boundary"""
    img, d = _picture()
    g = np.where(d >= 0, 150, 95).astype(np.uint8)
    rng = np.random.default_rng(6)
    g = np.clip(g.astype(np.int16) + rng.integers(-3, 4, g.shape), 0, 255).astype(np.uint8)
    return np.dstack([g, g, g]), d


def test_plain_boundary_is_not_a_curb():
    img, d = _plain_boundary_picture()
    assert fit_curb_line(_probs(d), img, PROF, W, H) is None                      # edge exists, but no curb face
    assert fit_curb_line(_probs(d), img, PROF, W, H, GeometryParams(min_face_score=0.0)) is not None   # check can be switched off


def test_real_curb_has_a_face_score():
    img, d = _picture()
    fit = fit_curb_line(_probs(d), img, PROF, W, H)
    assert fit is not None and fit.face_score >= 10.0


def test_two_separate_fragments_are_not_merged():
    """curb pixels on both sides of a gap (e.g. both sides of a road) must give ONE short line, never a line across the gap"""
    img, d = _picture()
    p = _probs(d, seed_t=(0.05, 0.45))                              # fragment 1 near the far end (long enough to stand alone)
    u = (B - A) / np.linalg.norm(B - A)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    t = ((xx - A[0]) * u[0] + (yy - A[1]) * u[1]) / np.linalg.norm(B - A)
    frag2 = (d < -2) & (d > -10) & (t > 0.85) & (t < 0.99)           # fragment 2 far away along the same line
    p[2][frag2] = 0.9; p[0][frag2] = 0.1; p[1][frag2] = 0.0
    prm = GeometryParams(min_face_score=0.0, max_extend_px=0.0)       # no extension: the span can only come from the seeds
    fit = fit_curb_line(p, img, PROF, W, H, prm)
    assert fit is not None
    span = np.linalg.norm(np.array(fit.contour[0], float) - np.array(fit.contour[-1], float))
    assert span < 0.65 * np.linalg.norm(B - A), span                 # merged fragments would span ~0.94 of the curb


def test_face_threshold_can_be_set_per_camera():
    img, d = _picture()
    strict = fit_curb_line(_probs(d), img, dict(PROF, min_face_score=1000.0), W, H)       # camera profile demands an impossible face
    lenient = fit_curb_line(_probs(d), img, dict(PROF, min_face_score=1.0), W, H)
    assert strict is None and lenient is not None


def test_deterministic():
    img, d = _picture(); p = _probs(d, extra_noise=3)
    a = fit_curb_line(p, img, PROF, W, H); b = fit_curb_line(p, img, PROF, W, H)
    assert a is not None and a.contour == b.contour and a.confidence == b.confidence


def test_without_picture_falls_back_to_seed_line():
    _, d = _picture()
    assert fit_curb_line(_probs(d), None, PROF, W, H) is None                    # short fragment + no picture to confirm it: no curb
    fit = fit_curb_line(_probs(d, seed_t=(0.1, 0.9)), None, PROF, W, H)          # long enough to stand on its own
    assert fit is not None and fit.confidence <= 0.7 and fit.evidence == 0.0


def test_scales_to_original_resolution():
    img, d = _picture()
    fit = fit_curb_line(_probs(d), img, PROF, W * 2, H * 2)          # caller's frame is twice as large
    assert fit is not None and max(p[0] for p in fit.contour) > W


def test_params_from_cfg_ignores_unknown_and_casts():
    p = GeometryParams.from_cfg({"weak_prob": "0.3", "min_comp_px": 9.0, "nonsense": 1})
    assert p.weak_prob == 0.3 and p.min_comp_px == 9 and not hasattr(p, "nonsense")


def test_to_probs_accepts_probabilities_and_logits():
    p = np.random.default_rng(0).random((1, 4, 8, 8)).astype(np.float32); p /= p.sum(1, keepdims=True)
    assert np.allclose(to_probs(p), p[0])
    lg = np.log(p + 1e-6) * 3.0
    out = to_probs(lg); assert np.allclose(out.sum(0), 1.0, atol=1e-4)
    assert to_probs(np.zeros((1, 2, 4, 4))) is None and to_probs(None) is None


MODELS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "road-segmentation-adas-0001.xml")


@pytest.mark.skipif(not os.path.exists(MODELS), reason="needs the OpenVINO road model")
def test_detector_flag_switches_behaviour():
    import cv2
    import yaml
    from curb_detector import CurbDetector

    root = os.path.dirname(os.path.dirname(__file__))
    cfg = yaml.safe_load(open(os.path.join(root, "config.user.yaml")))["vision"]
    frame = np.full((360, 640, 3), 140, np.uint8)
    cv2.rectangle(frame, (400, 0), (640, 120), (200, 200, 200), -1)
    off = CurbDetector(cfg["model"], dict(cfg["detection"], geometry={"enabled": False}))
    on = CurbDetector(cfg["model"], dict(cfg["detection"], geometry={"enabled": True}))
    for det in (off, on):
        r = det.detect(frame, "right")                               # must never raise, whatever the picture
        assert isinstance(r.found, bool) and isinstance(r.contour, list)
