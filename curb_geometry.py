"""Accurate curb line from the segmentation output + the camera picture  ("geometry v2").

Why this exists
---------------
road-segmentation-adas-0001 only marks small FRAGMENTS of a real curb as class "curb".  The old post-processing turned
those fragments into a contour by averaging x at five rows, so a few stray pixels gave short, jagged, shifted lines.

What this does instead (all classic image processing, no new model):
  1. SEEDS     curb-class pixels (+ weak curb probability) inside the camera's region of interest.
  2. FIT       one robust straight line through the seeds (RANSAC + weighted PCA); noise pixels are ignored.
  3. SNAP      look across the line (towards the ROAD side) for the real image edge: the curb FOOT, where the curb meets the road.
  4. EXTEND    follow that edge along the curb in both directions while the edge is still visible.
  5. REFINE    fit again through the snapped points and repeat 3-4 on the new line (removes angle error of the seeds).
  6. VERIFY    a raised curb has a FACE (a second edge 4-34 px behind the foot, opposite sign). A plain road/verge/hedge/shadow
               boundary does not -> rejected (min_face_score). Measured: real curbs 14-15, false boundaries 1.4-8.3.
  7. OUTPUT    the line as a short polyline in ORIGINAL picture pixels + a confidence from edge evidence and length.

Pure numpy / OpenCV, deterministic (fixed random seeds). About 15 ms per frame on one weak CPU core (the network itself needs ~100 ms there).
Returns None when there is no convincing curb: the caller then behaves exactly as before.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ADAS_ROAD = 1
ADAS_CURB = 2


@dataclass
class GeometryParams:
    weak_prob: float = 0.25          # curb probability that still counts as a seed
    min_comp_px: int = 6             # seed specks smaller than this are noise
    min_seed_px: int = 25            # fewer seed pixels = no curb
    seed_tol: float = 5.0            # px (model resolution) a seed may be off the fitted line
    min_inliers: int = 20
    ransac_iters: int = 200
    min_sep: float = 20.0            # two RANSAC points must be this far apart
    snap_road_px: int = 32           # how far towards the road to look for the curb foot (model px)
    inside_px: int = 3               # ... and how far back into the curb face
    refine_px: int = 9               # search half-width in the refinement passes
    station_step: float = 6.0        # distance between measuring stations along the line
    min_grad: float = 1.2            # gray levels per px: an edge this strong must exist at the seeds
    ext_grad: float = 0.7            # weaker edge accepted while following the curb outwards
    outer_frac: float = 0.5          # take the outermost edge >= this share of the strongest one (= curb foot)
    follow_px: float = 4.0           # the edge may move this much between two stations
    max_miss: int = 6                # stations without edge before extension stops
    max_extend_px: float = 450.0
    snap_tol: float = 2.5            # px: snapped points must lie this close to the final line
    passes: int = 2
    min_length_frac: float = 0.10    # final line must be at least this share of the picture width
    side_probe: float = 14.0         # px used to decide which side of the line is road
    require_strong: bool = True      # the network must really call >= min_pixels (camera profile) pixels 'curb'; weak seeds only help
    min_strong_px: int = 12          # used when the camera profile has no min_pixels
    strong_support_frac: float = 0.4 # at least this share of that minimum must lie ON the fitted line
    min_face_score: float = 10.0     # a raised curb has a FACE: a second edge (opposite sign) 4-34 px away on the non-road side.
                                     # measured: real curb 14-15, road/verge boundaries 1.4-8.3. 0 = switch this check off
    max_seed_gap_frac: float = 0.10  # seed pixels separated by more than this share of the width are DIFFERENT objects: keep one chain

    @staticmethod
    def from_cfg(c: Optional[Dict[str, Any]]) -> "GeometryParams":
        base = GeometryParams()
        for k, v in (c or {}).items():
            if hasattr(base, k) and v is not None:
                setattr(base, k, type(getattr(base, k))(v))
        return base


@dataclass
class CurbFit:
    contour: List[Tuple[int, int]]   # polyline in ORIGINAL pixels, near end last or first (a straight line, 6 points)
    confidence: float                # 0..1
    length_px: float                 # length in model pixels
    evidence: float                  # share of stations with a real image edge
    seeds: int
    face_score: float = -1.0         # strength of the curb face (second edge); -1 = not measured (no picture)


# ----------------------------------------------------------------------------------------------- helpers


def _argmax_c(a: np.ndarray) -> np.ndarray:
    """argmax over the channel axis; ~3x faster than np.argmax(axis=0) for the 4 ADAS classes."""
    best = a[0].copy()
    out = np.zeros(best.shape, dtype=np.uint8)
    for c in range(1, a.shape[0]):
        m = a[c] > best
        out[m] = c
        np.maximum(best, a[c], out=best)
    return out


def _band(h: int, w: int, prof: Dict[str, Any]) -> np.ndarray:
    y0 = int(h * (1.0 - float(prof.get("bottom_roi", 1.0))))
    m = np.zeros((h, w), dtype=bool)
    m[y0:, :] = True
    side = prof.get("side")
    band = float(prof.get("side_band", 0.5))
    if side == "left":
        m[:, int(w * (1.0 - band)):] = False
    elif side == "right":
        m[:, : int(w * band)] = False
    return m


def _ransac(P: np.ndarray, wt: np.ndarray, tol: float, iters: int, rng: np.random.Generator, min_sep: float) -> Optional[np.ndarray]:
    """Best line by weighted inlier count; all hypotheses evaluated at once (vectorised)."""
    n = len(P)
    if n < 2:
        return None
    i = rng.integers(0, n, iters)
    j = rng.integers(0, n, iters)
    d = P[j] - P[i]
    L = np.hypot(d[:, 0], d[:, 1])
    good = L >= min_sep
    if not good.any():
        return None
    i, d, L = i[good], d[good], L[good]
    nrm = np.stack([-d[:, 1], d[:, 0]], 1) / L[:, None]                       # (k,2)
    dist = np.abs((P[None, :, :] - P[i][:, None, :]) @ nrm[:, :, None])[:, :, 0]   # (k,n)
    inl = dist <= tol
    score = inl @ wt
    return inl[int(score.argmax())]


def _pca(P: np.ndarray, wt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    c = (P * wt[:, None]).sum(0) / wt.sum()
    Q = P - c
    _, vec = np.linalg.eigh((Q * wt[:, None]).T @ Q)
    u = vec[:, 1]
    if u[1] < 0 or (u[1] == 0 and u[0] < 0):
        u = -u
    return c, u


class _Stations:
    """Gray-level profiles across a line, sampled with one cv2.remap call."""

    def __init__(self, gray: np.ndarray) -> None:
        self.g = gray
        self.h, self.w = gray.shape

    def at(self, c: np.ndarray, u: np.ndarray, nrm: np.ndarray, ts: np.ndarray, offs: np.ndarray, sr: float):
        pts = c[None] + ts[:, None] * u[None]
        X = (pts[:, 0:1] + offs[None] * nrm[0]).astype(np.float32)
        Y = (pts[:, 1:2] + offs[None] * nrm[1]).astype(np.float32)
        inside = (X >= 1) & (X <= self.w - 2) & (Y >= 1) & (Y <= self.h - 2)
        prof = cv2.remap(self.g, X, Y, cv2.INTER_LINEAR)
        d = np.gradient(prof, axis=1) * sr           # + : getting brighter going towards the road
        d[~inside] = 0.0
        return pts, d


def _face_score(st: "_Stations", c: np.ndarray, u: np.ndarray, t0: float, t1: float, sr: float, step: float) -> float:
    """Median over the line of the strongest edge on the NON-road side that has the OPPOSITE sign of the foot edge.
    Raised curb: bright top edge behind the dark face -> high.  Flat road/verge/shadow boundary: single edge -> low."""
    nrm = np.array([-u[1], u[0]])
    ts = np.arange(t0, t1 + 1e-6, step)
    if len(ts) < 3:
        return 0.0
    offs = np.arange(-40.0, 41.0, 1.0)
    _, d = st.at(c, u, nrm, ts, offs, sr)                       # d is multiplied by sr: + = brighter towards the road
    foot_win = np.abs(offs) <= 6
    side = (-34.0 <= sr * offs) & (sr * offs <= -4.0)
    vals = []
    for i in range(len(ts)):
        k = int(np.argmax(np.abs(d[i, foot_win])))
        sgn = np.sign(d[i, foot_win][k])
        vals.append(float((-sgn * d[i, side]).max()) if sgn != 0 else 0.0)
    return float(np.median(vals))


# ----------------------------------------------------------------------------------------------- main


def fit_curb_line(
    prob: np.ndarray,
    bgr: Optional[np.ndarray],
    prof: Dict[str, Any],
    orig_w: int,
    orig_h: int,
    params: Optional[GeometryParams] = None,
) -> Optional[CurbFit]:
    """prob: (4,H,W) class probabilities; bgr: the original frame (None -> no edge snapping, seed line only)."""
    p = params or GeometryParams()
    if prob.ndim != 3 or prob.shape[0] < 3:
        return None
    _, H, W = prob.shape
    curb = prob[ADAS_CURB]
    cls = _argmax_c(prob)
    band = _band(H, W, prof)

    # a curb lies on the ground, so it can never be above the horizon: optional per-camera row (fraction of the height from the top)
    hz = prof.get("horizon_y_frac")
    horizon_y = float(hz) * H if hz is not None else None
    if horizon_y is not None:
        band = band.copy()
        band[: int(horizon_y), :] = False

    # 1. seeds
    seed = ((cls == ADAS_CURB) | (curb >= p.weak_prob)) & band
    n, lab, stats, _ = cv2.connectedComponentsWithStats(seed.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= p.min_comp_px
    seed = keep[lab]
    ys, xs = np.nonzero(seed)
    if len(xs) < p.min_seed_px:
        return None
    n_seeds = int(len(xs))
    need = int(prof.get("min_pixels", p.min_strong_px))
    strong = (cls == ADAS_CURB) & band
    if p.require_strong and int(strong.sum()) < need:
        return None                                   # the network never decided 'curb' here: do not invent one from weak probabilities
    if len(xs) > 1500:
        idx = np.random.default_rng(0).choice(len(xs), 1500, replace=False)
        ys, xs = ys[idx], xs[idx]
    P = np.stack([xs, ys], 1).astype(np.float64)
    wt = curb[ys, xs].astype(np.float64) + 0.05

    # 2. robust line through the seeds
    inl = _ransac(P, wt, p.seed_tol, p.ransac_iters, np.random.default_rng(1), p.min_sep)
    if inl is None or int(inl.sum()) < p.min_inliers:
        return None
    c, u = _pca(P[inl], wt[inl])
    nrm = np.array([-u[1], u[0]])
    inl = np.abs((P - c) @ nrm) <= p.seed_tol
    # ONE contiguous chain only. Chains are defined by the network's real 'curb' decisions (strong pixels); weak pixels may
    # extend a chain a little but can never bridge two fragments (e.g. the two sides of a road).
    idx_in = np.where(inl)[0]
    if len(idx_in) < p.min_inliers:
        return None
    is_strong = cls[P[:, 1].astype(int), P[:, 0].astype(int)] == ADAS_CURB
    tt_all = (P - c) @ u
    s_idx = idx_in[is_strong[idx_in]]
    if len(s_idx) >= 2:
        order = np.argsort(tt_all[s_idx])
        ts_s, idx_s = tt_all[s_idx][order], s_idx[order]
        gap = p.max_seed_gap_frac * W
        groups = np.split(np.arange(len(idx_s)), np.where(np.diff(ts_s) > gap)[0] + 1)
        best = max(groups, key=lambda g: float(wt[idx_s[g]].sum()))
        lo, hi = float(ts_s[best].min()) - 0.5 * gap, float(ts_s[best].max()) + 0.5 * gap
        inl = inl & (tt_all >= lo) & (tt_all <= hi)
    if int(inl.sum()) < p.min_inliers:
        return None
    c, u = _pca(P[inl], wt[inl])
    if p.require_strong:
        sy_, sx_ = np.nonzero(strong)
        d_line = np.abs((np.stack([sx_, sy_], 1).astype(np.float64) - c) @ np.array([-u[1], u[0]]))
        if int((d_line <= p.seed_tol).sum()) < max(3, int(p.strong_support_frac * need)):
            return None                               # curb pixels exist but they are not on one line (scattered noise)
    t = (P[inl] - c) @ u
    t0, t1 = float(t.min()), float(t.max())
    support = float(wt[inl].sum() / max(1e-6, wt.sum()))

    if bgr is None or bgr.size == 0:                        # no picture: the seed line is all we have
        return _finish(c, u, t0, t1, W, H, orig_w, orig_h, 0.3 + 0.4 * support, support, n_seeds, p, evidence=0.0)

    gray = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(bgr, (W, H)), cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    st = _Stations(gray)
    step = p.station_step
    # 3.-5. snap -> extend -> refit, repeated on the new line
    result: Optional[Tuple[np.ndarray, np.ndarray, float, float, float]] = None
    last_sr = 1.0
    for pas in range(max(1, p.passes)):
        nrm = np.array([-u[1], u[0]])
        tm = np.linspace(t0, t1, 12)
        pm = c[None] + tm[:, None] * u[None]

        def road_score(sg: float) -> float:
            q = pm + sg * p.side_probe * nrm[None]
            return float(prob[ADAS_ROAD][np.clip(q[:, 1].astype(int), 0, H - 1), np.clip(q[:, 0].astype(int), 0, W - 1)].mean())

        sr = 1.0 if road_score(1.0) >= road_score(-1.0) else -1.0
        last_sr = sr
        if pas == 0:
            offs = np.arange(-p.inside_px, p.snap_road_px + 1, 1.0) * sr
        else:
            offs = np.arange(-p.refine_px, p.refine_px + 1, 1.0)
        ts = np.arange(t0, t1 + 1e-6, step)
        pts, d = st.at(c, u, nrm, ts, offs, sr)
        ad = np.abs(d)
        mx = ad.max(1)
        j = np.full(len(ts), -1, dtype=int)
        for i in range(len(ts)):
            if mx[i] < p.min_grad:
                continue
            row = ad[i]
            cand = [k for k in np.where(row >= p.outer_frac * mx[i])[0]
                    if (k == 0 or row[k] >= row[k - 1]) and (k == len(row) - 1 or row[k] >= row[k + 1])]
            j[i] = max(cand) if (cand and pas == 0) else (min(cand, key=lambda k: abs(offs[k])) if cand else int(row.argmax()))
        ok = j >= 0
        if int(ok.sum()) < 3:
            break
        sign = np.array([np.sign(d[i, j[i]]) if j[i] >= 0 else 0.0 for i in range(len(ts))])
        sgn = float(np.sign(np.median(sign[ok])) or 1.0)
        ok &= sign == sgn
        if int(ok.sum()) < 3:
            break
        snapped = [(pts[i], float(offs[j[i]])) for i in np.where(ok)[0]]
        first_off, last_off = float(offs[j[ok][0]]), float(offs[j[ok][-1]])

        def extend(direction: int, start_t: float, start_off: float) -> List[Tuple[np.ndarray, float]]:
            out: List[Tuple[np.ndarray, float]] = []
            cur, last, miss = start_t, start_off, 0
            for _ in range(int(p.max_extend_px / step)):
                cur += direction * step
                q, dd = st.at(c, u, nrm, np.array([cur]), offs, sr)
                if q[0, 0] < 2 or q[0, 0] > W - 3 or q[0, 1] < 2 or q[0, 1] > H - 3:
                    break
                if horizon_y is not None and q[0, 1] < horizon_y:
                    break                              # would leave the ground
                win = np.abs(offs - last) <= p.follow_px
                a = (dd[0] * sgn) * win
                jj = int(a.argmax())
                if a[jj] >= p.ext_grad:
                    out.append((q[0], float(offs[jj])))
                    last, miss = float(offs[jj]), 0
                else:
                    miss += 1
                    if miss >= p.max_miss:
                        break
            return out

        pts_all = snapped + extend(+1, float(ts[ok][-1]), last_off) + extend(-1, float(ts[ok][0]), first_off)
        Q = np.array([q + o * nrm for q, o in pts_all])
        if len(Q) < 4:
            break
        keep_q = _ransac(Q, np.ones(len(Q)), p.snap_tol, 100, np.random.default_rng(2), 10.0)
        if keep_q is None or int(keep_q.sum()) < 4:
            break
        c2, u2 = _pca(Q[keep_q], np.ones(int(keep_q.sum())))
        tt = (Q[keep_q] - c2) @ u2
        ev = float(keep_q.sum() / len(Q))
        c, u, t0, t1 = c2, u2, float(tt.min()), float(tt.max())
        result = (c, u, t0, t1, ev)

    if result is None:
        return None
    c, u, t0, t1, ev = result
    face = _face_score(st, c, u, t0, t1, last_sr, step)
    min_face = float(prof.get("min_face_score", p.min_face_score))      # per-camera override in model.camera_profiles.<cam>
    if min_face > 0 and face < min_face:
        return None                                   # an edge, but not a raised curb (road/verge/hedge/shadow boundary)
    fit = _finish(c, u, t0, t1, W, H, orig_w, orig_h, None, support, n_seeds, p, evidence=ev)
    if fit is not None:
        fit.face_score = face
    return fit


def _finish(c, u, t0, t1, W, H, orig_w, orig_h, conf_override, support, n_seeds, p: GeometryParams, evidence: float) -> Optional[CurbFit]:
    length = t1 - t0
    if length < p.min_length_frac * W:
        return None
    A, B = c + t0 * u, c + t1 * u
    conf = conf_override if conf_override is not None else 0.45 * evidence + 0.35 * min(1.0, length / (0.30 * W)) + 0.20 * support
    sx, sy = orig_w / W, orig_h / H
    pts = []
    for f in np.linspace(0.0, 1.0, 6):
        x = float(np.clip((A[0] + (B[0] - A[0]) * f) * sx, 0, orig_w - 1))
        y = float(np.clip((A[1] + (B[1] - A[1]) * f) * sy, 0, orig_h - 1))
        pts.append((int(round(x)), int(round(y))))
    return CurbFit(pts, float(np.clip(conf, 0.0, 1.0)), float(length), float(evidence), n_seeds)


def to_probs(out: np.ndarray) -> Optional[np.ndarray]:
    """Network output (1,C,H,W) -> (C,H,W) probabilities. The ADAS model already ends in softmax; logits are handled too."""
    a = np.asarray(out)
    if a.ndim == 4:
        a = a[0]
    if a.ndim != 3 or a.shape[0] < 3:
        return None
    a = a.astype(np.float32, copy=False)
    if a.min() >= -1e-4 and a.max() <= 1.0001 and abs(float(a.sum(0).mean()) - 1.0) < 1e-2:
        return a
    e = np.exp(a - a.max(0, keepdims=True))
    return e / np.maximum(e.sum(0, keepdims=True), 1e-9)
