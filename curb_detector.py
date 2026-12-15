"""NN curb detection + postprocess + contour refine (PR4)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from contour_refine import refine_contour
from curb_geometry import GeometryParams, fit_curb_line, to_probs
from model_runner import ModelRunner
from postprocess import CameraDetection, _profile


@dataclass
class CurbDetectResult:
    found: bool
    confidence: float
    contour: List[Tuple[int, int]]
    inference_error: bool = False
    reject_reason: str = ""


class CurbDetector:
    def __init__(self, model_cfg: Dict[str, Any], detection_cfg: Dict[str, Any]) -> None:
        self._runner = ModelRunner(model_cfg)
        self._det_cfg = detection_cfg
        # NEW: accurate curb line (robust fit + edge snapping), see curb_geometry.py. Off unless detection.geometry.enabled.
        geo = (detection_cfg or {}).get("geometry") or {}
        self._geo_on = bool(geo.get("enabled", False))
        self._geo_fallback = bool(geo.get("fallback_to_legacy", False))   # True: if the new fit finds nothing, use the old contour
        self._geo_min_conf = float(geo.get("min_confidence", 0.40))
        self._geo_params = GeometryParams.from_cfg(geo.get("params"))
        self._geo_errors = 0
        self._geo_failed = False   # did the LAST geometry call raise?

    @property
    def last_cls_map(self):
        return getattr(self._runner, "last_cls_map", None)

    def _geometry_fit(self, bgr: np.ndarray, camera: str):
        """New curb line, or None. Never raises: any problem means 'no new fit' (and is printed once)."""
        self._geo_failed = False
        try:
            prob = to_probs(getattr(self._runner, "last_output", None))
            if prob is None:
                return None
            prof = _profile(camera, getattr(self._runner, "camera_profiles", None))
            h, w = bgr.shape[:2]
            return fit_curb_line(prob, bgr, prof, w, h, self._geo_params)
        except Exception as exc:
            self._geo_failed = True
            self._geo_errors += 1
            if self._geo_errors == 1:
                print("[curb_geometry] error, using the legacy contour:", exc)
            return None

    def detect(self, bgr: np.ndarray, camera: str) -> CurbDetectResult:
        if bgr is None or bgr.size == 0:
            return CurbDetectResult(False, 0.0, [], inference_error=True, reject_reason="empty_frame")
        try:
            raw: CameraDetection = self._runner.infer(bgr, camera)
        except Exception as exc:
            return CurbDetectResult(False, 0.0, [], inference_error=True, reject_reason=str(exc))
        if not raw.found:
            return CurbDetectResult(False, raw.confidence, [], reject_reason="no_curb")
        if self._geo_on:
            fit = self._geometry_fit(bgr, camera)
            if fit is not None and fit.confidence >= self._geo_min_conf:
                return CurbDetectResult(True, fit.confidence, fit.contour)
            if not self._geo_fallback and not self._geo_failed:
                return CurbDetectResult(False, fit.confidence if fit else raw.confidence, [], reject_reason="no_curb_geometry")
            # fallback_to_legacy, or the new code raised: continue with the old contour below
        h, w = bgr.shape[:2]
        contour = refine_contour(
            list(raw.contour),
            w,
            h,
            min_area=int(self._det_cfg.get("min_contour_area", 20)),
            simplify_epsilon=float(self._det_cfg.get("simplify_epsilon", 2.0)),
            max_jump_px=float(self._det_cfg.get("max_point_jump_px", 80.0)),
        )
        conf_th = float(self._det_cfg.get("confidence_threshold", 0.12))
        if len(contour) < 2 or raw.confidence < conf_th:
            return CurbDetectResult(False, raw.confidence, [], reject_reason="below_threshold")
        return CurbDetectResult(True, raw.confidence, contour)
