"""Optional obstacle / object detection, independent of the curb pipeline.

Two sources, both optional and both fail-safe (any error -> empty list, curb detection is never affected):

1. ``yolo``      : a YOLO-style ONNX detector (YOLOv5/YOLOv8/YOLO11 export, COCO classes by default) run with onnxruntime.
2. ``road_holes``: model-free fallback that reuses the road-segmentation output you already compute. Any sizeable
                   non-road blob that sits INSIDE the road region (surrounded by road) is reported as an obstacle.

Enable in config under ``vision.obstacles`` (see config.obstacles.example.yaml). Default is disabled.
"""
from __future__ import annotations

import atexit
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


@dataclass
class Obstacle:
    label: str
    confidence: float
    bbox: List[int]  # x0, y0, x1, y1 in camera pixels
    source: str = "yolo"  # yolo | road_holes
    extra: Dict[str, Any] = field(default_factory=dict)  # distance fields etc.

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "class": "OBSTACLE",
            "label": self.label,
            "confidence": round(min(1.0, max(0.0, self.confidence)), 4),
            "bbox": [int(v) for v in self.bbox],
            "source": self.source,
        }
        d.update(self.extra)
        return d


@dataclass
class ObstacleResult:
    obstacles: List[Obstacle] = field(default_factory=list)
    error: str = ""


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def road_hole_obstacles(
    cls_map: np.ndarray,
    orig_w: int,
    orig_h: int,
    min_area_frac: float = 0.002,
    max_area_frac: float = 0.25,
    road_ring_frac: float = 0.55,
    roi_top: float = 0.35,
) -> List[Obstacle]:
    """Non-road blobs surrounded by road in the segmentation class map (model-size H x W, ADAS classes)."""
    h, w = cls_map.shape
    road = (cls_map == 1).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    road_c = cv2.morphologyEx(road, cv2.MORPH_CLOSE, k)
    nonroad = ((road_c == 0) & (cls_map != 2)).astype(np.uint8)  # curb class handled by the curb pipeline
    nonroad[: int(h * roi_top), :] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(nonroad, connectivity=8)
    out: List[Obstacle] = []
    sx, sy = orig_w / w, orig_h / h
    area_total = float(h * w)
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        frac = area / area_total
        if frac < min_area_frac or frac > max_area_frac:
            continue
        # a real obstacle on the road is enclosed by road on (almost) every side; road boundaries / sky / buildings are not
        if x <= 0 or x + bw >= w or y <= 0:
            continue  # touches left/right/top image border -> part of the scene, not an object on the road
        m = 6
        sides = [
            road_c[max(0, y - m) : y, x : x + bw],                      # above
            road_c[y + bh : min(h, y + bh + m), x : x + bw],            # below (empty if blob touches the bottom)
            road_c[y : y + bh, max(0, x - m) : x],                      # left
            road_c[y : y + bh, x + bw : min(w, x + bw + m)],            # right
        ]
        fracs = [float(sd.mean()) for sd in sides if sd.size > 0]
        touches_bottom = (y + bh) >= h
        good = sum(1 for f in fracs if f >= 0.5)
        need = 3 if touches_bottom else 4
        if len(fracs) < need or good < need:
            continue
        road_in_ring = float(np.mean(fracs))
        conf = float(np.clip(road_in_ring, 0.0, 1.0)) * 0.6  # heuristic, deliberately capped
        out.append(
            Obstacle(
                "obstacle",
                conf,
                [int(x * sx), int(y * sy), int(min(w, x + bw) * sx), int(min(h, y + bh) * sy)],
                "road_holes",
            )
        )
    return out


def _inter_over_small(a: Sequence[float], b: Sequence[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / small if small > 0 else 0.0


VEHICLE_DEFAULT = ("car", "truck", "bus")


def _group(label: str, vehicles: Sequence[str] = VEHICLE_DEFAULT) -> str:
    """car / truck / bus are one group: YOLO often gives the same vehicle two of these labels."""
    return "vehicle" if label.lower() in vehicles else label.lower()


@dataclass
class _Track:
    tid: int
    bbox: List[float]
    conf: float
    label: str
    source: str
    first_ms: float
    last_ms: float
    hits: int = 1
    img_w: int = 0
    img_h: int = 0
    votes: Dict[str, float] = field(default_factory=dict)


class ObstacleTracker:
    """Per-camera tracking so boxes do not flicker.

    * hysteresis : a NEW track needs confidence >= conf_start; an existing track survives down to the detector threshold.
    * confirm    : a track is shown after confirm_hits sightings, or at once when conf >= conf_instant.
    * hold       : a track that is not seen stays visible for hold_ms (a missed frame does not make it vanish).
    * smoothing  : the box moves only part of the way to each new detection (smooth), so it does not jitter.
    * label vote : the label with the most accumulated confidence wins (no car / truck / bus flip-flopping).
    """

    def __init__(self, cfg: Optional[Dict[str, Any]] = None, vehicles: Sequence[str] = VEHICLE_DEFAULT) -> None:
        cfg = cfg or {}
        self.conf_start = float(cfg.get("conf_start", 0.40))
        self.conf_instant = float(cfg.get("conf_instant", 0.60))
        self.confirm_hits = max(1, int(cfg.get("confirm_hits", 2)))
        self.hold_ms = float(cfg.get("hold_ms", 2500))
        self.alpha = min(1.0, max(0.05, float(cfg.get("smooth", 0.6))))
        self.iou_match = float(cfg.get("iou_match", 0.25))
        self.vehicles = tuple(v.lower() for v in vehicles)
        self.tracks: Dict[str, List[_Track]] = {}
        self._next = 1

    def update(self, cam: str, dets: Sequence[Obstacle], now_ms: float, img_w: int, img_h: int) -> None:
        tr = self.tracks.setdefault(cam, [])
        pairs = []
        for ti, t in enumerate(tr):
            for di, d in enumerate(dets):
                if _group(t.label, self.vehicles) != _group(d.label, self.vehicles):
                    continue
                confirmed = t.hits >= self.confirm_hits or t.conf >= self.conf_instant
                if not confirmed and d.confidence < self.conf_start:
                    continue  # a not-yet-confirmed object needs a second STRONG sighting (no ghost from one weak blip)
                iou = _iou(t.bbox, d.bbox)
                if iou >= self.iou_match:
                    pairs.append((iou, ti, di))
        pairs.sort(reverse=True)
        used_t, used_d = set(), set()
        for _iou_v, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            t, d = tr[ti], dets[di]
            a = self.alpha
            t.bbox = [a * float(n) + (1 - a) * float(o) for n, o in zip(d.bbox, t.bbox)]
            t.conf = 0.5 * t.conf + 0.5 * d.confidence
            t.votes = {k: v * 0.7 for k, v in t.votes.items()}
            t.votes[d.label] = t.votes.get(d.label, 0.0) + d.confidence
            t.label = max(t.votes, key=t.votes.get)
            t.hits += 1
            t.last_ms = now_ms
            t.img_w, t.img_h = img_w, img_h
        for di, d in enumerate(dets):  # unmatched detections: only a confident one may start a new track
            if di in used_d or d.confidence < self.conf_start:
                continue
            tr.append(
                _Track(
                    self._next, [float(v) for v in d.bbox], d.confidence, d.label, d.source, now_ms, now_ms,
                    1, img_w, img_h, {d.label: d.confidence},
                )
            )
            self._next += 1
        self.tracks[cam] = [t for t in tr if now_ms - t.last_ms <= self.hold_ms]

    def active(self, now_ms: float) -> List[Tuple[str, _Track]]:
        out: List[Tuple[str, _Track]] = []
        for cam, tr in self.tracks.items():
            for t in tr:
                if now_ms - t.last_ms > self.hold_ms:
                    continue
                if t.hits >= self.confirm_hits or t.conf >= self.conf_instant:
                    out.append((cam, t))
        return out


def merge_seam_duplicates(
    obstacles: List[Dict[str, Any]],
    cams: Dict[str, Any],
    edge_px: float = 12.0,
    gap_px: float = 24.0,
    min_y_overlap: float = 0.3,
    vehicles: Sequence[str] = VEHICLE_DEFAULT,
) -> List[Dict[str, Any]]:
    """Same object seen by two neighbouring cameras (cut at the seam of the panorama): keep only the more confident box.

    Needs ``bboxPanorama`` on the obstacles and ``cams`` = meta["cameras"] ({name: {x, w, ...}}). Objects that are not clipped at
    a seam, or have different types, are never merged.
    """
    strips: Dict[str, Tuple[float, float]] = {}
    for c, v in (cams or {}).items():
        try:
            strips[str(c).lower()] = (float(v["x"]), float(v["x"]) + float(v["w"]))
        except Exception:
            continue

    def ok(o: Dict[str, Any]) -> bool:
        return o.get("bboxPanorama") is not None and str(o.get("camera", "")).lower() in strips

    drop: set = set()
    for i, a in enumerate(obstacles):
        for j, b in enumerate(obstacles):
            if i == j or i in drop or j in drop or not ok(a) or not ok(b):
                continue
            ca, cb = str(a["camera"]).lower(), str(b["camera"]).lower()
            if ca == cb:
                continue
            ba, bb = a["bboxPanorama"], b["bboxPanorama"]
            if not (ba[2] >= strips[ca][1] - edge_px and bb[0] <= strips[cb][0] + edge_px):  # a clipped right, b clipped left
                continue
            if strips[cb][0] > strips[ca][1] + gap_px or bb[0] > ba[2] + gap_px:             # strips / boxes must meet
                continue
            if _group(str(a.get("label", "")), vehicles) != _group(str(b.get("label", "")), vehicles):
                continue
            ov = max(0.0, min(ba[3], bb[3]) - max(ba[1], bb[1])) / max(1e-6, min(ba[3] - ba[1], bb[3] - bb[1]))
            if ov < min_y_overlap:
                continue
            drop.add(j if float(a.get("confidence", 0)) >= float(b.get("confidence", 0)) else i)
    return [o for k, o in enumerate(obstacles) if k not in drop]


def estimate_distance(
    bbox: Sequence[float],
    img_w: int,
    img_h: int,
    camera: str,
    cal: Any,
    ph: Optional[Dict[str, Any]] = None,
    max_metric_m: float = 60.0,
) -> Dict[str, Any]:
    """Distance of the point where the obstacle touches the ground (bottom-centre of its box).

    1) METRIC   : camera calibration valid -> ray / ground-plane intersection (same maths as the curb distance).
                  distanceValid=True, distanceEstimated=False.
    2) ESTIMATE : otherwise the SAME linear image-row -> metres placeholder Java uses for curbs (CurbVision.rowToMetres).
                  distanceValid=False, distanceEstimated=True (the viewer shows "~"); capped at far_m (viewer shows ">").
    """
    u = (float(bbox[0]) + float(bbox[2])) / 2.0
    v = float(bbox[3])
    try:
        if cal is not None and getattr(cal, "valid", False) and img_w > 0 and img_h > 0:
            from curb_distance_estimator import ray_ground_intersection

            res = ray_ground_intersection(cal, u * cal.width / img_w, v * cal.height / img_h)
            if res.valid and 0.0 < res.distance_m <= max_metric_m:
                return {
                    "distanceM": round(float(res.distance_m), 2),
                    "distanceValid": True,
                    "distanceEstimated": False,
                    "distanceCapped": False,
                    "distanceType": "GROUND_PLANE_RANGE",
                    "longitudinalM": round(float(res.longitudinal_m), 2),
                    "lateralM": round(float(res.lateral_m), 2),
                }
    except Exception:
        pass  # fall through to the placeholder
    ph = ph or {}
    per = (ph.get("per_camera") or {}).get(camera, {}) or {}

    def pick(key: str, default: float) -> float:
        val = per.get(key, ph.get(key))
        return float(val) if val is not None else default

    r0 = pick("row_at_0m", img_h * 0.97)
    rf = pick("row_at_far", img_h * 0.40)
    far = pick("far_m", 3.0)
    if abs(r0 - rf) < 1e-6 or far <= 0:
        return {"distanceM": None, "distanceValid": False, "distanceEstimated": False}
    d = (r0 - v) / (r0 - rf) * far
    capped = d >= far
    d = max(0.0, min(far, d))
    return {
        "distanceM": round(d, 2),
        "distanceValid": False,
        "distanceEstimated": True,
        "distanceCapped": bool(capped),
        "distanceType": "ROW_PLACEHOLDER",
    }


class ObstacleDetector:
    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg or {}
        self.enabled = bool(self.cfg.get("enabled", False))
        self.sources = [str(s).lower() for s in self.cfg.get("sources", ["yolo"])]
        self.conf_th = float(self.cfg.get("confidence_threshold", 0.35))
        self.iou_th = float(self.cfg.get("nms_iou", 0.5))
        self.max_det = int(self.cfg.get("max_detections", 20))
        self.min_box_px = int(self.cfg.get("min_box_px", 12))
        self.names: List[str] = list(self.cfg.get("class_names") or COCO_NAMES)
        allow = self.cfg.get("allowed_classes")  # None -> every class
        self.allowed = {str(a).lower() for a in allow} if allow else None
        cams = self.cfg.get("cameras")
        self.cameras = {str(c).lower() for c in cams} if cams else None  # None -> all cameras
        self.placeholder: Dict[str, Any] = dict(self.cfg.get("placeholder_distance") or {})
        self.calibrations: Dict[str, Any] = {}  # set by service.py: camera -> CameraCalibration
        self.hole_hits = int(self.cfg.get("hole_confirm_hits", 2))
        self.hole_window = max(self.hole_hits, int(self.cfg.get("hole_confirm_window", 3)))
        self._hole_hist: Dict[str, List[List[List[int]]]] = {}
        self._hole_fid: Dict[str, Any] = {}
        self.vehicle_classes = tuple(str(v).lower() for v in (self.cfg.get("vehicle_classes") or VEHICLE_DEFAULT))
        self.vehicle_iou = float(self.cfg.get("vehicle_nms_iou", 0.45))   # car/truck/bus boxes this overlapped = the same vehicle
        self.contain_thr = float(self.cfg.get("vehicle_contain", 0.85))   # a vehicle box this far inside another one = part of it
        self.max_report_m = self.cfg.get("max_report_distance_m")          # None = report every distance
        self.async_mode = bool(self.cfg.get("async_worker", True))
        self.tracker = ObstacleTracker(self.cfg.get("track") or {}, self.vehicle_classes)
        self._tlock = threading.Lock()
        self._cv = threading.Condition()
        self._pending: Dict[str, tuple] = {}
        self._last_run: Dict[str, float] = {}
        self._last_fid_done: Dict[str, Any] = {}
        self._thread: Optional[threading.Thread] = None
        self._stop_evt = threading.Event()
        self._dump_n = 0
        self._dump_files: "deque[Path]" = deque()
        self._sess = None
        self._in_name = ""
        self._in_w = int(self.cfg.get("input_width", 640))
        self._in_h = int(self.cfg.get("input_height", 640))
        self.load_error = ""
        if self.enabled and "yolo" in self.sources:
            self._load_yolo()

    def _load_yolo(self) -> None:
        try:
            import onnxruntime as ort

            p = Path(self.cfg.get("onnx_path", "models/yolo_obstacle.onnx"))
            if not p.is_absolute():
                p = ROOT / p
            if not p.exists():
                self.load_error = f"missing obstacle model {p}"
                print("[vision] obstacles:", self.load_error, "(yolo source disabled)")
                return
            so = ort.SessionOptions()
            if int(self.cfg.get("threads", 0)) > 0:  # leave CPU cores for the curb model (0 = onnxruntime default)
                so.intra_op_num_threads = int(self.cfg["threads"])
            self._sess = ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])
            inp = self._sess.get_inputs()[0]
            self._in_name = inp.name
            shp = inp.shape
            if len(shp) == 4 and isinstance(shp[2], int) and isinstance(shp[3], int):
                self._in_h, self._in_w = int(shp[2]), int(shp[3])
        except Exception as exc:  # never let this break the curb service
            self._sess = None
            self.load_error = str(exc)
            print("[vision] obstacles: yolo load failed:", exc)

    # ---- YOLO ----------------------------------------------------------------------------------------------
    def _run_yolo(self, bgr: np.ndarray) -> List[Obstacle]:
        if self._sess is None:
            return []
        oh, ow = bgr.shape[:2]
        scale = min(self._in_w / ow, self._in_h / oh)
        nw, nh = int(round(ow * scale)), int(round(oh * scale))
        resized = cv2.resize(bgr, (nw, nh))
        canvas = np.full((self._in_h, self._in_w, 3), 114, dtype=np.uint8)
        px, py = (self._in_w - nw) // 2, (self._in_h - nh) // 2
        canvas[py : py + nh, px : px + nw] = resized
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self._sess.run(None, {self._in_name: blob})[0]
        out = np.squeeze(out, 0) if out.ndim == 3 else out
        # YOLOv8/11: (4+nc, N) -> transpose; YOLOv5: (N, 5+nc) already
        nc = len(self.names)
        if out.ndim == 2 and out.shape[0] in (4 + nc, 5 + nc) and out.shape[1] not in (4 + nc, 5 + nc):
            out = out.T  # (4+nc, N) -> (N, 4+nc)
        if out.ndim == 2 and out.shape[1] == 6 and nc != 1:  # NMS already inside the model: x0,y0,x1,y1,score,class
            res6: List[Obstacle] = []
            for row in out:
                sc = float(row[4])
                if sc < self.conf_th:
                    continue
                x0 = max(0.0, min(ow - 1.0, (float(row[0]) - px) / scale))
                y0 = max(0.0, min(oh - 1.0, (float(row[1]) - py) / scale))
                x1 = max(0.0, min(ow - 1.0, (float(row[2]) - px) / scale))
                y1 = max(0.0, min(oh - 1.0, (float(row[3]) - py) / scale))
                cid = int(row[5])
                label = self.names[cid] if 0 <= cid < len(self.names) else str(cid)
                if (x1 - x0) < self.min_box_px or (y1 - y0) < self.min_box_px:
                    continue
                if self.allowed is not None and label.lower() not in self.allowed:
                    continue
                res6.append(Obstacle(label, sc, [int(x0), int(y0), int(x1), int(y1)], "yolo"))
            return res6[: self.max_det]
        has_obj = out.shape[1] == 5 + nc
        boxes, scores, cls_ids = [], [], []
        for row in out:
            if has_obj:
                cls_scores = row[5:] * row[4]
            else:
                cls_scores = row[4:]
            cid = int(np.argmax(cls_scores))
            sc = float(cls_scores[cid])
            if sc < self.conf_th:
                continue
            cx, cy, bw, bh = (float(v) for v in row[:4])
            x0 = (cx - bw / 2 - px) / scale
            y0 = (cy - bh / 2 - py) / scale
            x1 = (cx + bw / 2 - px) / scale
            y1 = (cy + bh / 2 - py) / scale
            x0, x1 = max(0.0, min(ow - 1.0, x0)), max(0.0, min(ow - 1.0, x1))
            y0, y1 = max(0.0, min(oh - 1.0, y0)), max(0.0, min(oh - 1.0, y1))
            if (x1 - x0) < self.min_box_px or (y1 - y0) < self.min_box_px:
                continue
            boxes.append([x0, y0, x1, y1])
            scores.append(sc)
            cls_ids.append(cid)
        veh_ids = {k for k, n in enumerate(self.names) if n.lower() in self.vehicle_classes}

        def duplicate(i: int, k: int) -> bool:  # is box i (lower score) the same object as the kept box k?
            iou = _iou(boxes[i], boxes[k])
            if cls_ids[i] == cls_ids[k] and iou >= self.iou_th:
                return True
            if cls_ids[i] in veh_ids and cls_ids[k] in veh_ids:  # car / truck / bus on one vehicle, or a wheel/part of it
                return iou >= self.vehicle_iou or _inter_over_small(boxes[i], boxes[k]) >= self.contain_thr
            return False

        keep: List[int] = []
        for i in sorted(range(len(scores)), key=lambda j: -scores[j]):
            if not any(duplicate(i, k) for k in keep):
                keep.append(i)
            if len(keep) >= self.max_det:
                break
        res: List[Obstacle] = []
        for i in keep:
            label = self.names[cls_ids[i]] if cls_ids[i] < len(self.names) else str(cls_ids[i])
            if self.allowed is not None and label.lower() not in self.allowed:
                continue
            res.append(Obstacle(label, scores[i], [int(v) for v in boxes[i]], "yolo"))
        return res

    # ---- helpers ---------------------------------------------------------------------------------------------
    def _confirm_holes(self, cam: str, holes: List[Obstacle], frame_id: Any) -> List[Obstacle]:
        """road_holes is a weak heuristic: only keep a blob that shows up again in the same place in recent frames."""
        if self.hole_hits <= 1:
            return holes
        hist = self._hole_hist.setdefault(cam, [])
        if frame_id is None or frame_id != self._hole_fid.get(cam):
            hist.append([h.bbox for h in holes])
            del hist[: -self.hole_window]
            self._hole_fid[cam] = frame_id
        out = []
        for h in holes:
            n = 1 + sum(1 for prev in hist[:-1] if any(_iou(h.bbox, b) >= 0.3 for b in prev))
            if n >= self.hole_hits:
                out.append(h)
        return out

    def _debug_dump(self, bgr: np.ndarray, cam: str, obs: List[Obstacle], frame_id: Any) -> None:
        d = self.cfg.get("debug_dir")
        if not d or not obs:
            return
        self._dump_n += 1
        if self._dump_n % max(1, int(self.cfg.get("debug_every", 10))):
            return
        try:
            folder = Path(d) if Path(d).is_absolute() else ROOT / d
            folder.mkdir(parents=True, exist_ok=True)
            img = bgr.copy()
            for o in obs:
                x0, y0, x1, y1 = (int(v) for v in o.bbox)
                cv2.rectangle(img, (x0, y0), (x1, y1), (0, 138, 255), 2)
                dm = o.extra.get("distanceM")
                mark = ">" if o.extra.get("distanceCapped") else ("" if o.extra.get("distanceValid") else "~")
                tag = o.label + (f" {mark}{dm:.1f}m" if dm is not None else "") + f" {o.confidence:.2f} [{o.source}]"
                cv2.putText(img, tag, (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 138, 255), 1, cv2.LINE_AA)
            path = folder / f"{cam}_{frame_id if frame_id is not None else self._dump_n}.jpg"
            cv2.imwrite(str(path), img)
            self._dump_files.append(path)
            while len(self._dump_files) > int(self.cfg.get("debug_max_files", 200)):
                try:
                    self._dump_files.popleft().unlink()
                except Exception:
                    pass
        except Exception as exc:
            print("[vision] obstacles debug dump failed:", exc)

    # ---- public --------------------------------------------------------------------------------------------
    def detect_raw(
        self,
        bgr: np.ndarray,
        camera: str,
        road_cls_map: Optional[np.ndarray] = None,
        frame_id: Any = None,
    ) -> ObstacleResult:
        """One picture -> boxes (no distance, no tracking)."""
        if not self.enabled or bgr is None or bgr.size == 0:
            return ObstacleResult()
        if self.cameras is not None and camera.lower() not in self.cameras:
            return ObstacleResult()
        res = ObstacleResult()
        oh, ow = bgr.shape[:2]
        try:
            if "yolo" in self.sources:
                res.obstacles.extend(self._run_yolo(bgr))
        except Exception as exc:
            res.error = f"yolo: {exc}"
        try:
            if "road_holes" in self.sources and road_cls_map is not None:
                found = road_hole_obstacles(
                    road_cls_map,
                    ow,
                    oh,
                    min_area_frac=float(self.cfg.get("hole_min_area_frac", 0.004)),
                    max_area_frac=float(self.cfg.get("hole_max_area_frac", 0.25)),
                )
                found = self._confirm_holes(camera.lower(), found, frame_id)
                for h in found:  # skip holes already explained by a YOLO box
                    if all(_iou(h.bbox, o.bbox) < 0.3 for o in res.obstacles):
                        res.obstacles.append(h)
        except Exception as exc:
            res.error = (res.error + "; " if res.error else "") + f"road_holes: {exc}"
        res.obstacles = res.obstacles[: self.max_det]
        return res

    def detect(
        self,
        bgr: np.ndarray,
        camera: str,
        road_cls_map: Optional[np.ndarray] = None,
        frame_id: Any = None,
    ) -> ObstacleResult:
        """One picture -> boxes + distance (stateless; used by check_obstacles.py and the tests)."""
        res = self.detect_raw(bgr, camera, road_cls_map, frame_id)
        if not res.obstacles:
            return res
        oh, ow = bgr.shape[:2]
        for o in res.obstacles:  # distance of the ground-contact point
            try:
                o.extra.update(
                    estimate_distance(o.bbox, ow, oh, camera.lower(), self.calibrations.get(camera.lower()), self.placeholder)
                )
            except Exception as exc:
                res.error = (res.error + "; " if res.error else "") + f"distance: {exc}"
        self._debug_dump(bgr, camera.lower(), res.obstacles, frame_id)
        return res

    # ---- tracked output (what the service uses) ---------------------------------------------------------------
    def _process(self, cam: str, bgr: np.ndarray, cls_map: Optional[np.ndarray], frame_id: Any, now_ms: Optional[float]) -> None:
        if frame_id is not None and self._last_fid_done.get(cam) == frame_id:
            return  # same picture again: not a new observation
        self._last_fid_done[cam] = frame_id
        t0 = time.time() * 1000.0 if now_ms is None else now_ms
        res = self.detect_raw(bgr, cam, cls_map, frame_id)
        if res.error:
            print(f"[vision] obstacles {cam}: {res.error}")
        oh, ow = bgr.shape[:2]
        with self._tlock:
            self.tracker.update(cam, res.obstacles, t0, ow, oh)
        if self.cfg.get("debug_dir"):
            self._debug_dump(bgr, cam, [self._to_obstacle(c, t) for c, t in self._active(t0) if c == cam], frame_id)

    def _active(self, now_ms: float) -> List[Tuple[str, _Track]]:
        with self._tlock:
            return [(c, t) for c, t in self.tracker.active(now_ms)]

    def _to_obstacle(self, cam: str, t: _Track) -> Obstacle:
        bbox = [int(round(v)) for v in t.bbox]
        o = Obstacle(t.label, t.conf, bbox, t.source)
        o.extra.update(estimate_distance(bbox, t.img_w, t.img_h, cam, self.calibrations.get(cam), self.placeholder))
        return o

    def submit(
        self,
        camera: str,
        bgr: np.ndarray,
        road_cls_map: Optional[np.ndarray] = None,
        frame_id: Any = None,
        now_ms: Optional[float] = None,
    ) -> None:
        """Give the newest picture of a camera to the obstacle detector. async_worker: returns at once (a background thread
        does the YOLO work, newest picture per camera wins); otherwise the picture is processed right here."""
        if not self.enabled or bgr is None or bgr.size == 0:
            return
        cam = camera.lower()
        if self.cameras is not None and cam not in self.cameras:
            return
        if not self.async_mode:
            self._process(cam, bgr, road_cls_map, frame_id, now_ms)
            return
        with self._cv:
            self._pending[cam] = (bgr, road_cls_map, frame_id, now_ms)
            if self._thread is None or not self._thread.is_alive():
                self._stop_evt.clear()
                self._thread = threading.Thread(target=self._worker, name="obstacle-worker", daemon=True)
                self._thread.start()
                atexit.register(self.stop)
            self._cv.notify()

    def _worker(self) -> None:
        while not self._stop_evt.is_set():
            with self._cv:
                while not self._pending and not self._stop_evt.is_set():
                    self._cv.wait(timeout=0.5)
                if self._stop_evt.is_set():
                    return
                cam = min(self._pending, key=lambda c: self._last_run.get(c, 0.0))  # camera waiting longest first
                item = self._pending.pop(cam)
            try:
                self._process(cam, *item)
            except Exception as exc:  # the worker must never die
                print(f"[vision] obstacles worker {cam}:", exc)
            self._last_run[cam] = time.monotonic()

    def stop(self) -> None:
        """Finish the picture in progress and stop the worker (called automatically at exit, so Ctrl+C is clean)."""
        self._stop_evt.set()
        with self._cv:
            self._cv.notify_all()
        th = self._thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=5.0)

    def snapshot(self, now_ms: Optional[float] = None) -> List[Dict[str, Any]]:
        """Current stable obstacles of all cameras (camera pixels + distance), ready for the JSON envelope."""
        if not self.enabled:
            return []
        t = time.time() * 1000.0 if now_ms is None else now_ms
        out: List[Dict[str, Any]] = []
        for cam, tr in self._active(t):
            o = self._to_obstacle(cam, tr)
            dm = o.extra.get("distanceM")
            if self.max_report_m is not None and dm is not None and (o.extra.get("distanceCapped") or dm > float(self.max_report_m)):
                continue
            d = o.to_dict()
            d.update(
                {
                    "camera": cam,
                    "trackId": tr.tid,
                    "hits": tr.hits,
                    "ageMs": int(max(0.0, t - tr.last_ms)),
                    "imageWidth": tr.img_w,
                    "imageHeight": tr.img_h,
                }
            )
            out.append(d)
        out.sort(key=lambda d: d["trackId"])
        return out
