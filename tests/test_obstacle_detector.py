import numpy as np

from detection_schema import envelope
from obstacle_detector import ObstacleDetector, road_hole_obstacles


def test_disabled_by_default_returns_nothing():
    det = ObstacleDetector({})
    assert det.enabled is False
    assert det.detect(np.zeros((360, 640, 3), np.uint8), "front").obstacles == []


def test_road_hole_found_inside_road():
    cls = np.zeros((128, 224), np.uint8)
    cls[40:, :] = 1                  # road
    cls[80:100, 100:130] = 0         # box lying on the road
    obs = road_hole_obstacles(cls, 640, 360)
    assert len(obs) == 1
    x0, y0, x1, y1 = obs[0].bbox
    assert 0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 360


def test_road_boundary_is_not_obstacle():
    cls = np.zeros((128, 224), np.uint8)
    cls[40:, 60:] = 1                # plain road with non-road on the left edge
    assert road_hole_obstacles(cls, 640, 360) == []


def test_missing_model_does_not_raise():
    det = ObstacleDetector({"enabled": True, "sources": ["yolo"], "onnx_path": "models/nope.onnx"})
    assert det.detect(np.zeros((360, 640, 3), np.uint8), "front").obstacles == []


def test_envelope_unchanged_without_obstacles():
    assert "obstacles" not in envelope(1, 2, 100, 50, [])
    assert envelope(1, 2, 100, 50, [], obstacles=[{"class": "OBSTACLE"}])["obstacles"]


# ---------------------------------------------------------------- v2: YOLO decode, distance, temporal confirm
class _FakeSess:
    def __init__(self, out):
        self.out = out

    def get_inputs(self):
        class I:
            name = "images"
            shape = [1, 3, 640, 640]

        return [I()]

    def run(self, _o, _f):
        return [self.out]


def _yolo(layout):
    det = ObstacleDetector({"enabled": True, "sources": ["yolo"], "confidence_threshold": 0.4, "allowed_classes": ["person", "car"]})
    det._sess, det._in_name = _FakeSess(None), "images"
    nc = 80
    # frame 640x360 -> letterboxed into 640x640 (scale 1, pad_y 140). Person box in frame px: 100,150 - 180,300
    cx, cy, w, h = (100 + 180) / 2, (150 + 300) / 2 + 140, 80, 150
    if layout == "v8":      # (1, 4+nc, N)
        a = np.zeros((1, 4 + nc, 3), np.float32)
        a[0, :4, 0] = [cx, cy, w, h]; a[0, 4 + 0, 0] = 0.9           # class 0 = person
        a[0, :4, 1] = [400, 400, 60, 60]; a[0, 4 + 5, 1] = 0.9       # class 5 = bus (not in allowed)
        a[0, :4, 2] = [10, 10, 5, 5]; a[0, 4 + 2, 2] = 0.1           # below threshold
    elif layout == "v5":    # (1, N, 5+nc)
        a = np.zeros((1, 3, 5 + nc), np.float32)
        a[0, 0, :5] = [cx, cy, w, h, 0.95]; a[0, 0, 5] = 0.95
        a[0, 1, :5] = [400, 400, 60, 60, 0.9]; a[0, 1, 5 + 5] = 0.9
    else:                   # (1, N, 6) NMS inside the model
        a = np.zeros((1, 2, 6), np.float32)
        a[0, 0] = [100, 150 + 140, 180, 300 + 140, 0.9, 0]
        a[0, 1] = [0, 0, 0, 0, 0.0, 0]
    det._sess.out = a
    return det


def test_yolo_layouts_decode_and_map_back_to_frame():
    for lay in ("v8", "v5", "nms"):
        obs = _yolo(lay).detect(np.zeros((360, 640, 3), np.uint8), "front").obstacles
        assert len(obs) == 1, lay
        assert obs[0].label == "person" and obs[0].source == "yolo"
        x0, y0, x1, y1 = obs[0].bbox
        assert abs(x0 - 100) <= 2 and abs(y0 - 150) <= 2 and abs(x1 - 180) <= 2 and abs(y1 - 300) <= 2, (lay, obs[0].bbox)


def _cal(h=1.0):
    from calibration_loader import CameraCalibration, R_MOUNT_OPENCV_WP5

    return CameraCalibration("front", True, 640, 360, 320.0, 320.0, 320.0, 180.0,
                             np.array([0.0, 0.0, h]), R_MOUNT_OPENCV_WP5.copy())


def test_metric_distance_matches_geometry():
    from obstacle_detector import estimate_distance

    # camera 1.0 m above the road looking forward: pixel 160 px below the principal point -> tan = 0.5 -> 2.0 m ahead
    r = estimate_distance([300, 200, 340, 340], 640, 360, "front", _cal(1.0))
    assert r["distanceValid"] is True and r["distanceEstimated"] is False
    assert abs(r["distanceM"] - 2.0) < 0.05 and abs(r["longitudinalM"] - 2.0) < 0.05 and abs(r["lateralM"]) < 0.05


def test_metric_distance_scales_with_frame_size():
    from obstacle_detector import estimate_distance

    a = estimate_distance([300, 200, 340, 340], 640, 360, "front", _cal(1.0))
    b = estimate_distance([150, 100, 170, 170], 320, 180, "front", _cal(1.0))   # same scene at half resolution
    assert abs(a["distanceM"] - b["distanceM"]) < 0.05


def test_placeholder_distance_when_not_calibrated():
    from obstacle_detector import estimate_distance

    near = estimate_distance([0, 0, 10, 349], 640, 360, "front", None)           # row ~0.97*h -> 0 m
    mid = estimate_distance([0, 0, 10, 247], 640, 360, "front", None)            # halfway between 0.97h and 0.40h -> ~1.5 m
    far = estimate_distance([0, 0, 10, 100], 640, 360, "front", None)            # above far row -> capped
    assert near["distanceM"] < 0.1 and near["distanceValid"] is False and near["distanceEstimated"] is True
    assert abs(mid["distanceM"] - 1.5) < 0.1
    assert far["distanceM"] == 3.0 and far["distanceCapped"] is True
    invalid = _cal(); invalid.valid = False
    assert estimate_distance([0, 0, 10, 247], 640, 360, "front", invalid)["distanceValid"] is False


def test_detect_adds_distance_fields_and_respects_camera_filter():
    det = _yolo("v8"); det.calibrations = {"front": _cal(1.0)}
    o = det.detect(np.zeros((360, 640, 3), np.uint8), "front").obstacles[0].to_dict()
    # contact point (140, 300): 2.67 m ahead and 1.5 m to the LEFT (+y) -> range hypot = 3.06 m
    assert o["distanceValid"] is True and abs(o["distanceM"] - 3.06) < 0.05 and abs(o["lateralM"] - 1.5) < 0.05
    det.cameras = {"rear"}
    assert det.detect(np.zeros((360, 640, 3), np.uint8), "front").obstacles == []


def test_road_holes_need_confirmation_in_repeated_frames():
    cls = np.zeros((128, 224), np.uint8); cls[40:, :] = 1; cls[80:100, 100:130] = 0
    det = ObstacleDetector({"enabled": True, "sources": ["road_holes"], "hole_min_area_frac": 0.002})
    img = np.zeros((360, 640, 3), np.uint8)
    assert det.detect(img, "front", cls, frame_id=1).obstacles == []            # first sighting: not trusted yet
    assert det.detect(img, "front", cls, frame_id=1).obstacles == []            # same frame again: still one sighting
    assert len(det.detect(img, "front", cls, frame_id=2).obstacles) == 1        # seen again in the next frame: confirmed
    assert det.detect(img, "front", np.where(cls == 0, 1, 1).astype(np.uint8), frame_id=3).obstacles == []   # gone -> gone


# ---------------------------------------------------------------- v4: tracking (no flicker), vehicle NMS, seam merge, worker
def _obs(label, conf, box):
    from obstacle_detector import Obstacle

    return Obstacle(label, conf, list(box), "yolo")


def _tr(**kw):
    from obstacle_detector import ObstacleTracker

    return ObstacleTracker(kw)


def _shown(trk, t):
    return [x for _c, x in trk.active(t)]


def test_tracker_hysteresis_confirm_and_hold():
    trk = _tr(conf_start=0.40, conf_instant=0.70, confirm_hits=2, hold_ms=2500)
    box = [100, 100, 200, 200]
    trk.update("front", [_obs("car", 0.30, box)], 0, 640, 360)       # too weak to START a track
    assert _shown(trk, 0) == []
    trk.update("front", [_obs("car", 0.45, box)], 1000, 640, 360)    # starts, but needs a 2nd STRONG sighting
    assert _shown(trk, 1000) == []
    trk.update("front", [_obs("car", 0.43, box)], 2000, 640, 360)    # 2nd strong sighting -> confirmed
    assert len(_shown(trk, 2000)) == 1
    trk.update("front", [_obs("car", 0.27, box)], 3000, 640, 360)    # a confirmed object survives weak sightings (no blinking)
    assert len(_shown(trk, 3000)) == 1 and _shown(trk, 3000)[0].hits == 3
    trk.update("front", [], 4000, 640, 360)                          # missed frames: still shown ...
    trk.update("front", [], 5000, 640, 360)
    assert len(_shown(trk, 5000)) == 1
    trk.update("front", [], 5600, 640, 360)                          # ... until hold_ms (2500) after the last sighting
    assert _shown(trk, 5600) == []


def test_tracker_one_weak_blip_never_becomes_a_ghost():
    trk = _tr(conf_start=0.40, conf_instant=0.70, confirm_hits=2, hold_ms=2500)
    box = [10, 40, 60, 90]
    trk.update("left", [_obs("car", 0.41, box)], 0, 640, 360)        # one blip just above the start threshold
    for i in range(1, 8):                                            # followed by weak sightings only
        trk.update("left", [_obs("car", 0.33, box)], i * 1000, 640, 360)
        assert _shown(trk, i * 1000) == [], i


def test_tracker_instant_for_confident_and_stable_label_and_id():
    trk = _tr(conf_instant=0.70)
    box = [100, 100, 200, 200]
    trk.update("front", [_obs("truck", 0.90, box)], 0, 640, 360)
    assert len(_shown(trk, 0)) == 1                                  # confident -> shown at once
    tid = _shown(trk, 0)[0].tid
    for i, lab in enumerate(["bus", "truck", "car", "truck"], start=1):   # label flips between sightings
        trk.update("front", [_obs(lab, 0.6, [100 + i, 100, 200 + i, 200])], i * 1000, 640, 360)
    t = _shown(trk, 4000)
    assert len(t) == 1 and t[0].tid == tid and t[0].label == "truck"     # same object, same id, majority label
    assert 100 < t[0].bbox[0] < 105                                      # smoothed, not jumping


def test_tracker_person_and_car_not_mixed():
    trk = _tr(conf_instant=0.5)
    trk.update("front", [_obs("car", 0.9, [100, 100, 300, 250])], 0, 640, 360)
    trk.update("front", [_obs("person", 0.9, [120, 110, 180, 250])], 1000, 640, 360)   # overlaps the car box
    labels = sorted(x.label for x in _shown(trk, 1000))
    assert labels == ["car", "person"]


def test_vehicle_nms_one_box_per_vehicle_but_people_kept():
    det = ObstacleDetector({"enabled": True, "sources": ["yolo"], "confidence_threshold": 0.25,
                            "allowed_classes": ["person", "car", "truck", "bus"]})
    nc = 80
    a = np.zeros((1, 4 + nc, 5), np.float32)

    def put(k, cx, cy, w, h, cls, sc):
        a[0, :4, k] = [cx, cy + 140, w, h]
        a[0, 4 + cls, k] = sc

    put(0, 300, 150, 300, 200, 7, 0.60)    # truck  (the real vehicle)
    put(1, 301, 150, 300, 200, 2, 0.44)    # car on the SAME box        -> duplicate, dropped
    put(2, 400, 180, 60, 60, 2, 0.55)      # "car" = a wheel INSIDE the truck box -> part of it, dropped
    put(3, 250, 200, 40, 90, 0, 0.80)      # person standing in front of the truck -> must stay
    det._sess, det._in_name = _FakeSess(a), "images"
    obs = det.detect(np.zeros((360, 640, 3), np.uint8), "front").obstacles
    assert sorted(o.label for o in obs) == ["person", "truck"]


def test_seam_merge_same_van_seen_by_two_cameras():
    from obstacle_detector import merge_seam_duplicates

    cams = {"left": {"x": 0, "w": 640}, "front": {"x": 560, "w": 640}, "right": {"x": 1120, "w": 640}}
    truck = {"camera": "left", "label": "truck", "confidence": 0.86, "bboxPanorama": [280, 1, 638, 177]}
    bus = {"camera": "front", "label": "bus", "confidence": 0.62, "bboxPanorama": [560, 1, 795, 163]}
    other = {"camera": "front", "label": "car", "confidence": 0.84, "bboxPanorama": [934, 26, 1097, 123]}   # not at a seam
    out = merge_seam_duplicates([truck, bus, other], cams)
    assert [o["label"] for o in out] == ["truck", "car"]
    # different kind of object at the seam is NOT merged
    person = {"camera": "front", "label": "person", "confidence": 0.9, "bboxPanorama": [560, 40, 600, 170]}
    assert len(merge_seam_duplicates([truck, person], cams)) == 2
    # not clipped at the seam -> not merged
    inner = {"camera": "front", "label": "bus", "confidence": 0.6, "bboxPanorama": [700, 1, 900, 160]}
    assert len(merge_seam_duplicates([truck, inner], cams)) == 2


def test_same_frame_id_is_not_counted_twice_and_snapshot_has_distance():
    det = _yolo("v8"); det.async_mode = False; det.calibrations = {"front": _cal(1.0)}
    img = np.zeros((360, 640, 3), np.uint8)
    det.submit("front", img, None, frame_id=7, now_ms=0)
    det.submit("front", img, None, frame_id=7, now_ms=500)       # same picture again
    tr = det.tracker.tracks["front"][0]
    assert tr.hits == 1
    det.submit("front", img, None, frame_id=8, now_ms=1000)
    snap = det.snapshot(now_ms=1000)
    assert len(snap) == 1 and snap[0]["label"] == "person" and snap[0]["hits"] == 2
    assert snap[0]["distanceValid"] is True and snap[0]["trackId"] == tr.tid and snap[0]["camera"] == "front"


def test_max_report_distance_hides_far_objects():
    img = np.zeros((360, 640, 3), np.uint8)
    for limit, expect in ((1.0, 1), (0.5, 0)):    # placeholder estimate of this person is ~0.72 m
        det = _yolo("v8"); det.async_mode = False; det.max_report_m = limit
        det.submit("front", img, None, frame_id=1, now_ms=0)
        det.submit("front", img, None, frame_id=2, now_ms=1000)
        assert len(det.snapshot(now_ms=1000)) == expect, limit


def test_async_worker_does_not_block_and_delivers():
    import time

    det = _yolo("v8")                              # async_worker defaults to True
    img = np.zeros((360, 640, 3), np.uint8)
    t0 = time.time()
    for fid in (1, 2):
        det.submit("front", img, None, frame_id=fid)
        time.sleep(0.05)
    assert time.time() - t0 < 0.5                  # submit returns immediately
    for _ in range(100):
        if det.snapshot() and det.snapshot()[0]["hits"] >= 2:
            break
        time.sleep(0.05)
    snap = det.snapshot()
    assert len(snap) == 1 and snap[0]["label"] == "person"


def test_disabled_detector_submit_and_snapshot_are_noops():
    det = ObstacleDetector({})
    det.submit("front", np.zeros((10, 10, 3), np.uint8), None, frame_id=1)
    assert det.snapshot() == []
