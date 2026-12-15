#!/usr/bin/env python3
"""Run the obstacle detector on still pictures and save annotated copies, to CHECK detections and distances by eye.

  cd vision
  $env:VISION_CONFIG="config.user.obstacles.yaml"
  python check_obstacles.py <image-or-folder> [--camera front] [--out obstacle-check]
  python check_obstacles.py <folder> --track        # replay the pictures as a 1-per-second video through the SAME tracker the
                                                    # service uses and report flicker (how often the number of boxes changes)

The camera is taken from the file name (front_*.jpg, rear_*, left_*, right_*, e.g. the files in curb-debug/) or --camera.
Output: <out>/<name>.jpg with box, label, distance ("~" = uncalibrated estimate), confidence, source, and a printed table.
Nothing here talks to Java or changes any state.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from calibration_loader import load_all, resolve_calibration_directory  # noqa: E402
from obstacle_detector import ObstacleDetector  # noqa: E402

CAMS = ("front", "rear", "left", "right")


def run_track(od: ObstacleDetector, files, a, out_dir: Path) -> int:
    od.async_mode = False
    seqs: dict = {}
    for f in files:
        cam = a.camera or next((c for c in CAMS if f.name.lower().startswith(c)), "front")
        seqs.setdefault(cam, []).append(f)
    counts: dict = {c: [] for c in seqs}
    n = max(len(v) for v in seqs.values())
    for i in range(n):  # one picture per camera per simulated second
        for cam, fl in seqs.items():
            if i >= len(fl):
                continue
            bgr = cv2.imread(str(fl[i]))
            if bgr is None:
                continue
            od.submit(cam, bgr, None, frame_id=i, now_ms=i * 1000.0)
        snap = od.snapshot(now_ms=i * 1000.0)
        for cam, fl in seqs.items():
            if i >= len(fl):
                continue
            mine = [d for d in snap if d["camera"] == cam]
            counts[cam].append(len(mine))
            print(f"{fl[i].name:24s} {cam:5s} " + (" | ".join(f"{d['label']}#{d['trackId']} {d['confidence']:.2f} " + ("" if d["distanceM"] is None else ("~" if not d["distanceValid"] else "") + f"{d['distanceM']}m") for d in mine) or "(none)"))
            img = cv2.imread(str(fl[i]))
            for d in mine:
                x0, y0, x1, y1 = d["bbox"]
                cv2.rectangle(img, (x0, y0), (x1, y1), (0, 138, 255), 2)
                cv2.putText(img, f"{d['label']}#{d['trackId']} {d['confidence']:.2f}", (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 138, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(out_dir / fl[i].name), img)
    print("\nbox-count changes between consecutive pictures (0 = perfectly calm; the first picture of an object counts once):")
    for cam, v in counts.items():
        print(f"  {cam:5s} {sum(1 for x, y in zip(v, v[1:]) if x != y):3d}   counts: {''.join(str(min(9, x)) for x in v)}")
    print(f"Annotated copies in {out_dir.resolve()}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--camera", choices=CAMS)
    ap.add_argument("--out", default="obstacle-check")
    ap.add_argument("--track", action="store_true", help="replay as a sequence through the tracker (shows what the viewer would show)")
    a = ap.parse_args()

    cfg_path = os.environ.get("VISION_CONFIG", str(ROOT / "config.yaml"))
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))["vision"]
    ocfg = dict(cfg.get("obstacles") or {})
    ocfg.update({"enabled": True, "hole_confirm_hits": 1, "debug_dir": None, "cameras": None})  # stills: no confirmation, all cameras
    od = ObstacleDetector(ocfg)
    cal_cfg = cfg.get("calibration", {})
    cal_dir, _ = resolve_calibration_directory(ROOT, cal_cfg, cal_cfg.get("profile", "default"))
    od.calibrations = load_all(cal_dir, allow_synthetic=bool(cal_cfg.get("allow_synthetic", False)))
    curb = None
    if "road_holes" in od.sources:
        from curb_detector import CurbDetector

        curb = CurbDetector(cfg.get("model", {}), cfg.get("detection", {}))
    if od.load_error:
        print("NOTE: yolo model not loaded:", od.load_error)

    src = Path(a.path)
    import re

    def natural(p: Path):
        return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name.lower())]

    files = sorted((p for p in (src.iterdir() if src.is_dir() else [src]) if p.suffix.lower() in (".jpg", ".jpeg", ".png")), key=natural)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.track:
        return run_track(od, files, a, out_dir)
    total = 0
    for i, f in enumerate(files):
        bgr = cv2.imread(str(f))
        if bgr is None:
            print("cannot read", f)
            continue
        cam = a.camera or next((c for c in CAMS if f.name.lower().startswith(c)), "front")
        cls_map = None
        if curb is not None:
            curb.detect(bgr, cam)
            cls_map = curb.last_cls_map
        res = od.detect(bgr, cam, cls_map, frame_id=i)
        img = bgr.copy()
        for o in res.obstacles:
            d = o.to_dict()
            x0, y0, x1, y1 = d["bbox"]
            dm = d.get("distanceM")
            dtxt = "" if dm is None else (">" if d.get("distanceCapped") else ("" if d.get("distanceValid") else "~")) + f"{dm:.1f}m"
            tag = f"{d['label']} {dtxt} {d['confidence']:.2f} [{d['source']}]"
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 138, 255), 2)
            cv2.putText(img, tag, (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 138, 255), 1, cv2.LINE_AA)
            print(f"{f.name:28s} {cam:5s} {tag}")
        if not res.obstacles:
            print(f"{f.name:28s} {cam:5s} (none)")
        if res.error:
            print("   error:", res.error)
        total += len(res.obstacles)
        cv2.imwrite(str(out_dir / f.name), img)
    print(f"\n{len(files)} image(s), {total} obstacle(s). Annotated copies in {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
