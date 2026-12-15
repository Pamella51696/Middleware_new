#!/usr/bin/env python3
"""Create vision/models/yolo_obstacle.onnx (run ONCE, on a PC with internet access).

  pip install ultralytics
  python export_yolo_onnx.py                    # yolo11n at 640
  python export_yolo_onnx.py yolo11n.pt 416     # ~2x faster on a weak CPU, a little worse on small / far objects

Licence note: Ultralytics YOLO models are AGPL-3.0 (commercial licence available). If this ends up in a product, check that with
your legal contact, or export a permissively licensed COCO detector (e.g. YOLOX, Apache-2.0) to ONNX instead - obstacle_detector.py
reads YOLOv5 / YOLOv8 / YOLO11 style outputs and models with NMS built in (N x 6).
"""
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
name = sys.argv[1] if len(sys.argv) > 1 else "yolo11n.pt"
imgsz = int(sys.argv[2]) if len(sys.argv) > 2 else 640
exported = YOLO(name).export(format="onnx", imgsz=imgsz, opset=12, dynamic=False, simplify=False)
dst = ROOT / "models" / "yolo_obstacle.onnx"
dst.parent.mkdir(exist_ok=True)
shutil.copy(exported, dst)
print("written", dst)
