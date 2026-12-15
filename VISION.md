# LiveFeedServer + Vision (curb detection + YOLO object detection)

This is an add-on to LiveFeedServer. The servers work exactly as before. The vision part only switches on when you start Java with `-Dvision=on`.

## What was added

| File | What it does |
|---|---|
| `VisionBridge.java` (new) | Sends each camera to the Python vision service as a straightened 640x360 view (10 per second, on a background thread). It receives the results and draws them into `/stitch`: curbs in pink, objects as boxes (green, yellow when nearer than 2 m, red when nearer than 1 m). Works in `pano`, `flat` and `raw` mode. |
| `VideoStreamingServerSim.java`, `VideoStreamingServerFFmpeg.java` | 3 lines added each: `VisionBridge.install(...)` in `main`, and `VisionBridge.offer(frames)` and `VisionBridge.draw(panorama)` in the stitch loop. Nothing else changed. |
| `Makefile` | The Sim and FFmpeg classes now depend on `VisionBridge.class`. |
| `vision/` (new) | The Python vision service, copied unchanged from `VideoStreamingServer 2.zip`: `service.py`, curb model (`road-segmentation-adas-0001`, `curb_segmentation.onnx`), YOLO (`yolo_obstacle.onnx`), temporal filter, tracker, calibration code and tests. |
| `vision/config.livefeed.yaml` (new) | `config.user.obstacles.yaml` adapted for LiveFeedServer. Results go to port 9090, the service reports camera pixels (LiveFeedServer has no `/meta`), and no calibration is loaded. |

How the data flows (same as the Maven `VisionSidecar`):
```
LiveFeedServer (Java, :9090)  --JPEG per camera-->  POST http://127.0.0.1:8765/frame              (vision/service.py)
vision/service.py             --curbs + objects-->  POST http://127.0.0.1:9090/api/v1/vision/detections
```
If the Python service is not running, the video still plays. Java logs one line and retries every 5 s.

## Windows (PowerShell): step by step

The commands below assume you unzip `LiveFeedServer-vision.zip` into `C:\Userspace`, which gives you `C:\Userspace\LiveFeedServer`.

### 1. Copy live_sim.bin into the folder (one time)
Copy your existing `live_sim.bin` (from your old LiveFeedServer folder) into `C:\Userspace\LiveFeedServer`.

### 2. Python 3.11 + packages (one time)
Python 3.14 may not have `openvino` / `onnxruntime` wheels yet. Use 3.11:
```powershell
py -3.11 --version
```
If that says 3.11 is not installed, run `py install 3.11` (Python install manager). With an older launcher, run `winget install Python.Python.3.11` instead. Then:
```powershell
cd C:\Userspace\LiveFeedServer\vision
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
(`.venv\Scripts\python.exe` is called directly, so no `Activate.ps1` and no execution-policy change is needed.)

### 3. Compile Java (once, and again after every change)
```powershell
cd C:\Userspace\LiveFeedServer
$OCV = "C:\Userspace\OpenCV\opencv\build"
Remove-Item *.class -ErrorAction SilentlyContinue
javac -encoding UTF-8 -cp ".;$OCV\java\opencv-4120.jar" VisionBridge.java VideoStreamingServerSim.java
```

### 4. Terminal 1: start the server with vision on
```powershell
cd C:\Userspace\LiveFeedServer
$OCV = "C:\Userspace\OpenCV\opencv\build"
$env:PATH = "$OCV\bin;$env:PATH"
java "-Dvision=on" "-Djava.library.path=$OCV\java\x64" -cp ".;$OCV\java\opencv-4120.jar" VideoStreamingServerSim 9090 live_sim.bin 0123 pano
```
Wait for `[VISION] on: ...` and `Server started -> http://localhost:9090/play`.

### 5. Terminal 2: start the vision service
```powershell
cd C:\Userspace\LiveFeedServer\vision
$env:VISION_CONFIG = "config.livefeed.yaml"
.\.venv\Scripts\python.exe service.py
```
Wait for `[vision] mode=overlay_only 127.0.0.1:8765 -> http://127.0.0.1:9090 ...` and `Uvicorn running on http://127.0.0.1:8765`.

### 6. Watch
Open **http://localhost:9090/play**. Frames only flow while the page (or `/stitch`) is open. Within a few seconds you should see pink curb lines labelled `CURB front/left/right/rear`, and boxes for cars, people, bikes and so on.

Checks (third terminal):
```powershell
Invoke-RestMethod http://localhost:9090/api/v1/vision/status
Invoke-RestMethod http://127.0.0.1:8765/health
Invoke-RestMethod http://localhost:9090/api/v1/vision/detections
```
`status` should show `serviceReachable: True`, with `framesSent` and `resultsReceived` going up.

### Options (put them before the class name, quoted, like `"-Dvision=on"`)
| Option | Default | Meaning |
|---|---|---|
| `"-Dvision=on"` | off | switch vision on |
| `"-Dvision.url=http://127.0.0.1:8765"` | this | where the Python service runs |
| `"-Dvision.hz=10"` | 10 | frames per second per camera sent to Python (lower = less CPU) |
| `"-Dvision.overlay=false"` | true | accept results but draw nothing |
| `"-Dvision.pitch=8,38,36,42"` | as flat mode | tilt (degrees, up) of the view sent to the models, per camera front,left,right,rear. Lower values look further down toward the road near the car. |

Other modes work too: replace `pano` with `flat` or `raw` in step 4.

Python side: if `openvino` will not install, run the curb model with onnxruntime instead: `$env:VISION_BACKEND = "onnx"` before `service.py`. To turn off YOLO, set `obstacles: enabled: false` in `config.livefeed.yaml`. To use only some cameras for YOLO, edit `obstacles: cameras:`.

### Live (Linux, FFmpeg server)
`VideoStreamingServerFFmpeg` has the same hooks. Add `-Dvision=on` to the java line in `start_live.sh` and start `vision/service.py` as above.

## Limits
- **Distances**: there is no measured camera calibration for these four cameras, so the curb distance is not shown and object distances only appear if the YOLO placeholder distance is configured. The overlay shows where things are, not how far away they are.
- The curb model and YOLO run on the straightened 100° views (the same as `flat` mode), not on the raw fisheye images.
- `VideoStreamingServer.java` (the 4-video-file server without dewarping) has no vision hooks.
- The OpenVINO package may try to send telemetry. It is harmless if it is blocked.

## Troubleshooting
- `[VISION] vision service not reachable at http://127.0.0.1:8765`: the Python service (step 5) is not running yet. Java retries by itself.
- Python prints `[vision] post detections: ... Connection refused`: the Java server is not on 9090, or it was started without `"-Dvision=on"` (then `/api/v1/vision/detections` does not exist and returns 404).
- `ModuleNotFoundError` in Python: you ran `py service.py` (Python 3.14) instead of `.\.venv\Scripts\python.exe service.py`.
- No overlay but `resultsReceived` is going up: there were no curbs or objects in the picture at that moment. Check `/api/v1/vision/detections`.
