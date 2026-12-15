# Live-Videostream vom VN5650 (Linux, ohne Dateien)

Die vier Kameraströme kommen über den **Mirror-Port** der VN5650 an `eth0` an:
IPv6-Multicast `ff14::2:a/b/c/d`, UDP-Port **42800**, RTP **PT 33** (MPEG-TS/H.264),
je 1140 Byte pro Paket. Alles wird **in Memory-Pipes** verarbeitet – es werden keine
TS-Dateien und kein `live_sim.bin` geschrieben.

## Dateien

| Datei | Zweck |
|---|---|
| `rtp2sim.py` | sniffed `eth0`, filtert die 4 Kameras, schreibt in eine FIFO |
| `VideoStreamingServerFFmpeg.java` | liest die FIFO, demuxt, dekodiert via 4 `ffmpeg`-Prozesse, liefert MJPEG |
| `start_live.sh` | Startskript (Promiscuous, FIFO, Kompilat, Server + Bridge) |

## Voraussetzungen

- `ffmpeg`, OpenCV (hier: `/usr/share/java/opencv4/opencv-4100.jar`, `/usr/lib/jni`)
- `sudo` (für Raw-Socket und Promiscuous-Modus)
- VN5650 im Vector Hardware Manager: freier Infrastructure-Port auf **Raw Mirror** gesetzt, `Deploy`
- Linux-NIC direkt an diesen Port (kein Switch dazwischen)

## Start

```bash
cd VideoStreamingServer/archive
chmod +x start_live.sh
./start_live.sh            # optional: ./start_live.sh eth0 9090
```

Danach:

- **MJPEG-Stream:** `http://localhost:9090/stitch`
- **Player-Seite:** `http://localhost:9090/play`

Kurzer Test:

```bash
curl -m 5 -o /dev/null -w '%{http_code} %{size_download}\n' http://localhost:9090/stitch
tail -f /tmp/opencode/vss.log
tail -f /tmp/opencode/rtp2sim.log
```

Erwartung: HTTP 200, mehrere MB in wenigen Sekunden; im Bridge-Log ca. 16.000 Pakete/s,
verteilt auf vier Kameras.

## Stopp

```bash
pkill -f 'VideoStreamingServerFFmpeg'
pkill -f 'rtp2sim.py'
sudo ip link set eth0 promisc off      # optional
```

## Hinweise

- Der 5. Stream (`::69 → ff14::2:6`) wird bewusst ignoriert; der Server erwartet 4 Kameras.
- Kamera-Zuordnung: `::1:16a → 0`, `16b → 1`, `16c → 2`, `16d → 3`.
  Bei anderer Zuordnung `SRC2CAM` in `rtp2sim.py` anpassen.
- Bildgröße der Decoder: 1296×1008 BGR24 (Overrides: `-Dframe.width=... -Dframe.height=...`).
- Kein Frame kommt? Prüfen: `sudo tcpdump -i eth0 -nn -s0 'udp port 42800'` und
  `ip -details link show eth0 | grep promiscuity`.
- Port 9090 schon belegt? Anderen Port als 2. Argument übergeben.
