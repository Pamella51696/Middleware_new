#!/bin/bash
# Startet den Live-Videostream vom VN5650-Mirror-Port (eth0) zum MJPEG-Server.
# Aufruf: ./start_live.sh [iface] [port]
set -e
cd "$(dirname "$0")"

IFACE=${1:-eth0}
PORT=${2:-9090}
FIFO=/tmp/opencode/live_sim.fifo
CP=".:/usr/share/java/opencv4/opencv-4100.jar"

echo "Stoppe alte Prozesse ..."
pkill -9 -f 'VideoStreamingServerFFmpeg' 2>/dev/null || true
pkill -9 -f 'rtp2sim.py' 2>/dev/null || true
sleep 1

echo "Promiscuous-Modus auf $IFACE aktivieren ..."
sudo ip link set "$IFACE" promisc on

mkdir -p /tmp/opencode
rm -f "$FIFO"
mkfifo "$FIFO"

echo "Kompiliere VideoStreamingServerFFmpeg.java ..."
make VideoStreamingServerFFmpeg.class

echo "Starte Server und Bridge ..."
setsid nohup java --enable-native-access=ALL-UNNAMED \
    -Djava.library.path=/usr/lib/jni -cp "$CP" \
    VideoStreamingServerFFmpeg "$PORT" "$FIFO" 0123 pano \
    > /tmp/opencode/vss.log 2>&1 < /dev/null &
echo "  Server PID: $!"

setsid nohup sudo python3 rtp2sim.py "$IFACE" "$FIFO" \
    > /tmp/opencode/rtp2sim.log 2>&1 < /dev/null &
echo "  Bridge PID: $!"

sleep 3
echo "Fertig. Logs:"
echo "  /tmp/opencode/vss.log"
echo "  /tmp/opencode/rtp2sim.log"
echo "MJPEG: http://localhost:$PORT/stitch   |   Player: http://localhost:$PORT/play"
