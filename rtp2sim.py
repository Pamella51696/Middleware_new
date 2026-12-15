#!/usr/bin/env python3
"""Bridge live RTP(PT=33, MP2T/H.264) from the VN5650 mirror port into the
input format expected by VideoStreamingServerFFmpeg.

Filters the four camera streams
    src fd53:...::1:16a/b/c/d  ->  ff14::2:a/b/c/d, UDP port 42800
and ignores the fifth stream (::69 -> ff14::2:6).

Writes only into a FIFO:
    "SEESTRM1" + [u64 LE timestamp | u8 cam 0..3 | u16 LE len | RTP packet]

Usage:
    sudo python3 rtp2sim.py [iface] [fifo]
Default: iface=eth0, fifo=/tmp/opencode/live_sim.fifo
"""
import socket
import struct
import sys
import time

IFACE = sys.argv[1] if len(sys.argv) > 1 else "eth0"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/opencode/live_sim.fifo"

# Last 16 bits of the IPv6 source address -> camera index
SRC2CAM = {0x016a: 0, 0x016b: 1, 0x016c: 2, 0x016d: 3}

s = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(0x0003))  # ETH_P_ALL
s.bind((IFACE, 0))
print(f"sniffing {IFACE} -> {OUT}", flush=True)

f = open(OUT, "wb", buffering=1 << 20)
f.write(b"SEESTRM1")

counts = [0, 0, 0, 0]
pkt_count = 0
t0 = time.time()
try:
    while True:
        pkt = s.recvfrom(65535)[0]
        off = 14
        et = struct.unpack(">H", pkt[12:14])[0]
        while et in (0x8100, 0x88a8, 0x9100):  # VLAN tags
            et = struct.unpack(">H", pkt[off + 2:off + 4])[0]
            off += 4

        if et == 0x86DD:                       # IPv6
            ip = pkt[off:]
            if len(ip) < 48 or ip[6] != 17:    # UDP
                continue
            src_lo = struct.unpack(">H", ip[22:24])[0]
            if src_lo not in SRC2CAM:
                continue
            cam = SRC2CAM[src_lo]
            udp = ip[40:]
        elif et == 0x0800:                     # IPv4 fallback
            ip = pkt[off:]
            ihl = (ip[0] & 0x0f) * 4
            if len(ip) < ihl + 8 or ip[9] != 17:
                continue
            udp = ip[ihl:]
            cam = None
        else:
            continue

        ulen = struct.unpack(">H", udp[4:6])[0]
        rtp = udp[8:ulen]
        if len(rtp) < 12 or (rtp[0] >> 6) != 2 or (rtp[1] & 0x7f) != 33:
            continue
        ssrc = struct.unpack(">I", rtp[8:12])[0]
        if cam is None:                        # IPv4: known SSRCs from live_sim.bin
            known = {0x54e51850: 0, 0x2c66a88b: 1, 0x613f5f6b: 2, 0x7244706a: 3}
            cam = known.get(ssrc, 0)

        counts[cam] += 1
        pkt_count += 1
        f.write(struct.pack("<QBH", time.time_ns() // 1000, cam, len(rtp)))
        f.write(rtp)
        if pkt_count % 256 == 0:
            f.flush()
        if pkt_count % 5000 == 0:
            dt = time.time() - t0
            print(f"{pkt_count} packets, {counts}, {pkt_count/dt:.0f} pkt/s", flush=True)
except BrokenPipeError:
    print("reader (server) closed", flush=True)
except KeyboardInterrupt:
    pass
finally:
    f.flush()
    f.close()
    s.close()
