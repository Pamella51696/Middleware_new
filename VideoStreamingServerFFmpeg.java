import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;
import com.sun.net.httpserver.HttpServer;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.nio.ByteBuffer;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicReferenceArray;

import org.opencv.core.*;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;
import org.opencv.videoio.VideoCapture;

/**
 * Wie VideoStreamingServer, liest aber statt vier Videodateien nur live_sim.bin.
 *
 * Format von live_sim.bin:
 *   Kopf   : 8 Byte "SEESTRM1"
 *   Records: u64 Zeitstempel (LE) | u8 Kamera (0..3) | u16 Laenge (LE) | Nutzlast
 *   Nutzlast = RTP-Paket (Payload-Type 33) mit MPEG-TS-Paketen (H.264)
 *
 * Beim Start wird live_sim.bin einmal sequentiell gelesen und pro Kamera in
 * eine temporaere MPEG-TS-Datei geschrieben. Die Dateien werden beim Beenden
 * geloescht. Danach arbeitet der Server wie VideoStreamingServer.
 *
 * Aufruf: java ... VideoStreamingServerFFmpeg [port] [live_sim.bin] [reihenfolge] [modus]
 *   reihenfolge: vier Ziffern 0-3, welche Kamera an Position 1..4 des Panoramas
 *   liegt (Standard 0123).
 *   modus: pano = 360-Grad-Panorama aus allen vier Kameras (Standard; Kamerazuordnung fest,
 *                 'reihenfolge' wird ignoriert),
 *          flat = vier entzerrte Ansichten nebeneinander, raw = Originalbilder nur skaliert
 */
public class VideoStreamingServerFFmpeg {

    private static final int DEFAULT_PORT  = 9090;
    private static final int TARGET_HEIGHT = 360;
    private static final int TARGET_WIDTH  = 640;
    private static final int OVERLAP_PX    = 80;

    // Fisheye-Entzerrung (180-Grad-Objektiv, equidistante Abbildung r = f * theta)
    // Bezogen auf Quellbilder mit 1296 Pixeln Breite, bei anderen Groessen skaliert.
    private static final double FISH_REF_W = 1296.0;
    private static final double FISH_CX    = 648.0;
    private static final double FISH_CY    = 504.0;
    private static final double FISH_R90   = 640.0;   // Bildradius bei 90 Grad Einfallswinkel
    private static final double FLAT_HFOV  = 100.0;   // horizontaler Oeffnungswinkel der entzerrten Ansicht
    // Neigung der virtuellen Ansicht je Kamera (0..3) in Grad, positiv = nach oben blicken.
    // Die Seiten- und Heckkameras sitzen stark nach unten geneigt; ohne Ausgleich waeren
    // Horizont und Fahrbahn schief im Bild. Der Bildkreis reicht vertikal nur bis ca. 71 Grad,
    // darueber bleibt die Ansicht schwarz, daher bewusst etwas weniger als horizontbuendig.
    private static final double[] FLAT_PITCH = { 8.0, 38.0, 36.0, 42.0 };

    // 360-Grad-Panorama (Modus pano): equirektangulare Projektion von +PANO_LAT_TOP bis PANO_LAT_BOT Grad
    // Kamera 0 = vorne, 1 = links, 2 = rechts, 3 = hinten. Die Ausrichtung wurde per Merkmalsabgleich
    // zwischen den ueberlappenden Kameras bestimmt (Restfehler im Median ca. 0.5 Grad).
    private static final int    PANO_W       = 2400;
    private static final int    PANO_H       = 480;
    private static final double PANO_LAT_TOP = 22.0;
    private static final double PANO_LAT_BOT = -50.0;
    private static final double PANO_R90     = 640.0 * 0.97515;   // Bildradius bei 90 Grad (leicht kleiner als geschaetzt)
    // Kamera -> Welt (x rechts, y unten, z vorne), zeilenweise
    private static final double[][] CAM_ROT = {
        {  1.0,      0.0,      0.0,       0.0,      0.99027,  0.13917,  0.0,     -0.13917,  0.99027 },
        {  0.1064,   0.8026,  -0.58696,  -0.14765,  0.59652,  0.7889,   0.9833,   0.00273,  0.18197 },
        { -0.00618, -0.71785,  0.69617,   0.13782,  0.68893,  0.71161, -0.99044,  0.10034,  0.09468 },
        { -0.99979,  0.00675, -0.01934,  -0.0088,   0.71108,  0.70305,  0.0185,   0.70307, -0.71088 }
    };

    private static final int CAMERAS     = 4;
    private static final int FRAME_W     = Integer.getInteger("frame.width", 1296);
    private static final int FRAME_H     = Integer.getInteger("frame.height", 1008);
    private static final int FRAME_BYTES = FRAME_W * FRAME_H * 3;   // BGR24
    private static final int MAX_PAYLOAD = 65535;
    private static final byte[] MAGIC    = { 'S', 'E', 'E', 'S', 'T', 'R', 'M', '1' };

    // =========================================================================
    public static void main(String[] args) throws IOException {

        int port = args.length > 0 ? Integer.parseInt(args[0]) : DEFAULT_PORT;
        Path input = Paths.get(args.length > 1 ? args[1] : "live_sim.bin");
        String order = args.length > 2 ? args[2] : "0123";
        String mode  = args.length > 3 ? args[3] : "pano";

        if (!Files.exists(input) || Files.isDirectory(input)) {
            System.err.println("Input file not found: " + input);
            return;
        }
        if (!order.matches("[0-3]{4}")) {
            System.err.println("Invalid order '" + order + "' (expected four digits 0-3, e.g. 0123)");
            return;
        }

        try {
            System.loadLibrary(Core.NATIVE_LIBRARY_NAME);
        } catch (UnsatisfiedLinkError e) {
            System.err.println("OpenCV native library not found: " + e.getMessage());
            return;
        }

        if (!mode.equals("pano") && !mode.equals("flat") && !mode.equals("raw")) {
            System.err.println("Invalid mode '" + mode + "' (expected pano, flat or raw)");
            return;
        }

        // Vier ffmpeg-Prozesse: MPEG-TS via stdin, dekodierte BGR-Frames via stdout.
        // Keine TS-Dateien, keine FIFOs auf Platte - alles in Memory-Pipes.
        final Process[] procs = new Process[CAMERAS];
        final OutputStream[] tsOut = new OutputStream[CAMERAS];
        final FrameReader[] readers = new FrameReader[CAMERAS];
        for (int i = 0; i < CAMERAS; i++) {
            procs[i] = new ProcessBuilder(
                    "ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-f", "mpegts", "-i", "pipe:0",
                    "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1")
                    .start();
            tsOut[i] = new BufferedOutputStream(procs[i].getOutputStream(), 1 << 20);
            readers[i] = new FrameReader(procs[i].getInputStream());
        }
        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            for (Process p : procs) if (p != null) p.destroy();
        }));

        // Ein zentraler Feed-Thread dekodiert kontinuierlich; HTTP-Clients
        // greifen auf den jeweils neuesten Frame zu (keine Pipe-Konkurrenz).
        final AtomicReferenceArray<Mat> latest = new AtomicReferenceArray<>(CAMERAS);
        Thread feed = new Thread(() -> {
            while (true) {
                for (int i = 0; i < CAMERAS; i++) {
                    try {
                        Mat m = readers[i].read();
                        Mat copy = m.clone();
                        m.release();
                        Mat old = latest.getAndSet(i, copy);
                        if (old != null) old.release();
                    } catch (IOException e) {
                        e.printStackTrace();
                        return;
                    }
                }
            }
        }, "frame-feed");
        feed.setDaemon(true);
        feed.start();

        final int[] orderedIndex = new int[CAMERAS];
        for (int i = 0; i < CAMERAS; i++) {
            orderedIndex[i] = order.charAt(i) - '0';
        }

        HttpServer server = HttpServer.create(new InetSocketAddress(port), 0);
        if (mode.equals("pano")) {
            // feste Kamerazuordnung, 'reihenfolge' gilt hier nicht
            server.createContext("/stitch", new StitchHandler(latest, true, null, null));
        } else {
            server.createContext("/stitch", new StitchHandler(latest, false, mode.equals("flat") ? order : null, orderedIndex));
        }
        server.createContext("/play",   new PlayerPageHandler());
        VisionBridge.install(server, mode, order);   // optional: Python-Vision-Dienst (nur mit -Dvision=on)
        server.setExecutor(Executors.newFixedThreadPool(4));
        server.start();
        System.out.println("Live mode (ffmpeg pipes): " + input);
        System.out.println("Server started  →  http://localhost:" + port + "/play");

        new Thread(() -> {
            try {
                demux(input, tsOut);
            } catch (IOException e) {
                e.printStackTrace();
            }
        }, "rtp-demux").start();
    }

    // =========================================================================
    // DEMUX  —  live_sim.bin  ->  one MPEG-TS file per camera

    static long[] demux(Path input, OutputStream[] outs) throws IOException {
        long[] count = new long[CAMERAS];
        try (InputStream in = new BufferedInputStream(Files.newInputStream(input), 1 << 20)) {

            byte[] magic = new byte[MAGIC.length];
            if (!readFully(in, magic, magic.length)) {
                throw new IOException("File too short: " + input);
            }
            for (int i = 0; i < MAGIC.length; i++) {
                if (magic[i] != MAGIC[i]) {
                    throw new IOException("Not a live_sim.bin file (bad magic): " + input);
                }
            }

            byte[] head = new byte[11];
            byte[] payload = new byte[MAX_PAYLOAD];
            long skipped = 0;

            while (readFully(in, head, head.length)) {
                int cam = head[8] & 0xff;
                int len = (head[9] & 0xff) | ((head[10] & 0xff) << 8);
                if (cam >= CAMERAS || len < 12) {
                    throw new IOException("Corrupt record near packet " + (skipped + total(count)));
                }
                if (!readFully(in, payload, len)) {
                    System.err.println("Warning: file ends inside a record, last packet dropped");
                    break;
                }

                int off = 12 + 4 * (payload[0] & 0x0f);                  // RTP header + CSRC
                if ((payload[0] & 0x10) != 0 && len >= off + 4) {        // RTP header extension
                    off += 4 + 4 * (((payload[off + 2] & 0xff) << 8) | (payload[off + 3] & 0xff));
                }
                int end = len;
                if ((payload[0] & 0x20) != 0) {                          // RTP padding
                    end -= payload[len - 1] & 0xff;
                }
                if (off >= end) { skipped++; continue; }

                // nur ganze 188-Byte-TS-Pakete durchreichen (direkt in die FIFO)
                int tsLen = ((end - off) / 188) * 188;
                outs[cam].write(payload, off, tsLen);
                count[cam]++;
            }
        } finally {
            for (OutputStream o : outs) {
                if (o != null) o.close();
            }
        }
        return count;
    }

    private static long total(long[] a) {
        long s = 0;
        for (long v : a) s += v;
        return s;
    }

    /** @return false bei sauberem Dateiende vor dem ersten Byte, wirft bei Abbruch mitten drin. */
    private static boolean readFully(InputStream in, byte[] buf, int len) throws IOException {
        int got = 0;
        while (got < len) {
            int n = in.read(buf, got, len - got);
            if (n < 0) {
                if (got == 0) return false;
                throw new EOFException("Unexpected end of file");
            }
            got += n;
        }
        return true;
    }

    private static void deleteQuietly(Path[] files, Path dir) {
        try {
            for (Path f : files) Files.deleteIfExists(f);
            Files.deleteIfExists(dir);
        } catch (IOException ignored) { }
    }

    /** Liest fertig dekodierte BGR24-Frames aus dem stdout eines ffmpeg-Prozesses. */
    private static class FrameReader {
        private final DataInputStream in;
        private final byte[] buf = new byte[FRAME_BYTES];
        private final ByteBuffer bb = ByteBuffer.allocateDirect(FRAME_BYTES);
        FrameReader(InputStream in) { this.in = new DataInputStream(in); }
        Mat read() throws IOException {
            in.readFully(buf);
            bb.clear();
            bb.put(buf);
            bb.flip();
            return new Mat(FRAME_H, FRAME_W, org.opencv.core.CvType.CV_8UC3, bb);
        }
    }

    // STITCH HANDLER  —  feather-blend panorama only

    private static class StitchHandler implements HttpHandler {
      private final AtomicReferenceArray<Mat> latest;
      private final int[] orderMap;
      private final boolean pano;
      private final String dewarpOrder;           // null = nicht entzerren
      private final Mat[][] maps = new Mat[CAMERAS][];
      private PanoMaps panoMaps;
      private int mapW, mapH;
      StitchHandler(AtomicReferenceArray<Mat> latest, boolean pano, String dewarpOrder, int[] orderMap) {
        this.latest = latest; this.pano = pano; this.dewarpOrder = dewarpOrder;
        this.orderMap = orderMap;
      }

      @Override public void handle(HttpExchange ex) throws IOException {
        if (!"GET".equalsIgnoreCase(ex.getRequestMethod())) {
          ex.sendResponseHeaders(405, -1); return;
        }

        ex.getResponseHeaders().set("Content-Type", "multipart/x-mixed-replace; boundary=frame");
        ex.sendResponseHeaders(200, 0);

        try (OutputStream out = ex.getResponseBody()) {
          Mat[] frames  = new Mat[CAMERAS];
          Mat[] resized = new Mat[CAMERAS];
          while (true) {
            boolean ready = true;
            for (int i = 0; i < CAMERAS; i++) {
              Mat src = latest.get(orderMap == null ? i : orderMap[i]);
              if (src == null || src.empty()) { ready = false; break; }
              frames[i] = src.clone();
              if (pano) continue;
              resized[i] = new Mat();
              if (dewarpOrder != null) {
                Mat[] m = getMaps(dewarpOrder.charAt(i) - '0', frames[i].cols(), frames[i].rows());
                Imgproc.remap(frames[i], resized[i], m[0], m[1], Imgproc.INTER_LINEAR,
                              Core.BORDER_CONSTANT, new Scalar(0, 0, 0));
              } else {
                Imgproc.resize(frames[i], resized[i], new Size(TARGET_WIDTH, TARGET_HEIGHT));
              }
            }
            if (!ready) {
              for (int i = 0; i < CAMERAS; i++) {
                if (frames[i]  != null) frames[i].release();
                if (resized[i] != null) resized[i].release();
              }
              try { Thread.sleep(20); } catch (InterruptedException ignored) { }
              continue;
            }

            Mat panorama = pano ? panoStitch(frames, getPanoMaps(frames[0].cols(), frames[0].rows()))
                                : featherStitch(resized);
            VisionBridge.offer(frames);     // optional: Bilder an den Vision-Dienst (nur mit -Dvision=on)
            VisionBridge.draw(panorama);    // optional: Bordsteine/Objekte einzeichnen (nur mit -Dvision=on)
            writeFrame(out, encodeJpeg(panorama));
            out.flush();
            panorama.release();
            for (int i = 0; i < CAMERAS; i++) {
              if (frames[i]  != null) frames[i].release();
              if (resized[i] != null) resized[i].release();
            }
          }
        }

      } // handle()

      private synchronized PanoMaps getPanoMaps(int srcW, int srcH) {
        if (panoMaps == null || mapW != srcW || mapH != srcH) {
          panoMaps = buildPanoMaps(srcW, srcH);
          mapW = srcW; mapH = srcH;
        }
        return panoMaps;
      }

      private synchronized Mat[] getMaps(int cam, int srcW, int srcH) {
        if (mapW != srcW || mapH != srcH) {
          java.util.Arrays.fill(maps, null);
          mapW = srcW; mapH = srcH;
        }
        if (maps[cam] == null) maps[cam] = buildFlatMaps(cam, srcW, srcH);
        return maps[cam];
      }
    } // StitchHandler

    static class PanoMaps {
        final Mat[] mapX = new Mat[CAMERAS];
        final Mat[] mapY = new Mat[CAMERAS];
        final Mat[] weight = new Mat[CAMERAS];   // 3 Kanaele, ueber alle Kameras auf Summe 1 normiert
    }

    /**
     * Fuer jedes Pixel des Panoramas wird die Position im Fisheye-Bild jeder Kamera
     * und ein Mischgewicht berechnet (hoeher in Bildmitte, 0 ausserhalb des Bildkreises).
     */
    static PanoMaps buildPanoMaps(int srcW, int srcH) {
        double scale = srcW / FISH_REF_W;
        double cx = FISH_CX * scale, cy = FISH_CY * scale, rr = PANO_R90 * scale;
        int n = PANO_W * PANO_H;
        float[][] mx = new float[CAMERAS][n], my = new float[CAMERAS][n], w = new float[CAMERAS][n];
        double maxTheta = Math.toRadians(88), validTheta = Math.toRadians(85);

        for (int y = 0; y < PANO_H; y++) {
            double lat = Math.toRadians(PANO_LAT_TOP - (y + 0.5) / PANO_H * (PANO_LAT_TOP - PANO_LAT_BOT));
            double wy = -Math.sin(lat), cl = Math.cos(lat);
            for (int x = 0; x < PANO_W; x++) {
                double lon = ((x + 0.5) / PANO_W) * 2 * Math.PI - Math.PI;
                double wx = cl * Math.sin(lon), wz = cl * Math.cos(lon);
                int k = y * PANO_W + x;
                double sum = 0;
                for (int c = 0; c < CAMERAS; c++) {
                    double[] r = CAM_ROT[c];
                    double mX = r[0] * wx + r[3] * wy + r[6] * wz;     // m = R^T * w
                    double mY = r[1] * wx + r[4] * wy + r[7] * wz;
                    double mZ = r[2] * wx + r[5] * wy + r[8] * wz;
                    double theta = Math.acos(Math.max(-1, Math.min(1, mZ)));
                    double rad = rr * theta / (Math.PI / 2);
                    double len = Math.sqrt(mX * mX + mY * mY);
                    double px = cx, py = cy;
                    if (len > 1e-12) { px += rad * mX / len; py += rad * mY / len; }
                    mx[c][k] = (float) px;
                    my[c][k] = (float) py;
                    if (theta < validTheta && px >= 0 && px < srcW - 1 && py >= 0 && py < srcH - 1) {
                        double q = Math.max(0, 1 - theta / maxTheta);
                        w[c][k] = (float) (q * q);
                        sum += w[c][k];
                    }
                }
                if (sum > 0) {
                    for (int c = 0; c < CAMERAS; c++) w[c][k] /= (float) sum;
                }
            }
        }

        PanoMaps pm = new PanoMaps();
        for (int c = 0; c < CAMERAS; c++) {
            pm.mapX[c] = new Mat(PANO_H, PANO_W, CvType.CV_32FC1);
            pm.mapY[c] = new Mat(PANO_H, PANO_W, CvType.CV_32FC1);
            pm.mapX[c].put(0, 0, mx[c]);
            pm.mapY[c].put(0, 0, my[c]);
            Mat w1 = new Mat(PANO_H, PANO_W, CvType.CV_32FC1);
            w1.put(0, 0, w[c]);
            pm.weight[c] = new Mat();
            List<Mat> ch = new ArrayList<>();
            ch.add(w1); ch.add(w1); ch.add(w1);
            Core.merge(ch, pm.weight[c]);
            w1.release();
        }
        return pm;
    }

    static Mat panoStitch(Mat[] frames, PanoMaps pm) {
        Mat acc = Mat.zeros(PANO_H, PANO_W, CvType.CV_32FC3);
        Mat tmp = new Mat(), tmpF = new Mat();
        for (int c = 0; c < CAMERAS; c++) {
            Imgproc.remap(frames[c], tmp, pm.mapX[c], pm.mapY[c], Imgproc.INTER_LINEAR,
                          Core.BORDER_CONSTANT, new Scalar(0, 0, 0));
            tmp.convertTo(tmpF, CvType.CV_32FC3);
            Core.multiply(tmpF, pm.weight[c], tmpF);
            Core.add(acc, tmpF, acc);
        }
        Mat result = new Mat();
        acc.convertTo(result, CvType.CV_8UC3);
        acc.release(); tmp.release(); tmpF.release();
        return result;
    }

    /**
     * Abbildungstabellen fuer die Entzerrung: Fuer jedes Pixel der flachen
     * Ansicht (TARGET_WIDTH x TARGET_HEIGHT, Lochkamera mit FLAT_HFOV) wird die
     * Position im Fisheye-Bild berechnet.
     */
    static Mat[] buildFlatMaps(int cam, int srcW, int srcH) {
        double scale = srcW / FISH_REF_W;
        double cx = FISH_CX * scale, cy = FISH_CY * scale, rr = FISH_R90 * scale;
        double f = (TARGET_WIDTH / 2.0) / Math.tan(Math.toRadians(FLAT_HFOV) / 2);
        double p = Math.toRadians(FLAT_PITCH[cam]), cp = Math.cos(p), sp = Math.sin(p);

        float[] mx = new float[TARGET_WIDTH * TARGET_HEIGHT];
        float[] my = new float[TARGET_WIDTH * TARGET_HEIGHT];
        for (int y = 0; y < TARGET_HEIGHT; y++) {
            double vy = (y - (TARGET_HEIGHT - 1) / 2.0) / f;
            for (int x = 0; x < TARGET_WIDTH; x++) {
                double vx = (x - (TARGET_WIDTH - 1) / 2.0) / f;
                double ry = vy * cp - sp;               // Drehung um die x-Achse
                double rz = vy * sp + cp;
                double theta = Math.atan2(Math.sqrt(vx * vx + ry * ry), rz);
                double phi   = Math.atan2(ry, vx);
                double r     = rr * theta / (Math.PI / 2);
                mx[y * TARGET_WIDTH + x] = (float) (cx + r * Math.cos(phi));
                my[y * TARGET_WIDTH + x] = (float) (cy + r * Math.sin(phi));
            }
        }
        Mat mapX = new Mat(TARGET_HEIGHT, TARGET_WIDTH, CvType.CV_32FC1);
        Mat mapY = new Mat(TARGET_HEIGHT, TARGET_WIDTH, CvType.CV_32FC1);
        mapX.put(0, 0, mx);
        mapY.put(0, 0, my);
        return new Mat[] { mapX, mapY };
    }


    // PLAYER PAGE  —  stitched panorama only, full-viewport

    private static class PlayerPageHandler implements HttpHandler {

        @Override public void handle(HttpExchange ex) throws IOException {
            String html = "<!DOCTYPE html><html lang='en'><head>"
                + "<meta charset='UTF-8'>"
                + "<meta name='viewport' content='width=device-width,initial-scale=1'>"
                + "<title>360° Panoramic View</title>"
                + "<style>"
                + "*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }"
                + "html, body { height: 100%; background: #0a0a0f; color: #e0e0e0;"
                + "  font-family: 'Segoe UI', sans-serif; overflow: hidden; }"
                + ".container { display: flex; flex-direction: column;"
                + "  align-items: center; justify-content: center;"
                + "  height: 100vh; padding: 16px; gap: 12px; }"
                + "h1 { font-size: 1.4rem; font-weight: 300; letter-spacing: 2px;"
                + "  color: #7ec8e3; text-align: center; flex-shrink: 0; }"
                + ".pano-wrap { width: 100%; flex: 1; min-height: 0;"
                + "  border: 1px solid #2a2a3a; border-radius: 8px; overflow: hidden;"
                + "  display: flex; align-items: center; justify-content: center; }"
                + ".pano-wrap img { width: 100%; height: 100%; object-fit: contain; display: block; }"
                + "</style>"
                + "</head><body>"
                + "<div class='container'>"
                + "  <h1>360° Panoramic Camera System</h1>"
                + "  <div class='pano-wrap'>"
                + "    <img src='/stitch' alt='360° stitched panorama'>"
                + "  </div>"
                + "</div>"
                + "</body></html>";

            byte[] bytes = html.getBytes("UTF-8");
            ex.getResponseHeaders().set("Content-Type", "text/html; charset=UTF-8");
            ex.sendResponseHeaders(200, bytes.length);
            try (OutputStream os = ex.getResponseBody()) { os.write(bytes); }
        }
    }


    //  CORE BLENDING  —  featherStitch

    static Mat featherStitch(Mat[] frames) {
        int N = frames.length;
        int H = TARGET_HEIGHT;
        int W = TARGET_WIDTH;

        int overlap = Math.min(OVERLAP_PX, W / 4);
        int panoW   = W + (N - 1) * (W - overlap);

        Mat accumColor  = Mat.zeros(H, panoW, CvType.CV_32FC3);
        Mat accumWeight = Mat.zeros(H, panoW, CvType.CV_32FC1);

        for (int i = 0; i < N; i++) {
            int xStart = i * (W - overlap);

            Mat weight = buildFeatherMask(H, W, overlap);

            Mat frameF = new Mat();
            frames[i].convertTo(frameF, CvType.CV_32FC3);

            Mat weight3 = new Mat();
            List<Mat> ch = new ArrayList<>();
            ch.add(weight); ch.add(weight); ch.add(weight);
            Core.merge(ch, weight3);

            Mat wFrame = new Mat();
            Core.multiply(frameF, weight3, wFrame);

            int xEnd    = Math.min(xStart + W, panoW);
            int wActual = xEnd - xStart;

            Mat colorRoi  = accumColor.submat(0, H, xStart, xEnd);
            Mat weightRoi = accumWeight.submat(0, H, xStart, xEnd);

            Mat wFrameCrop = wFrame.colRange(0, wActual);
            Mat weightCrop = weight.colRange(0, wActual);

            Core.add(colorRoi,  wFrameCrop, colorRoi);
            Core.add(weightRoi, weightCrop, weightRoi);

            colorRoi.release(); weightRoi.release();
            frameF.release(); weight.release(); weight3.release();
            wFrame.release();
        }

        Mat safeW = new Mat();
        Core.max(accumWeight, new Scalar(1e-6), safeW);

        Mat safeW3 = new Mat();
        List<Mat> wch = new ArrayList<>();
        wch.add(safeW); wch.add(safeW); wch.add(safeW);
        Core.merge(wch, safeW3);

        Mat blended = new Mat();
        Core.divide(accumColor, safeW3, blended);

        Mat result = new Mat();
        blended.convertTo(result, CvType.CV_8UC3);

        accumColor.release(); accumWeight.release();
        safeW.release(); safeW3.release(); blended.release();

        return result;
    }

    static Mat buildFeatherMask(int H, int W, int overlap) {
        Mat mask = new Mat(H, W, CvType.CV_32FC1, new Scalar(1.0));
        for (int x = 0; x < overlap; x++) {
            float alpha = (float) x / overlap;
            for (int y = 0; y < H; y++) {
                mask.put(y, x,          new float[]{ alpha });
                mask.put(y, W - 1 - x,  new float[]{ alpha });
            }
        }
        return mask;
    }


    // SHARED HELPERS

    static byte[] encodeJpeg(Mat frame) {
        MatOfByte buf    = new MatOfByte();
        MatOfInt  params = new MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, 88);
        Imgcodecs.imencode(".jpg", frame, buf, params);
        return buf.toArray();
    }

    static void writeFrame(OutputStream out, byte[] jpeg) throws IOException {
        String header = "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                      + jpeg.length + "\r\n\r\n";
        out.write(header.getBytes("UTF-8"));
        out.write(jpeg);
        out.write("\r\n".getBytes("UTF-8"));
        out.flush();
    }
}
