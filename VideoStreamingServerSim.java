import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;
import com.sun.net.httpserver.HttpServer;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Executors;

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
 * Aufruf: java ... VideoStreamingServerSim [port] [live_sim.bin] [reihenfolge] [modus]
 *   reihenfolge: vier Ziffern 0-3, welche Kamera an Position 1..4 des Panoramas
 *   liegt (Standard 0123).
 *   modus: pano = 360-Grad-Panorama aus allen vier Kameras (Standard; Kamerazuordnung fest,
 *                 'reihenfolge' wird ignoriert),
 *          flat = vier entzerrte Ansichten nebeneinander, raw = Originalbilder nur skaliert
 */
public class VideoStreamingServerSim {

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
    // Kamera 0 = vorne, 1 = links, 2 = rechts, 3 = hinten.
    // Ausrichtung und Linsenparameter neu per Buendelausgleich bestimmt: ca. 7.700 SIFT-Merkmalspaare
    // aus den Ueberlappungen (vorne/links, vorne/rechts, links/hinten, rechts/hinten, 33 Bilder).
    // Kamera 3 (hinten) zusaetzlich auf die neue Aufnahme (1430x1100) nachkalibriert.
    // Jede Kamera wird mit ihrer eigenen Bildbreite skaliert (Werte gelten fuer 1296 px Breite).
    private static final int    PANO_W       = 2400;
    private static final int    PANO_H       = 480;
    private static final double PANO_LAT_TOP = 22.0;
    private static final double PANO_LAT_BOT = -50.0;
    // Fisheye-Modell je Kamera (Pixel bei 1296 px Bildbreite):  r = R90 * t * (1 + PANO_K1 * t^2),  t = theta / 90 Grad
    private static final double[] PANO_CX  = { 648.0, 602.4, 648.0, 648.2 };   // Bildmittelpunkt x (vorher 648 fuer alle)
    private static final double[] PANO_CY  = { 494.5, 539.8, 498.0, 503.8 };   // Bildmittelpunkt y (vorher 504 fuer alle)
    private static final double[] PANO_R90 = { 647.59, 600.51, 582.06, 583.17 }; // vorher 624.1 fuer alle
    private static final double   PANO_K1  = 0.03707;                          // radiale Verzeichnung (vorher 0)
    private static final String   PANO_CALIB_VERSION = "v2 2026-12-15";      // wird beim Start ausgegeben
    // Kamera -> Welt (x rechts, y unten, z vorne), zeilenweise. Kamera 0 bleibt fest (legt den Horizont fest).
    private static final double[][] CAM_ROT = {
        {  1.0,      0.0,      0.0,       0.0,      0.99027,  0.13917,  0.0,     -0.13917,  0.99027 },
        {  0.07136,  0.87580, -0.47739,  -0.02912,  0.48023,  0.87666,  0.99703, -0.04865,  0.05977 },
        { -0.00750, -0.73725,  0.67557,   0.07722,  0.67315,  0.73547, -0.99699,  0.05768,  0.05189 },
        { -0.99673,  0.07758, -0.02271,   0.04083,  0.72558,  0.68692,  0.06977,  0.68374, -0.72638 }
    };
    // Ueberblendung
    private static final double[] BLEND_VALID_DEG = { 88.0, 92.0, 92.0, 88.0 }; // max. Einfallswinkel je Kamera (vorher 85)
    private static final double   BLEND_EDGE_DEG  = 4.0;    // weiches Ausblenden vor diesem Grenzwinkel (vorher harte Kante)
    private static final double   BLEND_MAX_DEG   = 100.0;  // Gewicht (1 - theta/MAX)^EXP (vorher 88)
    private static final double   BLEND_EXP       = 3.0;    // (vorher 2) -> schmalere Naht, weniger Doppelbilder
    // Bildkreis des Objektivs (violetter Rand) und Gehaeuseoeffnung von Kamera 0 und 3 (dunkle Keile oben):
    // {Mitte x, Mitte y, Radius, Ausblendbreite} in Pixeln bei 1296 px Breite; ausserhalb Gewicht 0.
    private static final double[]   LENS_CIRCLE = { 648.0, 504.0, 675.0, 30.0 };
    private static final double[][] HOUSING_CIRCLE = {
        { 643.0, 362.0, 591.0, 40.0 },   // Kamera 0 (vorne): Gehaeuseoeffnung
        null, null,
        { 622.0, 759.0, 668.0, 40.0 }    // Kamera 3 (hinten): Gehaeuse oben
    };
    // Helligkeitsausgleich am Bildrand (Randabschattung): Faktor steigt von 1 (bei VIG_START) auf EDGE_GAIN (ab VIG_END)
    private static final double[] EDGE_GAIN = { 1.31, 1.02, 1.00, 1.06 };
    private static final double   VIG_START_DEG = 45.0, VIG_END_DEG = 75.0;
    private static final int      FILL_OFFSET   = 3;       // Luecken ohne Kamera (oben) aus der naechsten Zeile auffuellen

    private static final int CAMERAS     = 4;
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

        System.out.println("Pano calibration " + PANO_CALIB_VERSION + "  (K1=" + PANO_K1 + ", lens/housing masks, per-camera image size)");

        final Path tmpDir = Files.createTempDirectory("stvss_sim_");
        final Path[] camFiles = new Path[CAMERAS];
        for (int i = 0; i < CAMERAS; i++) {
            camFiles[i] = tmpDir.resolve("camera_" + i + ".ts");
        }
        Runtime.getRuntime().addShutdownHook(new Thread() {
            @Override public void run() { deleteQuietly(camFiles, tmpDir); }
        });

        System.out.println("Reading " + input + " ...");
        long[] packets = demux(input, camFiles);
        for (int i = 0; i < CAMERAS; i++) {
            System.out.println("  camera " + i + ": " + packets[i] + " RTP packets");
            if (packets[i] == 0) {
                System.err.println("No data for camera " + i + " in " + input);
                return;
            }
        }

        Path[] videos = new Path[CAMERAS];
        for (int i = 0; i < CAMERAS; i++) {
            videos[i] = camFiles[order.charAt(i) - '0'];
        }

        HttpServer server = HttpServer.create(new InetSocketAddress(port), 0);

        if (!mode.equals("pano") && !mode.equals("flat") && !mode.equals("raw")) {
            System.err.println("Invalid mode '" + mode + "' (expected pano, flat or raw)");
            return;
        }
        if (mode.equals("pano")) {
            // feste Kamerazuordnung, 'reihenfolge' gilt hier nicht
            server.createContext("/stitch", new StitchHandler(camFiles, true, null));
        } else {
            server.createContext("/stitch", new StitchHandler(videos, false, mode.equals("flat") ? order : null));
        }
        server.createContext("/play",   new PlayerPageHandler());
        server.createContext("/version", ex -> {             // zeigt im Browser, welcher Build auf diesem Port laeuft
            byte[] b = ("VideoStreamingServerSim pano calibration " + PANO_CALIB_VERSION + "\n").getBytes("UTF-8");
            ex.getResponseHeaders().set("Content-Type", "text/plain; charset=UTF-8");
            ex.sendResponseHeaders(200, b.length);
            try (OutputStream os = ex.getResponseBody()) { os.write(b); }
        });
        VisionBridge.install(server, mode, order);   // optional: Python-Vision-Dienst (nur mit -Dvision=on)

        server.setExecutor(Executors.newFixedThreadPool(4));
        server.start();

        System.out.println("Server started  →  http://localhost:" + port + "/play");
    }

    // =========================================================================
    // DEMUX  —  live_sim.bin  ->  one MPEG-TS file per camera

    static long[] demux(Path input, Path[] outFiles) throws IOException {
        long[] count = new long[CAMERAS];
        OutputStream[] outs = new OutputStream[CAMERAS];
        try (InputStream in = new BufferedInputStream(Files.newInputStream(input), 1 << 20)) {
            for (int i = 0; i < CAMERAS; i++) {
                outs[i] = new BufferedOutputStream(Files.newOutputStream(outFiles[i]), 1 << 20);
            }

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

                // nur ganze 188-Byte-TS-Pakete durchreichen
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

    // STITCH HANDLER  —  feather-blend panorama only

    private static class StitchHandler implements HttpHandler {
      private final Path[] videoFiles;
      private final boolean pano;
      private final String dewarpOrder;           // null = nicht entzerren
      private final Mat[][] maps = new Mat[CAMERAS][];
      private PanoMaps panoMaps;
      private int mapW, mapH;
      StitchHandler(Path[] f, boolean pano, String dewarpOrder) {
        this.videoFiles = f; this.pano = pano; this.dewarpOrder = dewarpOrder;
      }
      private int resetCount = 0;

      @Override public void handle(HttpExchange ex) throws IOException {
        if (!"GET".equalsIgnoreCase(ex.getRequestMethod())) {
          ex.sendResponseHeaders(405, -1); return;
        }

        VideoCapture[] caps = new VideoCapture[videoFiles.length];
        for (int i = 0; i < videoFiles.length; i++) {
          caps[i] = new VideoCapture(videoFiles[i].toString());
          if (!caps[i].isOpened()) {
            for (int k = 0; k < i; k++) caps[k].release();
            ex.sendResponseHeaders(500, -1); return;
          }
        }

        ex.getResponseHeaders().set("Content-Type", "multipart/x-mixed-replace; boundary=frame");
        ex.sendResponseHeaders(200, 0);

        try (OutputStream out = ex.getResponseBody()) {
          Mat[] frames  = new Mat[videoFiles.length];
          Mat[] resized = new Mat[videoFiles.length];
          for (int i = 0; i < videoFiles.length; i++) {
            frames[i]  = new Mat();
            resized[i] = new Mat();
          }

          while (true) {
            for (int i = 0; i < caps.length; i++) {
              boolean frameRead = caps[i].read(frames[i]);
              if (!frameRead || frames[i].empty()) {
                // Video ended - close and reopen from start
                caps[i].release();
                caps[i] = new VideoCapture(videoFiles[i].toString());

                if (!caps[i].isOpened()) {
                  System.err.println("Error: Could not reopen video " + i);
                  continue;
                }

                frameRead = caps[i].read(frames[i]);
                if (!frameRead || frames[i].empty()) {
                  System.err.println("Warning: Could not read frame from video " + i + " after reopening");
                  continue;
                }
                resetCount++;
                System.out.println("Video " + i + " restarted (total resets: " + resetCount + ")");
              }
              if (pano) {
                continue;
              }
              if (dewarpOrder != null) {
                Mat[] m = getMaps(dewarpOrder.charAt(i) - '0', frames[i].cols(), frames[i].rows());
                Imgproc.remap(frames[i], resized[i], m[0], m[1], Imgproc.INTER_LINEAR,
                              Core.BORDER_CONSTANT, new Scalar(0, 0, 0));
              } else {
                Imgproc.resize(frames[i], resized[i], new Size(TARGET_WIDTH, TARGET_HEIGHT));
              }
            }

            Mat panorama = pano ? panoStitch(frames, getPanoMaps(frames))
                                : featherStitch(resized);
            VisionBridge.offer(frames);     // optional: Bilder an den Vision-Dienst (nur mit -Dvision=on)
            VisionBridge.draw(panorama);    // optional: Bordsteine/Objekte einzeichnen (nur mit -Dvision=on)
            writeFrame(out, encodeJpeg(panorama));
            panorama.release();
          }
        }
        finally {
          for (VideoCapture c : caps) c.release();
        }

      } // handle()

      private int[] panoW = new int[CAMERAS], panoH = new int[CAMERAS];

      // Jede Kamera mit ihrer eigenen Bildgroesse (die Aufnahmen koennen unterschiedlich gross sein)
      private synchronized PanoMaps getPanoMaps(Mat[] frames) {
        boolean changed = panoMaps == null;
        for (int c = 0; c < CAMERAS; c++) {
          if (frames[c].empty()) continue;   // Kamera kurz ohne Bild: bisherige Tabellen behalten
          if (panoW[c] != frames[c].cols() || panoH[c] != frames[c].rows()) {
            panoW[c] = frames[c].cols(); panoH[c] = frames[c].rows(); changed = true;
          }
        }
        if (changed) {
          for (int c = 0; c < CAMERAS; c++) if (panoW[c] == 0) { panoW[c] = (int) FISH_REF_W; panoH[c] = 1008; }
          panoMaps = buildPanoMaps(panoW.clone(), panoH.clone());
          System.out.println("Pano maps built (" + PANO_CALIB_VERSION + ") for camera sizes "
              + panoW[0] + "x" + panoH[0] + ", " + panoW[1] + "x" + panoH[1] + ", "
              + panoW[2] + "x" + panoH[2] + ", " + panoW[3] + "x" + panoH[3]);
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
    static PanoMaps buildPanoMaps(int[] srcW, int[] srcH) {
        int n = PANO_W * PANO_H;
        float[][] mx = new float[CAMERAS][n], my = new float[CAMERAS][n], w = new float[CAMERAS][n];
        float[][] gain = new float[CAMERAS][n];
        boolean[] covered = new boolean[n];
        double edge = Math.toRadians(BLEND_EDGE_DEG), maxTheta = Math.toRadians(BLEND_MAX_DEG);
        double v0 = Math.toRadians(VIG_START_DEG), v1 = Math.toRadians(VIG_END_DEG);

        for (int y = 0; y < PANO_H; y++) {
            double lat = Math.toRadians(PANO_LAT_TOP - (y + 0.5) / PANO_H * (PANO_LAT_TOP - PANO_LAT_BOT));
            double wy = -Math.sin(lat), cl = Math.cos(lat);
            for (int x = 0; x < PANO_W; x++) {
                double lon = ((x + 0.5) / PANO_W) * 2 * Math.PI - Math.PI;
                double wx = cl * Math.sin(lon), wz = cl * Math.cos(lon);
                int k = y * PANO_W + x;
                double sum = 0;
                for (int c = 0; c < CAMERAS; c++) {
                    double scale = srcW[c] / FISH_REF_W;               // Kalibrierung gilt fuer 1296 px Breite
                    double[] r = CAM_ROT[c];
                    double mX = r[0] * wx + r[3] * wy + r[6] * wz;     // m = R^T * w
                    double mY = r[1] * wx + r[4] * wy + r[7] * wz;
                    double mZ = r[2] * wx + r[5] * wy + r[8] * wz;
                    double theta = Math.acos(Math.max(-1, Math.min(1, mZ)));
                    double t = theta / (Math.PI / 2);
                    double rad = PANO_R90[c] * scale * t * (1 + PANO_K1 * t * t);
                    double len = Math.sqrt(mX * mX + mY * mY);
                    double px = PANO_CX[c] * scale, py = PANO_CY[c] * scale;
                    if (len > 1e-12) { px += rad * mX / len; py += rad * mY / len; }
                    mx[c][k] = (float) px;
                    my[c][k] = (float) py;
                    double valid = Math.toRadians(BLEND_VALID_DEG[c]);
                    if (theta < valid && px >= 0 && px < srcW[c] - 1 && py >= 0 && py < srcH[c] - 1) {
                        double q = Math.pow(Math.max(0, 1 - theta / maxTheta), BLEND_EXP);
                        q *= clamp01((valid - theta) / edge);
                        q *= circleFade(px, py, LENS_CIRCLE, scale);
                        if (HOUSING_CIRCLE[c] != null) q *= circleFade(px, py, HOUSING_CIRCLE[c], scale);
                        w[c][k] = (float) q;
                        sum += q;
                    }
                    double s = clamp01((theta - v0) / (v1 - v0));
                    gain[c][k] = (float) (1 + (EDGE_GAIN[c] - 1) * s * s * (3 - 2 * s));
                }
                if (sum > 1e-9) {
                    covered[k] = true;
                    for (int c = 0; c < CAMERAS; c++) w[c][k] /= (float) sum;
                }
            }
        }

        // Pixel ohne Kamera (oberer Rand, ausserhalb aller Bildkreise): Abbildung der naechsten
        // abgedeckten Zeile derselben Spalte uebernehmen statt schwarz zu lassen
        for (int x = 0; x < PANO_W; x++) {
            int prev = -1;
            int[] near = new int[PANO_H];
            for (int y = 0; y < PANO_H; y++) { if (covered[y * PANO_W + x]) prev = y; near[y] = prev; }
            int next = -1;
            for (int y = PANO_H - 1; y >= 0; y--) {
                if (covered[y * PANO_W + x]) { next = y; continue; }
                int src;
                if (near[y] < 0 && next < 0) continue;
                if (near[y] < 0) src = Math.min(PANO_H - 1, next + FILL_OFFSET);
                else if (next < 0 || y - near[y] <= next - y) src = Math.max(0, near[y] - FILL_OFFSET);
                else src = Math.min(PANO_H - 1, next + FILL_OFFSET);
                int k = y * PANO_W + x, ks = src * PANO_W + x;
                for (int c = 0; c < CAMERAS; c++) {
                    mx[c][k] = mx[c][ks]; my[c][k] = my[c][ks]; w[c][k] = w[c][ks]; gain[c][k] = gain[c][ks];
                }
            }
        }
        for (int c = 0; c < CAMERAS; c++)
            for (int k = 0; k < n; k++) w[c][k] *= gain[c][k];   // Helligkeitsausgleich ins Gewicht einrechnen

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

    private static double clamp01(double v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }

    /** 1 innerhalb des Kreises, 0 ausserhalb, dazwischen linear ueber die Ausblendbreite. */
    private static double circleFade(double px, double py, double[] circ, double scale) {
        double d = circ[2] * scale - Math.hypot(px - circ[0] * scale, py - circ[1] * scale);
        return clamp01(d / (circ[3] * scale));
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
                + "  <h1>360° Panoramic Camera System <small style='font-size:0.7rem;color:#888'>calib " + PANO_CALIB_VERSION + "</small></h1>"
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
