import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReferenceArray;

import org.opencv.core.*;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;

/**
 * Optionale Anbindung an den Python-Vision-Dienst (vision/service.py): Bordstein-Erkennung (Segmentierung)
 * und Objekterkennung (YOLO). Reiner Zusatz: ohne  -Dvision=on  tut diese Klasse nichts (kein Thread, kein Netz,
 * keine zusaetzlichen URLs), der Server verhaelt sich exakt wie vorher.
 *
 * Datenfluss (wie im Maven-Projekt, Klasse VisionSidecar):
 *   Java   --(JPEG je Kamera, entzerrte 640x360-Ansicht, ~10 Hz)-->   POST http://127.0.0.1:8765/frame
 *   Python --(Bordsteine + Objekte in Kamerapixeln, JSON)------->   POST http://localhost:<port>/api/v1/vision/detections
 * Die Ergebnisse werden in Kamerapixeln geliefert und hier mit derselben Geometrie wie buildPanoMaps / buildFlatMaps
 * in das ausgegebene Bild (pano, flat oder raw) umgerechnet und eingezeichnet: Bordstein pink, Objekte als Rahmen.
 *
 * Schalter (System-Properties):
 *   -Dvision=on                       einschalten (Standard: aus)
 *   -Dvision.url=http://127.0.0.1:8765  Adresse des Python-Dienstes
 *   -Dvision.hz=10                    Bilder pro Sekunde und Kamera an den Dienst
 *   -Dvision.overlay=false            nur Ergebnisse annehmen (/api/v1/vision/detections), nichts einzeichnen
 *   -Dvision.pitch=8,38,36,42         Neigung der an den Dienst geschickten Ansichten je Kamera (Grad, wie FLAT_PITCH)
 *   -Dvision.staleMs=2000             aeltere Ergebnisse werden nicht mehr gezeichnet
 *
 * Zusaetzliche URLs (nur mit -Dvision=on):
 *   POST/GET /api/v1/vision/detections   Ergebnis des Dienstes (GET = letztes Ergebnis, z.B. fuer Tests)
 *   GET      /api/v1/vision/status       Verbindungszustand, Zaehler
 */
public final class VisionBridge {

    // ---- Schalter -------------------------------------------------------------------------------------------
    static final boolean ENABLED = isOn(System.getProperty("vision", "off"));
    private static final String BASE = System.getProperty("vision.url", "http://127.0.0.1:8765").replaceAll("/+$", "");
    private static final long INTERVAL_MS = (long) (1000.0 / Math.max(0.5, Double.parseDouble(System.getProperty("vision.hz", "10"))));
    private static final boolean OVERLAY = !"false".equalsIgnoreCase(System.getProperty("vision.overlay", "true"));
    private static final long STALE_MS = Long.getLong("vision.staleMs", 2000L);
    private static final long RETRY_MS = 5000L;
    private static final int JPEG_QUALITY = 85;

    // ---- Geometrie: Kopie der Konstanten aus VideoStreamingServerSim / VideoStreamingServerFFmpeg -------------
    private static final int    CAMERAS      = 4;
    private static final String[] CAM_NAMES  = { "front", "left", "right", "rear" };   // Kamera 0..3 im Modus pano
    private static final int    VIEW_W       = 640, VIEW_H = 360;                     // TARGET_WIDTH/HEIGHT
    private static final int    OVERLAP_PX   = 80;
    private static final double FISH_REF_W   = 1296.0, FISH_CX = 648.0, FISH_CY = 504.0, FISH_R90 = 640.0;
    private static final double FLAT_HFOV    = 100.0;
    private static final double[] FLAT_PITCH = { 8.0, 38.0, 36.0, 42.0 };
    private static final int    PANO_W       = 2400, PANO_H = 480;
    private static final double PANO_LAT_TOP = 22.0, PANO_LAT_BOT = -50.0;
    // Panorama-Kalibrierung, identisch mit VideoStreamingServerSim (PANO_CX/CY/R90/K1, CAM_ROT)
    private static final double[] PANO_CX  = { 648.0, 602.4, 648.0, 648.2 };
    private static final double[] PANO_CY  = { 494.5, 539.8, 498.0, 503.8 };
    private static final double[] PANO_R90 = { 647.59, 600.51, 582.06, 583.17 };
    private static final double   PANO_K1  = 0.03707;
    private static final double[][] CAM_ROT = {
        {  1.0,      0.0,      0.0,       0.0,      0.99027,  0.13917,  0.0,     -0.13917,  0.99027 },
        {  0.07136,  0.87580, -0.47739,  -0.02912,  0.48023,  0.87666,  0.99703, -0.04865,  0.05977 },
        { -0.00750, -0.73725,  0.67557,   0.07722,  0.67315,  0.73547, -0.99699,  0.05768,  0.05189 },
        { -0.99673,  0.07758, -0.02271,   0.04083,  0.72558,  0.68692,  0.06977,  0.68374, -0.72638 }
    };
    private static final double[] PITCH = parsePitch(System.getProperty("vision.pitch"));

    private static final Scalar PINK = new Scalar(180, 105, 255), BLACK = new Scalar(0, 0, 0);

    // ---- Zustand --------------------------------------------------------------------------------------------
    private static volatile String mode = "pano";
    private static volatile int[] slotCam = { 0, 1, 2, 3 };            // Bildposition i im Ausgabebild -> Kamera
    private static volatile int srcW = 1296, srcH = 1008;               // Groesse der Fisheye-Rohbilder
    private static final AtomicReferenceArray<Mat> pending = new AtomicReferenceArray<>(CAMERAS);
    private static final Mat[][] viewMaps = new Mat[CAMERAS][];
    private static int viewMapW, viewMapH;
    private static volatile long lastOfferMs = 0, backoffUntilMs = 0;
    private static volatile boolean reachable = true;
    private static Thread worker;
    private static final AtomicLong frameId = new AtomicLong(), sent = new AtomicLong(), failed = new AtomicLong(),
                                    received = new AtomicLong();
    private static volatile String latestJson = "";
    private static volatile long latestMs = 0;
    private static volatile String parsedSrc = null;
    private static volatile List<Shape> shapes = new ArrayList<>();

    private VisionBridge() { }

    // =========================================================================================================
    // Einhaengen (aus main(), nach createContext("/play"))

    /** Registriert die Vision-URLs. Ohne -Dvision=on passiert nichts. */
    static void install(HttpServer server, String outMode, String order) {
        if (!ENABLED) return;
        mode = outMode;
        int[] s = new int[CAMERAS];
        for (int i = 0; i < CAMERAS; i++) s[i] = "pano".equals(outMode) ? i : order.charAt(i) - '0';
        slotCam = s;
        server.createContext("/api/v1/vision/detections", VisionBridge::handleDetections);
        server.createContext("/api/v1/vision/status", VisionBridge::handleStatus);
        System.out.println("[VISION] on: camera views -> " + BASE + "/frame (" + Math.round(1000.0 / INTERVAL_MS)
                + " Hz), results <- /api/v1/vision/detections, overlay=" + OVERLAY + ", status: /api/v1/vision/status");
    }

    // =========================================================================================================
    // Bilder an den Dienst (aus der Stitch-Schleife). Blockiert nie, wirft nie.

    /** frames[i] = Rohbild (Fisheye) an Bildposition i, so wie es die Stitch-Schleife gerade benutzt. */
    static void offer(Mat[] frames) {
        if (!ENABLED || frames == null) return;
        try {
            long now = System.currentTimeMillis();
            if (now - lastOfferMs < INTERVAL_MS || now < backoffUntilMs) return;
            lastOfferMs = now;
            ensureWorker();
            int[] s = slotCam;
            for (int i = 0; i < frames.length && i < CAMERAS; i++) {
                Mat f = frames[i];
                if (f == null || f.empty()) continue;
                srcW = f.cols(); srcH = f.rows();
                Mat old = pending.getAndSet(s[i], f.clone());
                if (old != null) old.release();
            }
        } catch (Throwable t) {
            System.err.println("[VISION] offer: " + t);
        }
    }

    private static synchronized void ensureWorker() {
        if (worker != null) return;
        worker = new Thread(VisionBridge::sendLoop, "vision-sender");
        worker.setDaemon(true);
        worker.start();
    }

    private static void sendLoop() {
        Mat view = new Mat();
        while (true) {
            boolean didWork = false;
            for (int cam = 0; cam < CAMERAS; cam++) {
                Mat raw = pending.getAndSet(cam, null);
                if (raw == null) continue;
                didWork = true;
                try {
                    if (System.currentTimeMillis() < backoffUntilMs) continue;
                    Mat[] m = viewMaps(cam, raw.cols(), raw.rows());
                    Imgproc.remap(raw, view, m[0], m[1], Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, BLACK);
                    postFrame(CAM_NAMES[cam], view);
                    sent.incrementAndGet();
                    if (!reachable) { reachable = true; System.out.println("[VISION] vision service connected (" + BASE + ")"); }
                } catch (Throwable t) {
                    failed.incrementAndGet();
                    backoffUntilMs = System.currentTimeMillis() + RETRY_MS;
                    if (reachable) {
                        reachable = false;
                        System.err.println("[VISION] vision service not reachable at " + BASE + " (" + t.getClass().getSimpleName()
                                + ": " + t.getMessage() + ") - retrying every " + (RETRY_MS / 1000) + " s, video continues");
                    }
                } finally {
                    raw.release();
                }
            }
            if (!didWork) { try { Thread.sleep(8); } catch (InterruptedException e) { return; } }
        }
    }

    private static void postFrame(String camera, Mat bgr) throws IOException {
        MatOfByte jpg = new MatOfByte();
        try {
            if (!Imgcodecs.imencode(".jpg", bgr, jpg, new MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, JPEG_QUALITY)))
                throw new IOException("jpeg encode failed");
            String b = "----livefeedvision" + Long.toHexString(System.nanoTime());
            ByteArrayOutputStream body = new ByteArrayOutputStream((int) jpg.total() + 1024);
            field(body, b, "camera", camera);
            field(body, b, "frameId", Long.toString(frameId.incrementAndGet()));
            field(body, b, "timestampMs", Long.toString(System.currentTimeMillis()));
            field(body, b, "width", Integer.toString(bgr.cols()));
            field(body, b, "height", Integer.toString(bgr.rows()));
            body.write(("--" + b + "\r\nContent-Disposition: form-data; name=\"image\"; filename=\"f.jpg\"\r\n"
                    + "Content-Type: image/jpeg\r\n\r\n").getBytes(StandardCharsets.US_ASCII));
            body.write(jpg.toArray());
            body.write(("\r\n--" + b + "--\r\n").getBytes(StandardCharsets.US_ASCII));

            HttpURLConnection c = (HttpURLConnection) URI.create(BASE + "/frame").toURL().openConnection();
            c.setConnectTimeout(400);
            c.setReadTimeout(2000);
            c.setDoOutput(true);
            c.setRequestMethod("POST");
            c.setRequestProperty("Content-Type", "multipart/form-data; boundary=" + b);
            c.setFixedLengthStreamingMode(body.size());
            try (OutputStream os = c.getOutputStream()) { body.writeTo(os); }
            int code = c.getResponseCode();
            try (InputStream in = code >= 400 ? c.getErrorStream() : c.getInputStream()) { if (in != null) in.readAllBytes(); }
            c.disconnect();
            if (code != 200) throw new IOException("vision service answered HTTP " + code);
        } finally {
            jpg.release();
        }
    }

    private static void field(ByteArrayOutputStream o, String boundary, String name, String value) throws IOException {
        o.write(("--" + boundary + "\r\nContent-Disposition: form-data; name=\"" + name + "\"\r\n\r\n" + value + "\r\n")
                .getBytes(StandardCharsets.UTF_8));
    }

    /** Entzerrte Ansicht je Kamera (wie buildFlatMaps, Neigung aus -Dvision.pitch). */
    private static synchronized Mat[] viewMaps(int cam, int w, int h) {
        if (w != viewMapW || h != viewMapH) {
            java.util.Arrays.fill(viewMaps, null);
            viewMapW = w; viewMapH = h;
        }
        if (viewMaps[cam] == null) {
            float[] mx = new float[VIEW_W * VIEW_H], my = new float[VIEW_W * VIEW_H];
            for (int y = 0; y < VIEW_H; y++) {
                for (int x = 0; x < VIEW_W; x++) {
                    double[] p = viewToFisheye(cam, x, y, w);
                    mx[y * VIEW_W + x] = (float) p[0];
                    my[y * VIEW_W + x] = (float) p[1];
                }
            }
            Mat a = new Mat(VIEW_H, VIEW_W, CvType.CV_32FC1), b = new Mat(VIEW_H, VIEW_W, CvType.CV_32FC1);
            a.put(0, 0, mx);
            b.put(0, 0, my);
            viewMaps[cam] = new Mat[] { a, b };
        }
        return viewMaps[cam];
    }

    // =========================================================================================================
    // Geometrie: Pixel der entzerrten Ansicht -> Fisheye -> Ausgabebild

    private static double viewFocal() { return (VIEW_W / 2.0) / Math.tan(Math.toRadians(FLAT_HFOV) / 2); }

    /** {theta, phi} des Sichtstrahls im Kamerasystem fuer Pixel (x,y) der entzerrten Ansicht (wie buildFlatMaps). */
    private static double[] viewRay(int cam, double x, double y) {
        double f = viewFocal();
        double p = Math.toRadians(PITCH[cam]), cp = Math.cos(p), sp = Math.sin(p);
        double vx = (x - (VIEW_W - 1) / 2.0) / f;
        double vy = (y - (VIEW_H - 1) / 2.0) / f;
        double ry = vy * cp - sp, rz = vy * sp + cp;
        return new double[] { Math.atan2(Math.sqrt(vx * vx + ry * ry), rz), Math.atan2(ry, vx) };
    }

    static double[] viewToFisheye(int cam, double x, double y, int fishW) {
        double s = fishW / FISH_REF_W;
        double[] tp = viewRay(cam, x, y);
        double r = FISH_R90 * s * tp[0] / (Math.PI / 2);
        return new double[] { FISH_CX * s + r * Math.cos(tp[1]), FISH_CY * s + r * Math.sin(tp[1]) };
    }

    /** Pixel (x,y) eines imgW x imgH grossen Bildes, das der Dienst fuer Kamera cam bekam -> Ausgabebild. null = nicht abbildbar. */
    static double[] toOutput(int cam, double x, double y, int imgW, int imgH) {
        if (imgW > 0 && imgW != VIEW_W) x = x * VIEW_W / imgW;
        if (imgH > 0 && imgH != VIEW_H) y = y * VIEW_H / imgH;
        String m = mode;
        if ("pano".equals(m)) {
            double[] tp = viewRay(cam, x, y);
            // Fisheye-Pixel (bei 1296 px Breite) wie in der flat-Ansicht, dann mit dem Pano-Modell
            // der Kamera zurueckgerechnet:  r = R90 * t * (1 + K1 * t^2),  theta = t * 90 Grad
            double fr = FISH_R90 * tp[0] / (Math.PI / 2);
            double fx = FISH_CX + fr * Math.cos(tp[1]) - PANO_CX[cam];
            double fy = FISH_CY + fr * Math.sin(tp[1]) - PANO_CY[cam];
            double rn = Math.sqrt(fx * fx + fy * fy) / PANO_R90[cam], t = rn;
            for (int it = 0; it < 8; it++) t -= (t * (1 + PANO_K1 * t * t) - rn) / (1 + 3 * PANO_K1 * t * t);
            double th = t * (Math.PI / 2), ph = Math.atan2(fy, fx);
            double mX = Math.sin(th) * Math.cos(ph), mY = Math.sin(th) * Math.sin(ph), mZ = Math.cos(th);
            double[] r = CAM_ROT[cam];
            double wx = r[0] * mX + r[1] * mY + r[2] * mZ;   // w = R * m  (buildPanoMaps: m = R^T * w)
            double wy = r[3] * mX + r[4] * mY + r[5] * mZ;
            double wz = r[6] * mX + r[7] * mY + r[8] * mZ;
            double lon = Math.atan2(wx, wz);
            double lat = Math.toDegrees(Math.asin(Math.max(-1, Math.min(1, -wy))));
            return new double[] { (lon + Math.PI) / (2 * Math.PI) * PANO_W - 0.5,
                                  (PANO_LAT_TOP - lat) / (PANO_LAT_TOP - PANO_LAT_BOT) * PANO_H - 0.5 };
        }
        int slot = -1;
        int[] s = slotCam;
        for (int i = 0; i < s.length; i++) if (s[i] == cam) { slot = i; break; }
        if (slot < 0) return null;
        double x0 = slot * (VIEW_W - Math.min(OVERLAP_PX, VIEW_W / 4));
        if ("flat".equals(m)) {
            if (Math.abs(PITCH[cam] - FLAT_PITCH[cam]) > 1e-9) {          // andere Neigung als die flat-Ansicht: ueber Fisheye umrechnen
                double[] f = viewToFisheye(cam, x, y, srcW);
                double[] v = fisheyeToFlat(cam, f[0], f[1], srcW);
                if (v == null) return null;
                x = v[0]; y = v[1];
            }
            return new double[] { x0 + x, y };
        }
        double[] f = viewToFisheye(cam, x, y, srcW);                      // raw: skaliertes Fisheye-Bild
        return new double[] { x0 + f[0] * VIEW_W / srcW, f[1] * VIEW_H / srcH };
    }

    /** Fisheye-Pixel -> Pixel der flat-Ansicht (FLAT_PITCH). */
    private static double[] fisheyeToFlat(int cam, double px, double py, int fishW) {
        double s = fishW / FISH_REF_W;
        double dx = px - FISH_CX * s, dy = py - FISH_CY * s;
        double th = Math.sqrt(dx * dx + dy * dy) / (FISH_R90 * s) * (Math.PI / 2), ph = Math.atan2(dy, dx);
        double cx = Math.sin(th) * Math.cos(ph), cy = Math.sin(th) * Math.sin(ph), cz = Math.cos(th);
        double p = Math.toRadians(FLAT_PITCH[cam]), cp = Math.cos(p), sp = Math.sin(p);
        double vy = cy * cp + cz * sp, vz = -cy * sp + cz * cp;           // Drehung zurueck
        if (vz <= 1e-6) return null;
        double f = viewFocal();
        return new double[] { cx / vz * f + (VIEW_W - 1) / 2.0, vy / vz * f + (VIEW_H - 1) / 2.0 };
    }

    // =========================================================================================================
    // Einzeichnen (aus der Stitch-Schleife, direkt vor encodeJpeg)

    private static final class Shape {
        final List<List<Point>> lines;   // Polylinien im Ausgabebild (an der 360-Grad-Naht aufgetrennt)
        final Scalar color; final String text; final int thickness;
        Shape(List<List<Point>> l, Scalar c, String t, int th) { lines = l; color = c; text = t; thickness = th; }
    }

    static void draw(Mat out) {
        if (!ENABLED || !OVERLAY || out == null || out.empty()) return;
        try {
            if (System.currentTimeMillis() - latestMs > STALE_MS) return;
            String j = latestJson;
            if (j != parsedSrc) { shapes = parse(j); parsedSrc = j; }
            for (Shape s : shapes) {
                Point label = null;
                for (List<Point> l : s.lines) {
                    if (l.size() < 2) continue;
                    Imgproc.polylines(out, List.of(new MatOfPoint(l.toArray(new Point[0]))), false, s.color, s.thickness, Imgproc.LINE_AA);
                    for (Point p : l) if (label == null || p.y < label.y) label = p;
                }
                if (label != null && !s.text.isEmpty()) {
                    Point at = new Point(Math.max(2, label.x + 4), Math.max(16, label.y - 6));
                    Imgproc.putText(out, s.text, at, Imgproc.FONT_HERSHEY_SIMPLEX, 0.55, BLACK, 4);
                    Imgproc.putText(out, s.text, at, Imgproc.FONT_HERSHEY_SIMPLEX, 0.55, s.color, 2);
                }
            }
        } catch (Throwable t) {
            System.err.println("[VISION] draw: " + t);
        }
    }

    @SuppressWarnings("unchecked")
    private static List<Shape> parse(String j) {
        List<Shape> out = new ArrayList<>();
        if (j == null || j.isEmpty()) return out;
        try {
            Map<String, Object> msg = (Map<String, Object>) new Json(j).value();
            for (Object o : list(msg.get("detections"))) {                         // Bordsteine
                Map<String, Object> d = (Map<String, Object>) o;
                int cam = camIndex(d.get("camera"));
                if (cam < 0 || !Boolean.TRUE.equals(d.get("detectionValid"))) continue;
                Object pts = d.containsKey("contourCameraPixels") ? d.get("contourCameraPixels")
                           : "CAMERA_PIXELS".equals(d.get("coordinateSpace")) ? d.get("contour") : null;
                int w = (int) num(d.get("imageWidth"), VIEW_W), h = (int) num(d.get("imageHeight"), VIEW_H);
                List<double[]> poly = new ArrayList<>();
                for (Object p : list(pts)) {
                    List<Object> q = (List<Object>) p;
                    if (q.size() >= 2) poly.add(new double[] { num(q.get(0), 0), num(q.get(1), 0) });
                }
                if (poly.size() < 2) continue;
                String txt = "CURB " + CAM_NAMES[cam]
                        + (Boolean.TRUE.equals(d.get("distanceValid")) ? String.format(Locale.ROOT, " %.2fm", num(d.get("distanceM"), 0)) : "");
                out.add(new Shape(project(cam, densify(poly, false), w, h), PINK, txt, 3));
            }
            for (Object o : list(msg.get("obstacles"))) {                           // Objekte (YOLO)
                Map<String, Object> d = (Map<String, Object>) o;
                int cam = camIndex(d.get("camera"));
                List<Object> b = list(d.get("bbox"));
                if (cam < 0 || b.size() < 4) continue;
                double x0 = num(b.get(0), 0), y0 = num(b.get(1), 0), x1 = num(b.get(2), 0), y1 = num(b.get(3), 0);
                List<double[]> box = new ArrayList<>();
                box.add(new double[] { x0, y0 }); box.add(new double[] { x1, y0 });
                box.add(new double[] { x1, y1 }); box.add(new double[] { x0, y1 }); box.add(new double[] { x0, y0 });
                int w = (int) num(d.get("imageWidth"), VIEW_W), h = (int) num(d.get("imageHeight"), VIEW_H);
                double dist = num(d.get("distanceM"), Double.NaN);
                Scalar c = Double.isNaN(dist) || dist >= 2.0 ? new Scalar(0, 220, 0)
                         : dist >= 1.0 ? new Scalar(0, 220, 255) : new Scalar(0, 0, 255);
                String txt = String.valueOf(d.getOrDefault("label", "object"))
                        + (Double.isNaN(dist) ? "" : String.format(Locale.ROOT, " %s%.1fm",
                                Boolean.TRUE.equals(d.get("distanceEstimated")) ? "~" : "", dist));
                out.add(new Shape(project(cam, densify(box, true), w, h), c, txt, 2));
            }
        } catch (RuntimeException e) {
            // unlesbare Nachricht: nichts zeichnen
        }
        return out;
    }

    /** Zwischenpunkte einfuegen, damit Linien im Panorama der Verzerrung folgen. */
    private static List<double[]> densify(List<double[]> pts, boolean always) {
        List<double[]> out = new ArrayList<>();
        for (int i = 0; i < pts.size(); i++) {
            double[] a = pts.get(i);
            out.add(a);
            if (i + 1 >= pts.size()) break;
            double[] b = pts.get(i + 1);
            int n = (int) Math.min(16, Math.hypot(b[0] - a[0], b[1] - a[1]) / 12);
            if (!always && n < 1) continue;
            for (int k = 1; k <= n; k++) {
                double t = (double) k / (n + 1);
                out.add(new double[] { a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]) });
            }
        }
        return out;
    }

    private static List<List<Point>> project(int cam, List<double[]> pts, int w, int h) {
        List<List<Point>> lines = new ArrayList<>();
        List<Point> cur = new ArrayList<>();
        Point prev = null;
        for (double[] p : pts) {
            double[] o = toOutput(cam, p[0], p[1], w, h);
            if (o == null) { if (cur.size() > 1) lines.add(cur); cur = new ArrayList<>(); prev = null; continue; }
            Point q = new Point(o[0], o[1]);
            if (prev != null && "pano".equals(mode) && Math.abs(q.x - prev.x) > PANO_W / 2.0) {   // ueber die 360-Grad-Naht
                if (cur.size() > 1) lines.add(cur);
                cur = new ArrayList<>();
            }
            cur.add(q);
            prev = q;
        }
        if (cur.size() > 1) lines.add(cur);
        return lines;
    }

    private static int camIndex(Object name) {
        String n = name == null ? "" : name.toString().trim().toLowerCase(Locale.ROOT);
        for (int i = 0; i < CAM_NAMES.length; i++) if (CAM_NAMES[i].equals(n)) return i;
        return -1;
    }

    @SuppressWarnings("unchecked")
    private static List<Object> list(Object o) { return o instanceof List ? (List<Object>) o : new ArrayList<>(); }
    private static double num(Object o, double dflt) { return o instanceof Number ? ((Number) o).doubleValue() : dflt; }

    // =========================================================================================================
    // HTTP

    private static void handleDetections(HttpExchange ex) throws IOException {
        try {
            if ("GET".equalsIgnoreCase(ex.getRequestMethod())) {
                String j = latestJson;
                if (j.isEmpty()) { ex.sendResponseHeaders(204, -1); ex.close(); return; }
                send(ex, 200, j);
                return;
            }
            if (!"POST".equalsIgnoreCase(ex.getRequestMethod())) { ex.sendResponseHeaders(405, -1); ex.close(); return; }
            String body = new String(ex.getRequestBody().readNBytes(1 << 20), StandardCharsets.UTF_8);
            new Json(body).value();                                     // nur pruefen, dass es JSON ist
            latestJson = body;
            latestMs = System.currentTimeMillis();
            received.incrementAndGet();
            send(ex, 200, "{\"ok\":true}");
        } catch (Throwable t) {
            try { send(ex, 400, "{\"error\":\"bad message\"}"); } catch (Throwable ignored) { }
        }
    }

    private static void handleStatus(HttpExchange ex) throws IOException {
        long age = latestMs == 0 ? -1 : System.currentTimeMillis() - latestMs;
        send(ex, 200, "{\"enabled\":true,\"serviceUrl\":\"" + BASE + "\",\"mode\":\"" + mode + "\",\"serviceReachable\":" + reachable
                + ",\"framesSent\":" + sent.get() + ",\"sendFailures\":" + failed.get() + ",\"resultsReceived\":" + received.get()
                + ",\"lastResultAgeMs\":" + age + ",\"overlay\":" + OVERLAY + "}");
    }

    private static void send(HttpExchange ex, int code, String json) throws IOException {
        byte[] b = json.getBytes(StandardCharsets.UTF_8);
        ex.getResponseHeaders().set("Content-Type", "application/json; charset=UTF-8");
        ex.sendResponseHeaders(code, b.length);
        try (OutputStream os = ex.getResponseBody()) { os.write(b); }
    }

    // =========================================================================================================
    // Hilfen

    private static boolean isOn(String v) {
        v = v == null ? "" : v.trim().toLowerCase(Locale.ROOT);
        return v.equals("on") || v.equals("true") || v.equals("1") || v.equals("yes");
    }

    private static double[] parsePitch(String s) {
        double[] p = FLAT_PITCH.clone();
        if (s == null || s.isBlank()) return p;
        String[] a = s.split(",");
        for (int i = 0; i < a.length && i < CAMERAS; i++) {
            try { p[i] = Double.parseDouble(a[i].trim()); } catch (NumberFormatException ignored) { }
        }
        return p;
    }

    /** Minimaler JSON-Leser (Objekt -> Map, Feld -> List, Zahl -> Double, true/false, null, String). */
    private static final class Json {
        private final String s; private int i;
        Json(String s) { this.s = s; }
        Object value() { Object v = read(); ws(); if (i != s.length()) throw err(); return v; }
        private Object read() {
            ws();
            if (i >= s.length()) throw err();
            char c = s.charAt(i);
            if (c == '{') {
                i++; Map<String, Object> m = new LinkedHashMap<>(); ws();
                if (peek('}')) { i++; return m; }
                while (true) {
                    ws(); String k = str(); ws(); expect(':'); m.put(k, read()); ws();
                    if (peek(',')) { i++; continue; }
                    expect('}'); return m;
                }
            }
            if (c == '[') {
                i++; List<Object> l = new ArrayList<>(); ws();
                if (peek(']')) { i++; return l; }
                while (true) {
                    l.add(read()); ws();
                    if (peek(',')) { i++; continue; }
                    expect(']'); return l;
                }
            }
            if (c == '"') return str();
            if (s.startsWith("true", i))  { i += 4; return Boolean.TRUE; }
            if (s.startsWith("false", i)) { i += 5; return Boolean.FALSE; }
            if (s.startsWith("null", i))  { i += 4; return null; }
            if (s.startsWith("NaN", i))   { i += 3; return Double.NaN; }
            int st = i;
            while (i < s.length() && "+-0123456789.eE".indexOf(s.charAt(i)) >= 0) i++;
            if (st == i) throw err();
            return Double.parseDouble(s.substring(st, i));
        }
        private String str() {
            expect('"');
            StringBuilder b = new StringBuilder();
            while (true) {
                if (i >= s.length()) throw err();
                char c = s.charAt(i++);
                if (c == '"') return b.toString();
                if (c != '\\') { b.append(c); continue; }
                char e = s.charAt(i++);
                switch (e) {
                    case 'n': b.append('\n'); break;
                    case 't': b.append('\t'); break;
                    case 'r': b.append('\r'); break;
                    case 'b': b.append('\b'); break;
                    case 'f': b.append('\f'); break;
                    case 'u': b.append((char) Integer.parseInt(s.substring(i, i + 4), 16)); i += 4; break;
                    default:  b.append(e);
                }
            }
        }
        private void ws() { while (i < s.length() && Character.isWhitespace(s.charAt(i))) i++; }
        private boolean peek(char c) { return i < s.length() && s.charAt(i) == c; }
        private void expect(char c) { if (!peek(c)) throw err(); i++; }
        private IllegalArgumentException err() { return new IllegalArgumentException("bad JSON at " + i); }
    }
}
