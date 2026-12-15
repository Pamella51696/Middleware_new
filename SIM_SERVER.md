# Kamera-Simulation aus CANoe-Mitschnitt

Kurzüberblick: Aus **einer** aufgezeichneten Datei (`live_sim.bin`) werden vier Fisheye-Kamerastreams
rekonstruiert, entzerrt, zu einem 360°-Panorama zusammengesetzt und als MJPEG per HTTP bereitgestellt,
so wie es der echte `VideoStreamingServer` tut.

## 1. Ergebnis

| | |
|---|---|
| Eingabe | `live_sim.bin` (ca. 590 MB, enthält alle vier Kameras) |
| Ausgabe | `http://<host>:<port>/play` (Webseite), `/stitch` (MJPEG-Stream) |
| Bild | 360°-Panorama, 2400×480 px, Breite +22° … −50° |
| Quelle | 4 × Fisheye ca. 180°, 1296×1008 px, je ca. 955 Frames |
| Technik | Java (Server) + OpenCV 4.12; läuft unter Windows/Cygwin und Debian |

## 2. Verarbeitungskette

```
CANoe-Mitschnitt (pcapng)
   → Ethernet/RTP-Pakete je Kamera extrahieren
   → live_sim.bin  (zeitgestempelter Paketstrom, alle 4 Kameras)
   → Server: Demux in 4 MPEG-TS-Ströme
   → Decodierung (OpenCV VideoCapture)
   → Fisheye-Entzerrung + Zusammenfügen (Remap, Überblendung)
   → JPEG-Kodierung → MJPEG über HTTP
```

### 2.1 Datenformat `live_sim.bin`
- Kopf: 8 Byte Magic `SEESTRM1`.
- Danach je Paket: `u64` Zeitstempel, `u8` Kamera-Nr. (0..3 = a..d), `u16` Länge, Nutzdaten (RTP mit MPEG-TS).
- Das Format ist bewusst einfach gehalten. Es bewahrt Reihenfolge, Zuordnung und Zeitstempel der
  Originalpakete, ist also nah an dem, was später ein Live-Feed liefern würde.

### 2.2 Extraktion der vier Streams
- Beim Start liest der Server die Datei einmal durch und schreibt je Kamera eine temporäre `.ts`-Datei.
- Diese wird mit OpenCV decodiert. Die temporären Dateien werden beim normalen Beenden gelöscht.
- Startzeit ca. 30 s (einmaliges Demuxen).

### 2.3 Entzerrung
- Modell: **äquidistantes Fisheye** (Bildradius proportional zum Einfallswinkel),
  Bildmitte (648, 504), 640 px bei 90° (aus dem Bild geschätzt und per Abgleich leicht nachkorrigiert, Faktor 0,975).
- Jedes Panorama-Pixel wird als Strahl im Fahrzeugkoordinatensystem berechnet, in jede Kamera
  projiziert und dort abgetastet (`remap`). Die Abbildungstabellen werden einmal berechnet,
  danach ist es pro Frame nur noch ein `remap` je Kamera.
- Die Kameras sind unterschiedlich geneigt (vorne ≈ 8°, Seiten/Heck ≈ 45–52° nach unten).
  Die Neigung wird über die Kamerarotation ausgeglichen.

### 2.4 Ausrichtung der Kameras (Kalibrierung ohne Kalibriertarget)
- Zwischen benachbarten Kameras (a↔links, a↔rechts, Heck↔links, Heck↔rechts) wurden
  SIFT-Merkmale in den Überlappungsbereichen gematcht, über 15 Frames.
- Aus den Treffern wurden Yaw/Pitch/Roll jeder Kamera per robuster Ausgleichsrechnung
  (Soft-L1, iterativ mit Ausreißer-Ausschluss) bestimmt. Kamera a ist die Referenz.
- Restfehler an den Nähten: im Median ca. **0,3–0,9°**.
- Ergebnis: durchgängiges 360°-Bild, Reihenfolge vorne → links → hinten → rechts.

### 2.5 Zusammenfügen
- Pro Pixel wird jede Kamera mit einem Gewicht versehen. Es ist in Bildmitte hoch und fällt zum Rand des Bildkreises auf 0 ab.
  Die Summe wird auf 1 normiert, dadurch entstehen weiche Übergänge ohne harte Nähte.
- Bereiche außerhalb des nutzbaren Bildkreises werden ignoriert.

### 2.6 Streaming
- `/stitch` liefert MJPEG (`multipart/x-mixed-replace`), `/play` eine kleine Abspielseite.
- Modi (4. Argument): `pano` (Standard), `flat` (vier entzerrte Einzelansichten), `raw` (Originalbilder skaliert).
- Aufruf: `STvsssim [port] [live_sim.bin] [reihenfolge] [pano|flat|raw]`.

## 3. Grenzen des aktuellen Stands

- **Schwarzer Bereich oben**: Der Bildkreis der stark geneigten Seiten- und Heckkameras ist vertikal
  abgeschnitten (nutzbar nur ca. ±71° um die Achse). Oberhalb des Horizonts hinter dem Fahrzeug fehlen daher Daten.
- **Unten** ist bei −50° Schluss, damit das eigene Fahrzeug nicht im Bild ist.
- **Parallaxe**: Die Kameras sitzen an verschiedenen Orten. Nahe Objekte erscheinen an den Nähten leicht
  versetzt oder doppelt. Ein Panorama mit einem einzigen Projektionszentrum ist daher nur für weit entfernte Objekte exakt.
- **Keine Zeitsynchronisation** zwischen den Kameras. Es wird jeweils der nächste verfügbare Frame genommen,
  bewegte Objekte können an den Nähten kurz versetzt sein.
- **Kalibrierung gilt für diese Aufnahme/Konfiguration.** Sie wurde aus Bilddaten geschätzt, nicht
  mit Kalibrierziel gemessen. Bei anderer Montage ist eine Neuberechnung nötig.
- Das Fisheye-Modell ist ein Näherungsmodell (äquidistant, keine Verzeichnungskoeffizienten).

## 4. Offene Punkte / Verfeinerung

1. **Echte Intrinsik**: Kalibrierung mit Schachbrett oder Herstellerdaten (Fisheye-Polynom statt Näherung),
   Bildmitte und Radius je Kamera einzeln.
2. **Extrinsik verbessern**: Positionen (Translation) der Kameras mitschätzen, nicht nur Rotation. Das reduziert Parallaxefehler.
   Alternativ Nahtlinien per Seam-Finding oder Multiband-Blending, Belichtungs- und Farbangleichung zwischen Kameras.
3. **Synchronisation**: Bildzuordnung über die Zeitstempel in `live_sim.bin` bzw. die RTP-/PTP-Zeit statt "nächster Frame".
4. **Fahrzeug und Boden**: Fahrzeugmaske, optional eine Draufsicht (Bird's-Eye) für den Nahbereich,
   wo Parallaxe sonst am stärksten stört.
5. **Parametrierbarkeit**: Ausrichtung, Auflösung und Sichtfeld aus Konfigurationsdatei statt im Code;
   Kalibrierskript (Python/OpenCV) als reproduzierbarer Schritt im Repo.
6. **Leistung**: Aktuell CPU-basiert (Remap in OpenCV). Bei höherer Auflösung oder Framerate Multithreading
   je Kamera oder GPU.
7. **Qualität**: Abgleich der Entzerrung mit Referenzmessungen (z. B. bekannte Abstände im Bild) zur Ermittlung der Genauigkeit.

## 5. Übergang auf einen Live-Feed per Ethernet

Die Simulation ist so angelegt, dass nur die Quelle ausgetauscht werden muss. Die Verarbeitung dahinter bleibt gleich.

| Aspekt | Simulation heute | Live per Ethernet |
|---|---|---|
| Quelle | Datei `live_sim.bin` | UDP-Sockets (RTP/MPEG-TS), eine Quelle je Kamera bzw. Multicast |
| Zuordnung | Kamera-Nr. im Dateiformat | Quell-IP/Port bzw. SSRC der RTP-Streams |
| Zeitbasis | Zeitstempel aus Mitschnitt | RTP-Zeitstempel bzw. Empfangszeit, ggf. PTP |
| Start | Demux der ganzen Datei (ca. 30 s) | sofort, fortlaufende Decodierung |
| Dekoder | OpenCV aus `.ts`-Datei | Decoder auf Streameingang (z. B. `udp://`-URL oder Pipe) |

Zu klären bzw. umzusetzen:
- **Paketverlust und Reihenfolge**: Der RTP-Empfänger muss Sequenznummern prüfen, Lücken tolerieren und sich
  auf das nächste Keyframe neu synchronisieren (in der Simulation gibt es das nicht).
- **Latenz**: Puffergröße, Dekodierverzögerung und Frame-Zuordnung zwischen den Kameras bestimmen die Gesamtlatenz.
- **Bandbreite**: Vier Streams gleichzeitig. Netzwerkkarte, Switch und gegebenenfalls Hardware-Decoder prüfen.
- **Mehrere Clients**: Aktuell liest jeder `/stitch`-Aufruf eigenständig. Für mehrere Betrachter sollte ein
  gemeinsamer Verarbeitungsthread das Panorama einmal berechnen und an alle verteilen.
- **Netzwerkaufbau**: Multicast-/Firewall-Konfiguration, feste Zuordnung Kamera ↔ IP/Port.
- **Testbarkeit**: `live_sim.bin` bleibt als reproduzierbare Regressionsquelle erhalten. Die Verarbeitung sollte
  hinter einer gemeinsamen Quellen-Schnittstelle liegen (Datei oder Netzwerk).

## 6. Dateien

| Datei | Zweck |
|---|---|
| `VideoStreamingServerSim.java` | Server: Demux, Entzerrung, Panorama, MJPEG |
| `STvsssim`, `STvsssim.bat` | Starter (Cygwin/Debian bzw. Windows) |
| `Makefile` | Ziele `runsimserver`, `installsim` |
| `live_sim.bin` | Eingabedaten |
