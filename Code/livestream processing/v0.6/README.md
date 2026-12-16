### Anleitung des Drohnenprojekts

Das Projekt erkennt eine rote und eine blaue Kugel mit einem trainierten YOLO-Modell, berechnet daraus eine virtuelle Mauer und plant eine autonome Umrundung beider Türme. Die Mission startet auf Tastendruck und endet mit einer Landung.

# 1. Voraussetzungen

•	Empfehlung an den Computer für eine zuverlässige Ausführung: RTX 4060 (CUDA-fähige NVIDIA-GPU mit passender PyTorch-Installation)
•	die Drohne (DJI RoboMaster Tello Talent) benötigt am besten einen vollaufgeladenen Akku
•	Python 3.11 und Visual Studio Code müssen installiert sein
•	notwendige Bibliotheken: DJITelloPy, OpenCV, NumPy, PyTorch und Ultralytics
•	Projektordner inklusive des trainierten YOLO-Modells (best.pt)
•	zwei Türme mit einer roten Kugel und einer blauen Kugel (beide Kugeln benötigen einen Durchmesser von 5cm, weitere Informationen bei Abweichung unter Hinweise)

# 2. Vorbereitung

1. beide Türme mit einen Abstand von maximal einem Meter aufstellen
2. für eine gute Beleuchtung sorgen und auf einen ebenen Boden sowie eine strukturierte Bodenoberfläche achten
3. der Flugbereich muss ausreichend groß und hindernisfrei gestaltet sein
4. Drohne auf einer Ebene mit Türmen platzieren und einschalten
5. Computer mit der Drohne über WLAN verbinden (Internetverbindung bricht ab)

# 3. einmalige Installation und Einrichtung

Vor der erstmaligen Ausführung des Projekts muss eine virtuelle Python-Umgebung (venv) eingerichtet werden. Dadurch werden die benötigten Bibliotheken unabhängig von anderen Python-Projekten installiert.
Der Projektordner muss in Visual Studio Code geöffnet und ein PowerShell-Terminal gestartet werden. Die virtuelle Python-Umgebung wird erstellt mit:

*py -3.11 -m venv .venv*

Virtuelle Python-Umgebung aktivieren:

*.\.venv\Scripts\Activate.ps1*

Paketmanager aktualisieren:

*python -m pip install --upgrade pip*

Benötigte Bibliotheken installieren:

*python -m pip install -r requirements.txt*

Für die GPU-beschleunigte Objekterkennung wird eine CUDA-kompatible PyTorch-Installation benötigt. Die Verfügbarkeit der GPU-Beschleunigung kann mit folgendem Befehl überprüft werden:

*python -c "import torch; print(torch.cuda.is_available())"*

Bei erfolgreicher Einrichtung der GPU-Unterstützung lautet die Ausgabe True. Die Installation muss nur einmalig durchgeführt werden. Bei jedem weiteren Programmstart muss lediglich die virtuelle Python-Umgebung aktiviert werden.
Die Installation der Bibliotheken muss vor der Verbindung mit dem WLAN der Drohne erfolgen, da anschließend möglicherweise keine Internetverbindung mehr verfügbar ist.

# 4. Programm starten

Der Projektordner muss in Visual Studio Code geöffnet und ein PowerShell-Terminal gestartet werden.
Die virtuelle Python-Umgebung aktivieren:

*.\.venv\Scripts\Activate.ps1*

Das Hauptprogramm wird gestartet mit:

*python autonom.py*

Die Ausgabe für ein erfolreich initialisiertes YOLO-Modell sieht wie folgt aus:

*YOLO classes: {0: 'ball red', 1: 'ball blue', 2: 'pillar', 3: 'hand', 4: 'robot'}*
*YOLO ready. Device: 0*

Eine erfolgreiche Verbindung zur Drohne folgt mit:

*[INFO] tello.py - 462 - Response command: 'ok'*

# 5. Autonome Mission vorführen

Nach Ausführung des Programm öffnet sich ein Livestream-Fenster. Die Mission wird gestartet mit der Betätigung der Taste "T".
Die Drohne führt folgende Schritte aus:
1. abheben
2. Umgebung wird in 8 Suchposition rotierend abgesucht um den roten und blauen Ball abzusuchen
3. bei erfolgreicher Erkennung wird auch die virtuelle Mauer erkannt und statistisch bestätigt
4. Ausrichtung zum Mittelpunkt der virtuellen Mauer
5. Flugbahn wird berechnet
6. Annäherung an die virtuelle Mauer
7. Flughöhe wird gesenkt bei ausreichendem Bodenabstand
8. beide Türme werden auf einer stadionförmigen Flugbahn umrundet
9. selbstständiges landen

In der Erkennungsphase werden die Kugeln erkannt, ihre Entfernung berechnet sowie die Mauergeometrie, wobei diese Schritte im Livestream nachverfolgt werden können.

# 6. Bedienung bei autonomer Ausführung

| Taste | Funktion |
| --- | --- |
| `T` | Autonome Mission starten nach Programmstart |
| `L` | Mission abbrechen und Landung anfordern |
| `ESC` | Mission abbrechen und Programm beenden |

# 7. Hinweise

Nach der Flugbahnberechnung folgt keine weitere visuelle Erkennung, wodurch auch keine Hindernisse erkannt werden.
Der Abbruch durch Betätigung von "L" oder "ESC" wird nach Abschluss des aktuell ausgeführten SDK-Flugbefehls.
Das Programm kann Landung direkt wieder gestartet werden, wenn keine Probleme mit der Verbindung zur Drohne oder ein unzureichend aufgeladener Akku bestehen.
Der Akku muss vor dem Abheben bei 30% sein und führt beim Erreichen von unter 20% zu einem Missionsabbruch. Es wird empfohlen das der Akku bei über 50% steht, um auch größere Flugbahnen erfolgreich zu bestehen.
Verwendete Kugeln müssen eine Größe von 5cm haben, sonst muss die Tiefenerkennung mithilfe der Drohnenkamera neu kalibriert werden. Hierbei muss die Variable GEOMETRIC_CALIBRATION_FACTOR angepasst werden mit der Formel "Kalibrierungsfaktor = tatsächliche Entfernung in Metern × Kugeldurchmesser in Pixeln" und BALL_DIAMETER_M für den neuen Durchmesser der Kugeln
Es sollten mehrere Entfernungen gewählt werden für ein zuverlässiges Ergebnis

# 8. Bodentest

In autonom.py kann vor dem programmstart die Variable ENABLE_FLIGHT = False gesetzt werden. Dadurch kann die Drohne auf dem Boden gestellt werden oder in die Hand genommen werden. 
Objekterkennung, Tiefenschätzung und Mauerbestätigung kann dadurch genauer geprüft und durchgeführt werden. Für eine anschließende Flugvorführung muss die Variable ENABLE_FLIGHT = True gesetzt werden.

# 9. Bedienung bei Bodentest

| Taste | Funktion |
| --- | --- |
| `N`	| zur nächsten Suchposition wechseln, sofern die Suche dies anfordert |
| `R` | Suche zurücksetzen |
| `P`	| nach Mauerbestätigung einen möglichen Flugplan ausgeben |

# 10. Mögliche Startprobleme

| Problem | Maßnahme |
| --- | --- |
| Python oder Modul nicht gefunden | Python 3.11 und die verwendete .venv prüfen; Abhängigkeiten in dieser Umgebung installieren. |
| Modell nicht gefunden | Prüfen, ob best.pt auf gleicher Ordnerebene wie objectDetection.py. |
| Keine Drohnenverbindung / kein Livestream | Stromversorgung und Drohnen-WLAN prüfen; Programm neu starten; Drohne neu starten; Firewall-Freigaben nur gemäß den Laborvorgaben prüfen. |
| Starte wird verweigert | Akkustand, frisches Kamerabild, ENABLE_FLIGHT und Fokus des Livebild-Fensters prüfen. |
| Mauer wird nicht bestätigt | Beleuchtung, Kugelgröße, Sichtbarkeit beider Kugeln und tatsächliche Verarbeitungs-FPS prüfen. |

# Z .Projektstruktur

Drohenenprojekt/
|---- autonom.py
|---- droneControl.py
|---- flightExecution.py
|---- imageProcessing.py
|---- metricDepth.py
|---- objectDetection.py
|---- best.pt
|---- requirements.txt (für einmalige Installation)
|---- README.md
|---- .venv/ (lokale Erstellung)

# Z. Parameterliste 

## autonom.py – Missionsparameter

| Parameter | Standardwert | Beschreibung |
| --- | --- | --- |
| `ENABLE_FLIGHT` | `True` | Aktiviert den Flugmodus; Start über die Taste `T`. |
| `FLIGHT_SETTLE_TIME` | `0.5` s | Stabilisierungszeit zwischen geplanten Flugbewegungen. |
| `FRAME_TIMEOUT` | `1.0` s | Maximale Zeit ohne neues Kamerabild. |
| `MAX_MISSION_TIME` | `150.0` s | Maximale Missionsdauer ab Startanforderung. |
| `MIN_BATTERY` | `30` % | Mindestakkustand für den Start. |
| `LAND_BATTERY` | `20` % | Bei Unterschreitung wird die Mission beendet und die Landung angefordert. |

## droneControl.py – Suchparameter

| Parameter | Standardwert | Beschreibung |
| --- | --- | --- |
| `SEARCH_ROTATION` | `45`° | Drehwinkel pro Suchbewegung. |
| `MAX_SEARCH_POSITIONS` | `8` | Maximale Anzahl an Suchpositionen. |
| `SETTLE_TIME` | `0.5` s | Stabilisierungszeit nach einer Rotation. |
| `MIN_MEASUREMENT_TIME` | `2.0` s | Minimale Messdauer zur Mauerbestätigung. |
| `MAX_MEASUREMENT_TIME` | `3.0` s | Maximale Messdauer pro Suchposition. |
| `MEASUREMENT_FPS` | `5` Hz | Vorgesehene Messintervalle pro Sekunde. |
| `EARLY_VALID_RATIO` | `0.65` | Mindestanteil zuverlässiger Messintervalle für eine vorzeitige Bestätigung (65 %). |
| `MIN_VALID_RATIO` | `0.6` | Mindestanteil zuverlässiger Messintervalle nach maximaler Messdauer (60 %). |
| `MAX_WALL_WIDTH` | `1.0` m | Maximale zulässige Mauerbreite. |
| `MAX_WIDTH_DEVIATION` | `0.10` m | Zulässige Abweichung vom Median der gemessenen Mauerbreite. |
| `MAX_SAMPLES` | `15` | Automatisch berechnet: `int(MAX_MEASUREMENT_TIME * MEASUREMENT_FPS)`. |

## droneControl.py – Ausrichtungsparameter

| Parameter | Standardwert | Beschreibung |
| --- | --- | --- |
| `ALIGN_TOLERANCE_DEG` | `5.0`° | Zulässige Winkelabweichung zum Mauermittelpunkt. |
| `ALIGN_MAX_STEP_DEG` | `10`° | Maximaler Drehwinkel pro Ausrichtungskorrektur. |
| `ALIGN_CONFIRM_TIME` | `1` s | Bestätigungsdauer einer konsistenten Ausrichtung oder Drehrichtung. |
| `ALIGN_MAX_SAMPLE_GAP` | `0.25` s | Maximaler zeitlicher Abstand zwischen gültigen Beobachtungen. |
| `ALIGN_TIMEOUT` | `30.0` s | Maximale Dauer der Ausrichtungsphase. |

## droneControl.py – Flugparameter

| Parameter | Standardwert | Beschreibung |
| --- | --- | --- |
| `ORBIT_CLEARANCE_M` | `0.40` m | Zusätzlicher horizontaler Abstand bei der Radiusberechnung und geschätzter Mindestabstand zu den Kugelmittelpunkten. |
| `MIN_ORBIT_RADIUS_M` | `0.55` m | Minimaler nominaler Kurvenradius. |
| `MAX_PLANNED_RADIUS_CM` | `150` cm | Maximaler geplanter Kurvenradius. |
| `DISTANCE_TOLERANCE_M` | `0.1` m | Abstandspuffer bei der Anflugberechnung. |
| `APPROACH_SPEED` | `60` cm/s | Vorgegebene Geschwindigkeit während des Anflugs. |
| `APPROACH_EXTRA_RATIO` | `0.28` | Gewünschte Verlängerung des Anflugs um 28 %, sofern die Abstandsprüfung dies erlaubt. |
| `ORBIT_SPEED` | `60` cm/s | Vorgegebene Geschwindigkeit während der Umkreisung und seitlichen Bewegung. |
| `ORBIT_SHIFT_RATIO` | `0.40` | Seitliche Stadionstreckenerweiterung um 40 % der Mauerbreite; `0` deaktiviert sie. |
| `MIN_STRAIGHT_CM` | `40` cm | Mindestlänge der aktivierten Stadionstreckenerweiterung. |
| `ORBIT_DESCENT_CM` | `30` cm | Absenkung nach dem Anflug bei ausreichendem Bodenabstand; `0` deaktiviert sie. |
| `MIN_ORBIT_HEIGHT_CM` | `25` cm | Geschätzter Mindestbodenabstand nach der Absenkung. |

## objectDetection.py – Objekterkennungsparameter

| Parameter | Standardwert | Beschreibung |
| --- | --- | --- |
| `MODEL_PATH` | `best.pt` | Pfad zum trainierten YOLO-Modell im Projektordner. |
| `YOLO_CONFIDENCE` | `0.25` | Minimale Konfidenz einer Objekterkennung. |
| `YOLO_IMAGE_SIZE` | `640` px | Eingabegröße für die YOLO-Inferenz. |
| `MIN_FRAMES` | `4` | Erforderliche Anzahl aufeinanderfolgender Erkennungen. |
| `MAX_MOVEMENT` | `35` px | Exklusive maximale Positionsänderung zwischen zwei verarbeiteten Bildern für die Objektzuordnung. |
| `CLASS_MAP` | `ball_red` → `red`, `ball_blue` → `blue` | Zuordnung der normalisierten Trainingslabels; andere Klassen werden ignoriert. |

## metricDepth.py – Geometrische Parameter

| Parameter | Standardwert | Beschreibung |
| --- | --- | --- |
| `GEOMETRIC_CALIBRATION_FACTOR` | `44.5` | Experimentell ermittelter Faktor zur Entfernungsschätzung (Pixelmeter). |
| `BALL_DIAMETER_M` | `0.05` m | Tatsächlicher Kugeldurchmesser. |
| `MAX_WALL_WIDTH` | `1.0` m | Maximale zulässige geometrische Mauerbreite. |
