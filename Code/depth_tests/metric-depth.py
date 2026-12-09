import torch
import numpy as np
import cv2
from PIL import Image
from transformers import pipeline
from pathlib import Path

# Modell laden
device = 0 if torch.cuda.is_available() else -1

estimator = pipeline(
    task="depth-estimation",
    model="Intel/zoedepth-nyu-kitti",
    device=device,
)

# Bild laden und Originalgröße merken
project_dir = Path(__file__).resolve().parent.parent
image_path = project_dir / "depth-fm" / "assets" / "outlet_bottom.jpeg"
image = Image.open(image_path).convert("RGB")
original_w, original_h = image.size

# Für die Verarbeitung verkleinern; das Originalbild bleibt für die Anzeige erhalten
image.thumbnail((640, 800))

# Tiefenkarte berechnen
result = estimator(image)
depth_m = result["predicted_depth"].squeeze().cpu().numpy()

print("Geschätzte Tiefe (m):", np.nanmin(depth_m), "bis", np.nanmax(depth_m))

# Pixelkoordinaten im Originalbild (x = rechts, y = unten; Start jeweils bei 0)
x_img, y_img = 320, 240

# Auflösung der Tiefenkarte berücksichtigen
depth_h, depth_w = depth_m.shape
x = round(x_img * depth_w / original_w)
y = round(y_img * depth_h / original_h)
x = min(max(x, 0), depth_w - 1)
y = min(max(y, 0), depth_h - 1)

# Median eines kleinen Bereichs um den Punkt ist robuster als ein einzelner Pixel
region = depth_m[
    max(0, y - 2):min(depth_h, y + 3),
    max(0, x - 2):min(depth_w, x + 3),
]
distance_m = float(np.nanmedian(region))

print(f"Geschätzte Entfernung bei ({x_img}, {y_img}): {distance_m:.2f} m")

# Tiefenkarte für die Anzeige auf 0 bis 255 normalisieren
depth_display = cv2.normalize(
    depth_m, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)
depth_color = cv2.applyColorMap(depth_display, cv2.COLORMAP_INFERNO)

# Verkleinertes Eingabebild anzeigen
original = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

# Anschauliche Tiefenkarte und verkleinertes Eingabebild speichern
output_dir = Path(__file__).resolve().parent / "output"
output_dir.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(output_dir / "tiefenkarte.png"), depth_color)
cv2.imwrite(str(output_dir / "eingabebild.png"), original)

# Unveränderte Tiefenschätzwerte speichern (nicht nur die normalisierte Anzeige)
np.save(output_dir / "tiefenwerte.npy", depth_m)

print(f"Bilder und Tiefenwerte wurden in {output_dir} gespeichert.")

cv2.imshow("Tiefenkarte", depth_color)
cv2.imshow("Originalbild", original)
print("Druecke eine Taste im Bildfenster, um das Programm zu beenden.")
cv2.waitKey(0)
cv2.destroyAllWindows()
