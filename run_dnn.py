import csv
from pathlib import Path
import cv2

# 1) Eşik (confidence)
CONF_THRESHOLD = 0.3

# Klasörler
INPUT_DIR = Path("data")
OUTPUT_DIR = Path("outputs") / "dnn"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_CSV = OUTPUT_DIR / "results_dnn.csv"

# DNN model
PROTOTXT = "models/deploy.prototxt"
MODEL = "models/res10_300x300_ssd_iter_140000.caffemodel"

net = cv2.dnn.readNetFromCaffe(PROTOTXT, MODEL)

# Görselleri topla
image_paths = []
for ext in ("*.jpg", "*.jpeg", "*.png"):
    image_paths.extend(INPUT_DIR.glob(ext))
image_paths = sorted(image_paths) # görselleri sırala

if not image_paths:
    raise FileNotFoundError("data klasörü içinde görsel bulunamadı")

print("Toplam görsel:", len(image_paths))
print("Kullanılan yöntem: DNN")

# TOPLU İŞLEME
with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_path", "faces_detected", "output_path", "method"])

    for i, img_path in enumerate(image_paths, start=1):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[{i}] Okunamadı:", img_path)
            continue

        (h, w) = img.shape[:2] # görüntü boyutları
        face_count = 0

        # Blob oluşturma
        blob = cv2.dnn.blobFromImage(
            img,
            scalefactor=1.0,
            size=(300, 300),
            mean=(104.0, 177.0, 123.0) #renk ortalama : (104, 177, 123)
        )
        net.setInput(blob)
        detections = net.forward() # ileri besleme

        for j in range(detections.shape[2]):
            confidence = detections[0, 0, j, 2] # güven skoru
            if confidence > CONF_THRESHOLD:
                # Box koordinatları normalize gelir -> piksele çevir
                box = detections[0, 0, j, 3:7] * [w, h, w, h]
                (x1, y1, x2, y2) = box.astype("int")

                # sınırları taşırma
                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(w - 1, x2); y2 = min(h - 1, y2)

                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2) # dikdörtgen çiz
                face_count += 1

        out_path = OUTPUT_DIR / img_path.name
        cv2.imwrite(str(out_path), img)

        writer.writerow([img_path.name, face_count, str(out_path), "dnn"])

        if i % 10 == 0 or i == len(image_paths):
            print(f"[{i}/{len(image_paths)}] işlendi")

print("Bitti ✅ dnn")
print("Sonuç CSV:", RESULTS_CSV)
