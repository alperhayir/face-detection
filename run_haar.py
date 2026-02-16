import csv
from pathlib import Path
import cv2

# 1) Klasörler
INPUT_DIR = Path("data")
OUTPUT_DIR = Path("outputs") / "haar"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_CSV = OUTPUT_DIR / "results_haar.csv"

# 2) Hazır Haar modeli yükleniyor (OpenCV ile birlikte gelir)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
if face_cascade.empty():
    raise RuntimeError("Haar Cascade yüklenemedi")

# 3) data/ içindeki resimleri topla
image_paths = []
for ext in ("*.jpg", "*.jpeg", "*.png"):
    image_paths.extend(INPUT_DIR.glob(ext))
image_paths = sorted(image_paths)

if not image_paths:
    raise FileNotFoundError("data klasörü içinde görsel bulunamadı")

print("Toplam görsel:", len(image_paths))
print("Kullanılan yöntem: HAAR")

# 4) Sonuç CSV yazımı başlar
with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_path", "faces_detected", "output_path", "method"])

    # 5) Her görsel için:
    for i, img_path in enumerate(image_paths, start=1):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[{i}] Okunamadı:", img_path)
            continue

        # Haar gri görüntü ister    
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 6) Asıl yüz tespiti
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,    # ölçek küçültme adımı (büyük -> daha hızlı ama kaçırabilir)
            minNeighbors=7,     # komşu doğrulama (büyük -> daha az false positive)
            minSize=(60, 60)    # en küçük yüz boyutu (küçük yüzleri bilerek elemiş oluyorsun)
        )

        # 7) Ek filtre: kutu oranı yüz gibi mi?
        face_count = 0
        for (x, y, w, h) in faces:
            ratio = w / h
            if 0.8 < ratio < 1.3:        # “yaklaşık kare” yüz varsayımı
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                face_count += 1

        # 8) Çıktıyı kaydet + CSV’ye yaz
        out_path = OUTPUT_DIR / img_path.name
        cv2.imwrite(str(out_path), img)

        writer.writerow([img_path.name, face_count, str(out_path), "haar"])

        if i % 10 == 0 or i == len(image_paths):
            print(f"[{i}/{len(image_paths)}] işlendi")

print("Bitti ✅ haar")
print("Sonuç CSV:", RESULTS_CSV)