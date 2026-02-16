import csv
from pathlib import Path

# CSV YOLLARI
DNN_CSV  = Path("outputs") / "dnn"  / "results_dnn.csv"
HAAR_CSV = Path("outputs") / "haar" / "results_haar.csv"

OUT_DIR = Path("outputs") / "compare"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_CSV = OUT_DIR / "summary.csv"
PER_IMAGE_CSV = OUT_DIR / "per_image_comparison.csv"

# CSV OKUMA
def load_results(csv_path: Path):
    """
    Beklenen kolonlar:
    image_path, faces_detected, output_path, method
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV bulunamadı: {csv_path}")

    data = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img = row.get("image_path")
            if img is None:
                continue
            faces = int(float(row.get("faces_detected", 0) or 0))
            data[img] = faces
    return data

dnn = load_results(DNN_CSV)
haar = load_results(HAAR_CSV)

# GÖRSEL BİRLEŞTİRME
all_images = sorted(set(dnn.keys()) | set(haar.keys()))

# per-image tablo
rows = []
for img in all_images:
    d = dnn.get(img, 0)
    h = haar.get(img, 0)
    rows.append({
        "image_path": img,
        "dnn_faces": d,
        "haar_faces": h,
        "diff_dnn_minus_haar": d - h
    })

# ÖZET METRİKLER
def summary_stats(method_name: str, data: dict, all_imgs: list):
    counts = [data.get(img, 0) for img in all_imgs]  # eksikse 0 say
    n = len(counts)
    total = sum(counts)
    avg = total / n if n else 0

    zeros = sum(1 for c in counts if c == 0)
    ones_or_more = sum(1 for c in counts if c >= 1)
    multi = sum(1 for c in counts if c >= 2)
    max_faces = max(counts) if counts else 0

    return {
        "method": method_name,
        "num_images": n,
        "total_faces_detected": total,
        "avg_faces_per_image": round(avg, 4),
        "images_with_0_faces": zeros,
        "images_with_>=1_face": ones_or_more,
        "images_with_>=2_faces": multi,
        "max_faces_in_single_image": max_faces
    }

sum_dnn = summary_stats("dnn", dnn, all_images)
sum_haar = summary_stats("haar", haar, all_images)

# iki yöntemin birebir karşılaştırma sayıları
equal = sum(1 for r in rows if r["dnn_faces"] == r["haar_faces"])
dnn_more = sum(1 for r in rows if r["dnn_faces"] > r["haar_faces"])
haar_more = sum(1 for r in rows if r["haar_faces"] > r["dnn_faces"])

compare_block = {
    "method": "comparison",
    "num_images": len(all_images),
    "total_faces_detected": "",
    "avg_faces_per_image": "",
    "images_with_0_faces": "",
    "images_with_>=1_face": "",
    "images_with_>=2_faces": "",
    "max_faces_in_single_image": "",
    "equal_counts_images": equal,
    "dnn_more_images": dnn_more,
    "haar_more_images": haar_more
}

# KAYDET
# 1) Per-image karşılaştırma CSV
with open(PER_IMAGE_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["image_path", "dnn_faces", "haar_faces", "diff_dnn_minus_haar"])
    writer.writeheader()
    writer.writerows(rows)

# 2) Özet CSV
summary_fields = [
    "method",
    "num_images",
    "total_faces_detected",
    "avg_faces_per_image",
    "images_with_0_faces",
    "images_with_>=1_face",
    "images_with_>=2_faces",
    "max_faces_in_single_image",
    "equal_counts_images",
    "dnn_more_images",
    "haar_more_images"
]

with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=summary_fields)
    writer.writeheader()
    writer.writerow({**sum_dnn, **{"equal_counts_images":"", "dnn_more_images":"", "haar_more_images":""}})
    writer.writerow({**sum_haar, **{"equal_counts_images":"", "dnn_more_images":"", "haar_more_images":""}})
    writer.writerow(compare_block)

# EKRANA YAZDIR
print("✅ Karşılaştırma bitti")
print("Per-image CSV:", PER_IMAGE_CSV)
print("Özet CSV:", SUMMARY_CSV)

print("\n--- ÖZET ---")
print("DNN :", sum_dnn)
print("HAAR:", sum_haar)
print(f"\nEşit olan görsel sayısı: {equal}")
print(f"DNN daha fazla yüz buldu: {dnn_more}")
print(f"HAAR daha fazla yüz buldu: {haar_more}")