"""Extrait les images d'un fichier parquet DocCornerDataset (Hugging Face) avec leurs coins.

Usage : python extract_doccorner.py raw/doccorner/test_data-00006.parquet
Sortie : data/images/doccorner/*.jpg et data/images/doccorner/groundtruth.csv
Les coordonnées des coins sont converties en pixels si elles sont normalisées (0-1).
Les images sans document (is_negative) sont ignorées.
"""
import csv
import io
import os
import sys

import pyarrow.parquet as pq
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "images", "doccorner")
KEYS = ["tl", "tr", "br", "bl"]

os.makedirs(OUT, exist_ok=True)
rows, skipped = [], 0
for path in sys.argv[1:]:
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=64):
        for r in batch.to_pylist():
            if r["is_negative"]:
                skipped += 1
                continue
            img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
            w, h = img.size
            coords = [(r[f"corner_{k}_x"], r[f"corner_{k}_y"]) for k in KEYS]
            if max(max(c) for c in coords) <= 1.5:  # coordonnées normalisées
                coords = [(x * w, y * h) for x, y in coords]
            base = os.path.splitext(os.path.basename(r["filename"] or f"img{len(rows):05d}"))[0]
            fname = f"{len(rows):05d}_{base}.jpg"
            img.save(os.path.join(OUT, fname), quality=95)
            rows.append([fname, w, h] + [round(v, 2) for c in coords for v in c])

with open(os.path.join(OUT, "groundtruth.csv"), "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["image", "width", "height"] + [f"{k}_{a}" for k in KEYS for a in "xy"])
    wr.writerows(rows)
print(f"{len(rows)} images écrites dans {OUT} ({skipped} images sans document ignorées)")
