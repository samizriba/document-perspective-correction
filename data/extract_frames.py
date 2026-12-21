"""Extrait des images JPG des vidéos SmartDoc 2015 (Challenge 1) avec les coins de vérité terrain.

Sortie : data/images/smartdoc/*.jpg et data/images/smartdoc/groundtruth.csv
"""
import csv
import os
import xml.etree.ElementTree as ET

import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "raw", "sampleDataset")
VID_DIR = os.path.join(SRC, "input_sample", "background00")
GT_DIR = os.path.join(SRC, "input_sample_groundtruth", "background00_gt")
OUT = os.path.join(ROOT, "images", "smartdoc")
FRAMES_PER_VIDEO = 10

os.makedirs(OUT, exist_ok=True)
rows = []
for vid in sorted(f for f in os.listdir(VID_DIR) if f.endswith(".avi")):
    name = vid[:-4]
    gt = {}
    for fr in ET.parse(os.path.join(GT_DIR, name + ".gt.xml")).iter("frame"):
        if fr.get("rejected") == "true":
            continue
        pts = {p.get("name"): (float(p.get("x")), float(p.get("y"))) for p in fr.iter("point")}
        gt[int(fr.get("index"))] = pts
    idx = sorted(gt)
    chosen = [idx[round(k * (len(idx) - 1) / (FRAMES_PER_VIDEO - 1))] for k in range(FRAMES_PER_VIDEO)]

    cap = cv2.VideoCapture(os.path.join(VID_DIR, vid))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1  # les index de la vérité terrain commencent à 1
        if i in chosen:
            fname = f"{name}_f{i:03d}.jpg"
            cv2.imwrite(os.path.join(OUT, fname), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            p = gt[i]
            rows.append([fname] + [round(v, 2) for k in ("tl", "tr", "br", "bl") for v in p[k]])
    cap.release()

with open(os.path.join(OUT, "groundtruth.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image", "tl_x", "tl_y", "tr_x", "tr_y", "br_x", "br_y", "bl_x", "bl_y"])
    w.writerows(rows)
print(f"{len(rows)} images écrites dans {OUT}")
