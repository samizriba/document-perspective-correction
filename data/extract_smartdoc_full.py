"""Extrait des images JPG de la base SmartDoc 2015 Challenge 1 complète (testDataset.tar.gz).

Classes = type de document (datasheet, letter, magazine, paper, patent, tax).
Sortie : data/images/smartdoc_full/<classe>/<fond>_<video>_f<index>.jpg
         data/images/smartdoc_full/groundtruth.csv (classe, fond, coins tl/tr/br/bl en pixels)

Usage : python extract_smartdoc_full.py [pas]   (pas = garder 1 image sur <pas>, défaut 10)
"""
import csv
import os
import re
import sys
import xml.etree.ElementTree as ET

import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "raw", "smartdoc_full")
OUT = os.path.join(ROOT, "images", "smartdoc_full")
STEP = int(sys.argv[1]) if len(sys.argv) > 1 else 10

videos, gts = {}, {}
for d, _, files in os.walk(SRC):
    bg = os.path.basename(d).replace("_gt", "")
    for f in files:
        if f.endswith((".avi", ".mp4")):
            videos[(bg, os.path.splitext(f)[0])] = os.path.join(d, f)
        elif f.endswith(".gt.xml"):
            gts[(bg, f[: -len(".gt.xml")])] = os.path.join(d, f)

rows = []
for key in sorted(videos):
    if key not in gts:
        print("pas de vérité terrain pour", key)
        continue
    bg, name = key
    cls = re.sub(r"\d+$", "", name)
    gt = {}
    for fr in ET.parse(gts[key]).iter("frame"):
        if fr.get("rejected") != "true":
            gt[int(fr.get("index"))] = {p.get("name"): (float(p.get("x")), float(p.get("y"))) for p in fr.iter("point")}
    keep = set(sorted(gt)[::STEP])
    os.makedirs(os.path.join(OUT, cls), exist_ok=True)
    cap, i = cv2.VideoCapture(videos[key]), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i in keep:
            rel = f"{cls}/{bg}_{name}_f{i:03d}.jpg"
            cv2.imwrite(os.path.join(OUT, rel), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            rows.append([rel, cls, bg] + [round(v, 2) for k in ("tl", "tr", "br", "bl") for v in gt[i][k]])
    cap.release()
    print(f"{bg}/{name}: {len(keep)} images")

with open(os.path.join(OUT, "groundtruth.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image", "classe", "fond", "tl_x", "tl_y", "tr_x", "tr_y", "br_x", "br_y", "bl_x", "bl_y"])
    w.writerows(rows)
print(f"{len(rows)} images écrites dans {OUT}")
