"""Évalue le pipeline complet sur la base « kaggle_perspective » (vérité terrain exacte).

Deux mesures :
  * détection (phases 1-2) : IoU entre le quadrilatère détecté et le vrai ; correct si IoU >= 0.90 ;
  * redressement (phases 3-4) : ZNCC entre la page redressée et le scan Kaggle d'origine.

Usage : python scripts/evaluate.py [nb_max_images]
Sortie : results/evaluation.json (lu par l'interface) et results/evaluation.csv
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core import pipeline  # noqa: E402

DATA_DIR = os.path.join(ROOT, "data", "images", "kaggle_perspective")
SCAN_DIR = os.path.join(ROOT, "data", "raw", "kaggle_tables", "scans")
OUT_DIR = os.path.join(ROOT, "results")
IOU_OK = 0.90


def evaluate_one(row):
    img = cv2.imread(os.path.join(DATA_DIR, row["image"]))
    scan = cv2.imread(os.path.join(SCAN_DIR, row["scan"]))
    gt = np.array([[row[f"{k}_x"], row[f"{k}_y"]] for k in ("tl", "tr", "br", "bl")], np.float32)
    t = time.perf_counter()
    pre = pipeline.preprocess(img)
    q, method, conf, info = pipeline.detect_document(pre)
    dt = time.perf_counter() - t
    out = dict(image=row["image"], classe=row["classe"], method=method, confidence=round(conf, 3),
               ms=round(dt * 1000, 1), iou=0.0, corner_err=None, corner_err_raw=None, zncc=None)
    for key, quad in (("iou_contour", info["quad_contour"]), ("iou_hough", info["quad_hough"])):
        out[key] = 0.0 if quad is None else round(pipeline.quad_iou(quad * pre["ratio"], gt), 4)
    if q is not None:
        raw = pipeline.order_points(q * pre["ratio"])
        out["corner_err_raw"] = round(float(np.linalg.norm(raw - pipeline.order_points(gt), axis=1).mean()), 2)
        corners = pipeline.refine_corners(img, raw)          # affinage sous-pixel en pleine résolution
        dt = time.perf_counter() - t
        out["ms"] = round(dt * 1000, 1)
        out["iou"] = round(pipeline.quad_iou(corners, gt), 4)
        out["corner_err"] = round(float(np.linalg.norm(corners - pipeline.order_points(gt), axis=1).mean()), 2)
        hom = pipeline.compute_homography(corners)
        out["zncc"] = round(pipeline.rectification_score(pipeline.warp(img, hom["H"], hom["size"]), scan), 4)
    # Référence : redressement avec les coins vrais (borne haute atteignable)
    hom = pipeline.compute_homography(pipeline.order_points(gt))
    out["zncc_gt"] = round(pipeline.rectification_score(pipeline.warp(img, hom["H"], hom["size"]), scan), 4)
    return out


def summary(df, key):
    return {k: dict(n=int(len(s)), accuracy=round(float((s["iou"] >= IOU_OK).mean()), 4),
                    mean_iou=round(float(s["iou"].mean()), 4),
                    mean_zncc=round(float(s["zncc"].fillna(0).mean()), 4))
            for k, s in df.groupby(key)}


if __name__ == "__main__":
    gt = pd.read_csv(os.path.join(DATA_DIR, "groundtruth.csv"))
    if len(sys.argv) > 1:
        gt = gt.sample(min(int(sys.argv[1]), len(gt)), random_state=0)
    rows = gt.to_dict("records")
    t0 = time.time()
    workers = max(1, (os.cpu_count() or 2) - 1)
    with Pool(workers) as pool:
        res = list(pool.imap_unordered(evaluate_one, rows, chunksize=4))
    df = pd.DataFrame(res).sort_values("image")
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(OUT_DIR, "evaluation.csv"), index=False)

    ok = df["iou"] >= IOU_OK
    hist, edges = np.histogram(df["iou"], bins=20, range=(0, 1))
    report = dict(
        dataset="Scanned Document: Table Dataset (Kaggle) — photos en perspective générées",
        n_images=int(len(df)), iou_threshold=IOU_OK,
        accuracy=round(float(ok.mean()), 4), mean_iou=round(float(df["iou"].mean()), 4),
        median_iou=round(float(df["iou"].median()), 4),
        mean_corner_error_px=round(float(df["corner_err"].dropna().mean()), 2),
        median_corner_error_px=round(float(df["corner_err"].dropna().median()), 2),
        median_corner_error_raw_px=round(float(df["corner_err_raw"].dropna().median()), 2),
        mean_zncc=round(float(df["zncc"].dropna().mean()), 4),
        mean_zncc_gt=round(float(df["zncc_gt"].mean()), 4),
        detected=round(float(df["method"].isin(["contour", "hough"]).mean()), 4),
        mean_ms=round(float(df["ms"].mean()), 1), workers=workers,
        methods={m: int(n) for m, n in df["method"].value_counts().items()},
        per_method_alone=dict(
            contour=round(float((df["iou_contour"] >= IOU_OK).mean()), 4),
            hough=round(float((df["iou_hough"] >= IOU_OK).mean()), 4),
            combine=round(float(ok.mean()), 4)),
        per_class=summary(df, "classe"),
        iou_histogram=dict(counts=hist.tolist(), edges=[round(e, 2) for e in edges.tolist()]),
        worst=df.nsmallest(10, "iou")[["image", "classe", "method", "iou"]].to_dict("records"),
    )
    with open(os.path.join(OUT_DIR, "evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"{len(df)} images en {time.time() - t0:.0f} s")
    print(f"Précision (IoU >= {IOU_OK}) : {report['accuracy']:.1%}   IoU moyen : {report['mean_iou']:.3f}")
    print(f"Erreur des coins : moyenne {report['mean_corner_error_px']} px, médiane {report['median_corner_error_px']} px"
          f" (sans affinage : {report['median_corner_error_raw_px']} px)")
    print(f"ZNCC redressement : {report['mean_zncc']:.3f}  (coins vrais : {report['mean_zncc_gt']:.3f})")
    print("Méthode seule :", report["per_method_alone"], " Choix :", report["methods"])
    print("Par fond :", {k: v["accuracy"] for k, v in report["per_class"].items()})
