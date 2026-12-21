"""API du projet Document Perspective Correction.

Lancement : python backend/app.py   ->  http://127.0.0.1:8000
(sert aussi l'interface React compilée dans frontend/dist)
"""
from __future__ import annotations

import base64
import json
import os
import sys
from functools import lru_cache

import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core import pipeline  # noqa: E402

DATA_DIR = os.path.join(ROOT, "data", "images", "kaggle_perspective")
SCAN_DIR = os.path.join(ROOT, "data", "raw", "kaggle_tables", "scans")
RESULTS_DIR = os.path.join(ROOT, "results")
DIST_DIR = os.path.join(ROOT, "frontend", "dist")
MAX_SIDE = 2000  # les photos plus grandes sont réduites avant traitement

app = FastAPI(title="Document Perspective Correction")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@lru_cache(maxsize=1)
def groundtruth() -> pd.DataFrame:
    path = os.path.join(DATA_DIR, "groundtruth.csv")
    if not os.path.exists(path):
        return pd.DataFrame(columns=["image", "classe", "fond"])
    return pd.read_csv(path)


def safe_path(rel: str, base: str = DATA_DIR) -> str:
    full = os.path.realpath(os.path.join(base, rel))
    if not full.startswith(os.path.realpath(base) + os.sep) or not os.path.isfile(full):
        raise HTTPException(404, "image introuvable")
    return full


def to_data_url(img, quality=88) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def gt_row(rel: str):
    df = groundtruth()
    row = df[df["image"] == rel]
    return None if row.empty else row.iloc[0]


def gt_corners(r):
    return [[float(r[f"{k}_x"]), float(r[f"{k}_y"])] for k in ("tl", "tr", "br", "bl")]


# ------------------------------------------------------------------------------------------------
@app.get("/api/dataset")
def dataset():
    df = groundtruth()
    if df.empty:
        return dict(total=0, classes=[], per_class={}, orientation={}, samples=[])
    order = ["bois", "bureau_sombre", "tissu", "bureau_clair", "encombre"]
    per_class = df["classe"].value_counts()
    classes = [c for c in order if c in per_class] + [c for c in per_class.index if c not in order]
    # Galerie : 24 images par fond
    samples = (df.groupby("classe", group_keys=False)
                 .apply(lambda g: g.sample(min(24, len(g)), random_state=3))
                 [["image", "classe", "scan", "orientation"]].to_dict("records"))
    return dict(total=int(len(df)), n_scans=int(df["scan"].nunique()), classes=classes,
                per_class={c: int(per_class[c]) for c in classes},
                orientation={k: int(v) for k, v in df["orientation"].value_counts().items()},
                samples=samples)


@app.get("/api/thumb/{rel:path}")
def thumb(rel: str, h: int = 240):
    return Response(_thumb(rel, max(60, min(h, 600))), media_type="image/jpeg",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/scan/{name}")
def scan(name: str):
    return FileResponse(safe_path(name, SCAN_DIR), media_type="image/jpeg")


@lru_cache(maxsize=512)
def _thumb(rel: str, h: int) -> bytes:
    img = cv2.imread(safe_path(rel))
    img = cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()


@app.get("/api/evaluation")
def evaluation():
    path = os.path.join(RESULTS_DIR, "evaluation.json")
    if not os.path.exists(path):
        return dict(available=False)
    with open(path, encoding="utf-8") as f:
        return dict(available=True, **json.load(f))


class ProcessRequest(BaseModel):
    image: str | None = None        # data URL (upload)
    sample: str | None = None       # chemin relatif d'une image de la base
    corners: list[list[float]] | None = None
    mode: str = "scan"


@app.post("/api/process")
def process(req: ProcessRequest):
    if req.sample:
        img = cv2.imread(safe_path(req.sample))
    elif req.image:
        try:
            raw = base64.b64decode(req.image.split(",", 1)[-1])
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            img = None
    else:
        raise HTTPException(400, "image ou sample requis")
    if img is None:
        raise HTTPException(400, "image illisible")

    scale = 1.0
    if max(img.shape[:2]) > MAX_SIDE:
        scale = MAX_SIDE / max(img.shape[:2])
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    corners = None if req.corners is None else np.array(req.corners, np.float32)
    res = pipeline.run(img, corners=corners, mode=req.mode if req.mode in ("scan", "color", "none") else "scan")

    row = gt_row(req.sample) if req.sample else None
    gt = None if row is None else (np.array(gt_corners(row)) * scale).round(2).tolist()
    if row is not None:
        res["scan"] = row["scan"]
        if res["corners"] is not None:
            res["iou"] = round(pipeline.quad_iou(res["corners"], gt), 4)
            ref = cv2.imread(safe_path(row["scan"], SCAN_DIR))
            res["zncc"] = round(pipeline.rectification_score(res["visuals"]["warped"], ref), 4)
    res["groundtruth"] = gt
    res["visuals"] = {k: to_data_url(v) for k, v in res["visuals"].items()}
    res["source"] = to_data_url(img, 85)
    res["timings"] = {k: round(v * 1000, 1) for k, v in res["timings"].items()}
    res["thresholds"] = list(res["thresholds"])
    return res


# ------------------------------------------------------------------------------------------------
if os.path.isdir(DIST_DIR):
    app.mount("/assets", StaticFiles(directory=os.path.join(DIST_DIR, "assets")), name="assets")

    @app.get("/{full_path:path}")
    def spa(full_path: str):
        return FileResponse(os.path.join(DIST_DIR, "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
