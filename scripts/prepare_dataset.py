"""Prépare la base du projet à partir de « Scanned Document: Table Dataset » (Kaggle,
jayasooryantm/table-extraction, licence MIT) : 509 pages scannées à plat.

Les scans n'ont aucune distorsion. Pour chaque scan, on fabrique une « photo » du document :
la page est posée en perspective (homographie aléatoire) sur un fond, avec éclairage non uniforme,
ombre portée, bruit, flou et compression JPEG. Les 4 coins sont donc connus exactement
(vérité terrain), et le scan d'origine sert de référence pour juger le redressement.

Classes = 5 types de fond, du plus facile au plus difficile :
    bois, bureau_sombre, tissu, bureau_clair (peu de contraste), encombre (lignes parasites)

Usage : python scripts/prepare_dataset.py
Sortie : data/images/kaggle_perspective/<fond>/<scan>.jpg + groundtruth.csv
"""
import csv
import glob
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "raw", "kaggle_tables", "scans")
OUT = os.path.join(ROOT, "data", "images", "kaggle_perspective")
FONDS = ["bois", "bureau_sombre", "tissu", "bureau_clair", "encombre"]
W, H = 1600, 1200


def smooth_noise(rng, h, w, scale, ch=1):
    n = rng.normal(0, 1, (max(2, h // scale), max(2, w // scale), ch)).astype(np.float32)
    return cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC).reshape(h, w, ch)


def background(kind, rng, h=H, w=W):
    if kind == "bois":
        base = np.array([rng.uniform(60, 90), rng.uniform(110, 140), rng.uniform(160, 200)], np.float32)  # BGR
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        a = rng.uniform(0, np.pi)                           # direction des veines du bois
        coord = np.cos(a) * xx + np.sin(a) * yy
        warp = smooth_noise(rng, h, w, 300)[..., 0] * 30
        grain = np.sin((coord + warp) / rng.uniform(8, 16)) * 0.5 + 0.5
        img = base * (0.8 + 0.25 * grain[..., None]) + smooth_noise(rng, h, w, 40, 3) * 6
    elif kind == "bureau_sombre":
        img = np.full((h, w, 3), rng.uniform(25, 60), np.float32) + rng.uniform(-8, 8, 3)
        img += smooth_noise(rng, h, w, 60, 3) * 8 + rng.normal(0, 4, (h, w, 3))
    elif kind == "tissu":
        base = rng.uniform(40, 170, 3).astype(np.float32)
        p = rng.uniform(4, 8)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        weave = (np.sin(xx / p * np.pi) * np.sin(yy / p * np.pi))
        img = base * (0.9 + 0.12 * weave[..., None]) + smooth_noise(rng, h, w, 30, 3) * 10
    elif kind == "bureau_clair":
        img = np.full((h, w, 3), rng.uniform(185, 215), np.float32) + rng.uniform(-6, 6, 3)
        img += smooth_noise(rng, h, w, 100, 3) * 5 + rng.normal(0, 3, (h, w, 3))
    else:  # encombre : bureau + objets rectangulaires et lignes droites parasites
        img = background(rng.choice(["bois", "bureau_sombre", "tissu"]), rng, h, w).astype(np.float32)
        for _ in range(rng.integers(4, 9)):
            col = rng.uniform(30, 240, 3).tolist()
            if rng.random() < 0.6:
                cx, cy = rng.uniform(0, w), rng.uniform(0, h)
                rw, rh, ang = rng.uniform(80, 450), rng.uniform(40, 300), rng.uniform(0, 180)
                box = cv2.boxPoints(((cx, cy), (rw, rh), ang)).astype(np.int32)
                cv2.fillPoly(img, [box], col)
            else:
                p1 = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
                p2 = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
                cv2.line(img, p1, p2, col, int(rng.integers(2, 10)))
    return np.clip(img, 0, 255)


def random_quad(rng, page_w, page_h):
    """Coins de la page dans la photo : échelle, rotation, inclinaison (perspective), translation."""
    s = rng.uniform(0.55, 0.85) * min(W / page_w, H / page_h)
    pw, ph = page_w * s, page_h * s
    rect = np.array([[-pw / 2, -ph / 2], [pw / 2, -ph / 2], [pw / 2, ph / 2], [-pw / 2, ph / 2]], np.float32)
    a = np.deg2rad(rng.uniform(-25, 25))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    q = rect @ R.T
    # perspective : un bord rétréci (caméra inclinée) + petit bruit sur chaque coin
    tilt = rng.uniform(0.0, 0.22)
    side = rng.integers(4)
    k0, k1 = side, (side + 1) % 4
    mid = (q[k0] + q[k1]) / 2
    q[k0] += (mid - q[k0]) * tilt
    q[k1] += (mid - q[k1]) * tilt
    q += rng.uniform(-0.04, 0.04, (4, 2)).astype(np.float32) * np.array([pw, ph], np.float32)
    lo, hi = q.min(0), q.max(0)
    margin = 30
    cx = rng.uniform(margin - lo[0], W - margin - hi[0]) if hi[0] - lo[0] < W - 2 * margin else W / 2 - (lo[0] + hi[0]) / 2
    cy = rng.uniform(margin - lo[1], H - margin - hi[1]) if hi[1] - lo[1] < H - 2 * margin else H / 2 - (lo[1] + hi[1]) / 2
    return q + np.array([cx, cy], np.float32)


def make_photo(scan, kind, rng):
    ph, pw = scan.shape[:2]
    bg = background(kind, rng)
    quad = random_quad(rng, pw, ph)
    src = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src, quad)
    paper = scan.astype(np.float32) * rng.uniform(0.9, 1.0, 3).astype(np.float32)   # teinte du papier
    warped = cv2.warpPerspective(paper, M, (W, H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.ones((ph, pw), np.float32), M, (W, H), flags=cv2.INTER_LINEAR)
    # ombre portée sous la feuille
    off = rng.uniform(-15, 15, 2)
    sh = cv2.warpAffine(mask, np.float32([[1, 0, off[0]], [0, 1, off[1]]]), (W, H))
    sh = cv2.GaussianBlur(sh, (0, 0), rng.uniform(6, 18))
    bg = bg * (1 - rng.uniform(0.25, 0.5) * sh[..., None])
    img = warped * mask[..., None] + bg * (1 - mask[..., None])
    # éclairage non uniforme (dégradé + tache d'ombre douce)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ang = rng.uniform(0, 2 * np.pi)
    grad = (np.cos(ang) * xx / W + np.sin(ang) * yy / H)
    light = 1 + rng.uniform(0.1, 0.35) * (grad - grad.mean())
    if rng.random() < 0.5:
        c = rng.uniform([0, 0], [W, H])
        r = rng.uniform(200, 600)
        light *= 1 - rng.uniform(0.1, 0.3) * np.exp(-((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / (2 * r * r))
    img *= light[..., None] * rng.uniform(0.85, 1.05)
    img += rng.normal(0, rng.uniform(2, 6), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    sigma = rng.uniform(0, 1.3)
    if sigma > 0.3:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 93))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), quad


if __name__ == "__main__":
    scans = sorted(glob.glob(os.path.join(SRC, "*.jpg")))
    if not scans:
        raise SystemExit(f"Aucun scan dans {SRC} : télécharger et décompresser la base Kaggle d'abord.")
    rows = []
    for i, path in enumerate(scans):
        rng = np.random.default_rng(i)
        kind = FONDS[i % len(FONDS)]
        scan = cv2.imread(path)
        photo, quad = make_photo(scan, kind, rng)
        name = os.path.splitext(os.path.basename(path))[0].replace(".", "-")
        rel = f"{kind}/{name}.jpg"
        os.makedirs(os.path.join(OUT, kind), exist_ok=True)
        cv2.imwrite(os.path.join(OUT, rel), photo, [cv2.IMWRITE_JPEG_QUALITY, 95])
        orient = "paysage" if scan.shape[1] > scan.shape[0] else "portrait"
        rows.append([rel, kind, os.path.basename(path), scan.shape[1], scan.shape[0], orient]
                    + [round(float(v), 2) for v in quad.ravel()])
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(scans)}")
    with open(os.path.join(OUT, "groundtruth.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "classe", "scan", "scan_w", "scan_h", "orientation",
                    "tl_x", "tl_y", "tr_x", "tr_y", "br_x", "br_y", "bl_x", "bl_y"])
        w.writerows(rows)
    print(f"{len(rows)} photos écrites dans {OUT}")
