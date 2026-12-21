"""Construit Document_Perspective_Correction.ipynb (le code vient de core/pipeline.py).

Usage : python scripts/build_notebook.py   puis exécuter le notebook (Run All).
"""
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md("""# Sujet 11 : Document Perspective Correction (image)

**Base de données :** *Scanned Document: Table Dataset* (Kaggle, `jayasooryantm/table-extraction`, licence MIT) : 509 pages scannées à plat.

Les 4 phases du sujet :
1. **Prétraitement** : lissage de l'image et filtre de Canny.
2. **Extraction de caractéristiques** : lignes de Hough et plus grand contour quadrilatère à 4 coins.
3. **Apprentissage** : calcul de la matrice de transformation perspective (`getPerspectiveTransform`, vérifiée par une DLT écrite à la main).
4. **Reconnaissance** : redressement à plat avec `cv2.warpPerspective`.

Tout le code de traitement est dans `core/pipeline.py`. Il est partagé avec l'interface web (`backend/` + `frontend/`)."""),
    code("""import os, sys
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath("."))
from core import pipeline as P

plt.rcParams["figure.dpi"] = 100
DATA = "data/images/kaggle_perspective"
SCANS = "data/raw/kaggle_tables/scans"
gt = pd.read_csv(os.path.join(DATA, "groundtruth.csv"))

def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img

def show(images, titles, cols=3, size=4.5):
    rows = int(np.ceil(len(images) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols, size * 0.8 * rows))
    for ax in np.ravel(axes): ax.axis("off")
    for ax, im, t in zip(np.ravel(axes), images, titles):
        ax.imshow(rgb(im), cmap="gray"); ax.set_title(t, fontsize=10)
    plt.tight_layout(); plt.show()"""),
    md("""## 0. La base de données

Les scans Kaggle sont des pages à plat, sans distorsion : ce ne sont que des documents (aucune carte d'identité, aucune image hors document).
Pour étudier la perspective, `scripts/prepare_dataset.py` pose chaque page sur un fond. Il applique une rotation de ±25°, une inclinaison de la caméra, une ombre portée, un éclairage non uniforme, du bruit, du flou et une compression JPEG.
Les 4 coins sont donc connus exactement (vérité terrain), et le scan d'origine sert de référence pour juger le redressement.

**Classes = 5 types de fond**, du plus simple au plus difficile."""),
    code("""counts = gt["classe"].value_counts()
print("Nombre de scans Kaggle   :", gt["scan"].nunique())
print("Nombre total d'images    :", len(gt))
print("Nombre de classes        :", len(counts))
print("\\nImages par classe :"); print(counts.to_string())
print("\\nOrientation :"); print(gt["orientation"].value_counts().to_string())"""),
    code("""classes = ["bois", "bureau_sombre", "tissu", "bureau_clair", "encombre"]
fig, axes = plt.subplots(len(classes), 5, figsize=(16, 2.6 * len(classes)))
for r, c in enumerate(classes):
    sub = gt[gt["classe"] == c].sample(5, random_state=0)
    for k, (_, row) in enumerate(sub.iterrows()):
        im = rgb(cv2.imread(os.path.join(DATA, row["image"])))
        pts = np.array([[row[f"{n}_x"], row[f"{n}_y"]] for n in ("tl", "tr", "br", "bl")], np.int32)
        cv2.polylines(im, [pts], True, (255, 0, 0), 6)
        axes[r, k].imshow(im); axes[r, k].axis("off")
        if k == 0: axes[r, k].set_title(f"{c} ({counts[c]} images)", loc="left", fontweight="bold")
plt.suptitle("Échantillons par classe (rouge = vérité terrain)"); plt.tight_layout(); plt.show()"""),
    code("""row = gt[gt["classe"] == "bois"].iloc[3]
img = cv2.imread(os.path.join(DATA, row["image"]))
scan = cv2.imread(os.path.join(SCANS, row["scan"]))
gt_q = np.array([[row[f"{n}_x"], row[f"{n}_y"]] for n in ("tl", "tr", "br", "bl")], np.float32)
show([scan, img], [f"Scan Kaggle d'origine : {row['scan']}", "Photo en perspective générée"], cols=2, size=6)"""),
    md("""## 1. Phase de prétraitement : lissage et Canny

| Étape | Opération | Rôle |
|---|---|---|
| Réduction | `cv2.resize` (500 px de haut) | rapidité ; le `ratio` permet de revenir à l'image d'origine |
| Gris | `cv2.cvtColor` | Canny travaille sur un seul canal |
| Bilatéral | `cv2.bilateralFilter(9, 75, 75)` | retire le bruit en gardant les bords |
| Gaussien | `cv2.GaussianBlur 5×5` | stabilise les gradients |
| Fermeture 7×7 | `cv2.morphologyEx(MORPH_CLOSE)` | efface le texte sombre de la page |
| Canny | `cv2.Canny` | seuil haut = 90ᵉ percentile de \\|Gx\\| + \\|Gy\\|, seuil bas = haut / 2 |

La règle classique « médiane ± 33 % » ne trouvait **aucun bord** sur les images claires (feuille blanche sur fond clair) : ses seuils sont trop hauts. Les seuils tirés du gradient s'adaptent au contraste réel de l'image."""),
    code("""pre = P.preprocess(img)
show([pre["small"], pre["gray"], pre["blurred"], pre["edges"]],
     ["Image réduite", "Niveaux de gris", "Lissage (bilatéral + gaussien + fermeture)", f"Canny, seuils {pre['thresholds']}"], cols=4, size=4)

v = float(np.median(pre["blurred"]))
old = cv2.Canny(pre["blurred"], int(0.67 * v), int(min(255, 1.33 * v)))
raw = P.auto_canny(pre["gray"])[0]
show([old, raw, pre["edges"]], [f"Règle de la médiane : {(old > 0).sum()} pixels de bord",
     f"Sans lissage : {(raw > 0).sum()} pixels de bord", f"Avec lissage : {(pre['edges'] > 0).sum()} pixels de bord"], cols=3, size=4.5)"""),
    md("""## 2. Extraction de caractéristiques

**2.1 Transformée de Hough** : chaque droite s'écrit `x·cosθ + y·sinθ = ρ`. Les lignes proches sont fusionnées, puis un k-means (k = 2) sur `(cos2θ, sin2θ)` sépare les bords « haut/bas » des bords « gauche/droite ».

**2.2 Plus grand contour quadrilatère** : `findContours`, puis `approxPolyDP` (2 à 5 % du périmètre). On garde le plus grand polygone à 4 sommets qui est convexe, assez grand, et dont les angles sont entre 45° et 135°.

**2.3 Quadrilatère de Hough** : on intersecte 2 droites de chaque famille. Score = (part du périmètre sur un bord de Canny) × √aire.

**2.4 Choix final** : on garde le candidat le mieux appuyé sur les bords. On rejette l'image si moins de 35 % du périmètre est appuyé sur un bord."""),
    code("""q, method, conf, info = P.detect_document(pre)
lines = info["lines"]
g1, g2 = P.split_orientations(lines)
vis_h = pre["small"].copy()
for fam, col in ((g1, (0, 0, 255)), (g2, (255, 0, 0))):
    for rho, th in fam:
        a, b = np.cos(th), np.sin(th); x0, y0 = a * rho, b * rho
        cv2.line(vis_h, (int(x0 - 2000 * b), int(y0 + 2000 * a)), (int(x0 + 2000 * b), int(y0 - 2000 * a)), col, 1)
vis_c = pre["small"].copy(); cv2.drawContours(vis_c, info["contours"], -1, (0, 255, 255), 2)
vis_q = pre["small"].copy()
cv2.polylines(vis_q, [(gt_q / pre["ratio"]).astype(np.int32)], True, (255, 255, 0), 2)
if q is not None:
    cv2.polylines(vis_q, [q.astype(np.int32)], True, (0, 255, 0), 2)
show([vis_h, vis_c, vis_q], [f"Hough : {len(lines)} lignes (2 familles)", "10 plus grands contours",
     f"Retenu : {method} (support {conf:.0%}) ; cyan = vérité terrain"], cols=3, size=5)
print("Scores (support des bords) :", info["scores"])
print("IoU avec la vérité terrain :", round(P.quad_iou(q * pre["ratio"], gt_q), 4))"""),
    md("""## 3. Apprentissage : matrice de transformation perspective

L'homographie `H` (3×3, `h33 = 1`, 8 inconnues) envoie chaque coin de la photo `(x, y)` sur un coin de la page plate `(u, v)`. Chaque coin donne 2 équations :

$$\\begin{bmatrix}-x & -y & -1 & 0 & 0 & 0 & ux & uy & u\\\\ 0&0&0&-x&-y&-1&vx&vy&v\\end{bmatrix} h = 0$$

Les 4 coins donnent `A·h = 0` (8×9). La solution est le vecteur singulier de `A` associé à la plus petite valeur singulière (SVD). On compare avec `cv2.getPerspectiveTransform`."""),
    code("""corners = P.order_points(q * pre["ratio"])
hom = P.compute_homography(corners)
np.set_printoptions(precision=5, suppress=True)
print("Taille de sortie :", hom["size"])
print("\\nH (OpenCV) :\\n", hom["H"])
print("\\nH (DLT écrite à la main, SVD) :\\n", hom["H_dlt"])
print(f"\\nÉcart max entre les deux : {hom['max_diff']:.2e}")
print(f"Erreur de reprojection des 4 coins : {hom['reproj_error']:.2e} px")"""),
    md("## 4. Reconnaissance : redressement à plat"),
    code("""warped = P.warp(img, hom["H"], hom["size"])
scan_bw = P.enhance(warped, "scan")
print(f"ZNCC page redressée / scan d'origine : {P.rectification_score(warped, scan):.4f}")
show([img, warped, scan_bw, scan], ["Photo", "Redressé (warpPerspective)", "Rendu scan N&B", "Scan d'origine"], cols=4, size=4.2)"""),
    md("## 5. Résultats sur un exemple par classe"),
    code("""ims, titles = [], []
for c in classes:
    row = gt[gt["classe"] == c].iloc[0]
    im = cv2.imread(os.path.join(DATA, row["image"]))
    res = P.run(im, mode="none", with_visuals=True)
    ims += [res["visuals"]["detection"], res["visuals"].get("warped", np.zeros((10, 10, 3), np.uint8))]
    titles += [f"{c} : {res['method']}", "redressé"]
show(ims, titles, cols=4, size=3.8)"""),
    md("""## 6. Évaluation sur toute la base

`python scripts/evaluate.py` traite les 509 images et écrit `results/evaluation.json` (affiché aussi dans l'interface, page « Évaluation »).
- **Détection** : IoU entre le quadrilatère détecté et la vérité terrain ; la détection est correcte si IoU ≥ 0,90.
- **Redressement** : ZNCC entre la page redressée et le scan d'origine."""),
    code("""import json
ev = json.load(open("results/evaluation.json", encoding="utf-8"))
print(f"Images                      : {ev['n_images']}")
print(f"Précision (IoU >= 0.90)     : {ev['accuracy']:.1%}")
print(f"IoU moyen / médian          : {ev['mean_iou']:.3f} / {ev['median_iou']:.3f}")
print(f"Erreur moyenne des coins    : {ev['mean_corner_error_px']} px")
print(f"ZNCC moyen (pipeline)       : {ev['mean_zncc']:.3f}   (avec coins vrais : {ev['mean_zncc_gt']:.3f})")
print("Méthode seule               :", ev["per_method_alone"])
df = pd.DataFrame(ev["per_class"]).T.loc[classes]
display(df)
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].barh(df.index[::-1], df["accuracy"][::-1], color="#7462f5"); ax[0].set_xlim(0, 1); ax[0].set_title("Précision par fond (IoU ≥ 0,90)")
ev_df = pd.read_csv("results/evaluation.csv")
ax[1].hist(ev_df["iou"], bins=20, range=(0, 1), color="#7462f5"); ax[1].set_title("Distribution de l'IoU"); ax[1].set_xlabel("IoU")
plt.tight_layout(); plt.show()"""),
    md("""## Limites
- Fond clair et peu contrasté : le bord de la feuille est faible (classe `bureau_clair`).
- Fond encombré : les objets rectangulaires et les lignes droites peuvent tromper Hough ou le contour.
- Documents pliés ou courbés : les bords ne sont plus des droites et une homographie ne suffit plus.
- La perspective est simulée : une photo réelle ajoute la distorsion de l'objectif et des reflets."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, os.path.join(ROOT, "Document_Perspective_Correction.ipynb"))
print("Notebook écrit.")
