"""Statistiques d'une base : nombre total d'images, nombre de classes, images par classe,
et une figure d'échantillons par classe (avec les coins de vérité terrain en rouge).

Usage : python dataset_stats.py [dossier]   (défaut : images/smartdoc_full)
Sortie : affichage console + <dossier>/echantillons_par_classe.png
"""
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(ROOT, sys.argv[1] if len(sys.argv) > 1 else os.path.join("images", "smartdoc_full"))
N_PER_CLASS = 5

df = pd.read_csv(os.path.join(DIR, "groundtruth.csv"))
counts = df["classe"].value_counts().sort_index()

print(f"Nombre total d'images : {len(df)}")
print(f"Nombre de classes     : {len(counts)}")
print("\nImages par classe :")
print(counts.to_string())
if "fond" in df:
    print("\nImages par classe et par fond :")
    print(pd.crosstab(df["classe"], df["fond"], margins=True, margins_name="Total").to_string())

classes = list(counts.index)
fig, axes = plt.subplots(len(classes), N_PER_CLASS, figsize=(3.2 * N_PER_CLASS, 2.2 * len(classes)))
axes = np.atleast_2d(axes)
for r, cls in enumerate(classes):
    sub = df[df["classe"] == cls]
    sample = sub.sample(min(N_PER_CLASS, len(sub)), random_state=0)
    for c in range(N_PER_CLASS):
        ax = axes[r, c]
        ax.axis("off")
        if c >= len(sample):
            continue
        row = sample.iloc[c]
        img = cv2.cvtColor(cv2.imread(os.path.join(DIR, row["image"])), cv2.COLOR_BGR2RGB)
        pts = np.array([[row[f"{k}_x"], row[f"{k}_y"]] for k in ("tl", "tr", "br", "bl")], np.int32)
        cv2.polylines(img, [pts], True, (255, 0, 0), 6)
        ax.imshow(img)
        if c == 0:
            ax.set_title(f"{cls} ({counts[cls]} images)", loc="left", fontsize=11, fontweight="bold")
plt.tight_layout()
out = os.path.join(DIR, "echantillons_par_classe.png")
plt.savefig(out, dpi=80)
print("\nFigure enregistrée :", out)
