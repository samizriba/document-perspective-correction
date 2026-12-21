# Sujet 11 — Document Perspective Correction (Image)

Redressement automatique de documents photographiés en perspective, avec OpenCV, une API FastAPI et une interface React.

| Phase | Ce qui est fait | Code |
|---|---|---|
| 1. Prétraitement | Réduction à 500 px, gris, filtre bilatéral, flou gaussien, fermeture 7×7 (efface le texte), **Canny** avec seuils tirés du gradient | `preprocess`, `auto_canny` |
| 2. Caractéristiques | **Transformée de Hough** (2 familles de droites, intersections) et **plus grand contour quadrilatère à 4 coins** (`approxPolyDP`). On garde le candidat le mieux appuyé sur les bords ; l'image est rejetée si aucun n'est fiable | `hough_quad`, `largest_quad_contour`, `detect_document` |
| 3. Apprentissage | **Matrice de perspective H** par `cv2.getPerspectiveTransform`, vérifiée par une **DLT** écrite à la main (SVD) | `compute_homography`, `homography_dlt` |
| 4. Reconnaissance | Redressement à plat par **`cv2.warpPerspective`**, plus un rendu « scan » noir et blanc | `warp`, `enhance` |

Tout le traitement est dans `core/pipeline.py`. Le notebook, l'évaluation et l'API l'utilisent tous les trois.

## Base de données

**Scanned Document: Table Dataset** (Kaggle, [`jayasooryantm/table-extraction`](https://www.kaggle.com/datasets/jayasooryantm/table-extraction), licence MIT) : 509 pages d'articles scientifiques scannées à plat. Elle ne contient que des documents : ni carte d'identité, ni image hors document.

Comme les scans n'ont pas de distorsion, `scripts/prepare_dataset.py` pose chaque page en perspective sur un fond. Il applique une rotation de ±25°, une inclinaison de la caméra, une ombre portée, un éclairage non uniforme, du bruit, du flou et une compression JPEG. Cela donne :
- une **vérité terrain exacte** des 4 coins, pour mesurer la détection (IoU) ;
- le **scan d'origine** comme référence, pour mesurer le redressement (ZNCC).

Classes = 5 types de fond : `bois`, `bureau_sombre`, `tissu`, `bureau_clair` (peu de contraste) et `encombre` (objets et lignes parasites).

## Structure

```
core/pipeline.py            les 4 phases + métriques (IoU, ZNCC)
scripts/prepare_dataset.py  scans Kaggle -> photos en perspective + groundtruth.csv
scripts/evaluate.py         évaluation sur toute la base -> results/evaluation.json
scripts/build_notebook.py   régénère le notebook
backend/app.py              API FastAPI (sert aussi l'interface compilée)
frontend/                   interface React (Vite)
Document_Perspective_Correction.ipynb
```

## Installation et lancement

```bash
pip install opencv-python numpy pandas matplotlib fastapi uvicorn

# 1. Données : télécharger la base Kaggle et la décompresser dans data/raw/kaggle_tables/scans/
python scripts/prepare_dataset.py
python scripts/evaluate.py

# 2. Interface
cd frontend && npm install && npm run build && cd ..
python backend/app.py            # http://127.0.0.1:8000
```

Pour développer l'interface : lancer `python backend/app.py`, puis `npm run dev` dans `frontend/` (http://localhost:5173, l'API est relayée).

## Interface

- **Studio** : glisser-déposer une photo ou choisir une image de la base. Le Studio affiche les 4 phases avec leurs images intermédiaires et leurs temps de calcul, puis la matrice H (OpenCV et DLT). On peut **déplacer les coins à la souris** puis redresser à nouveau. Un curseur avant/après compare la photo et la page redressée ; trois rendus sont proposés (scan N&B, couleur, brut), avec téléchargement.
- **Base de données** : nombre d'images, classes, échantillons par classe.
- **Évaluation** : précision par fond, comparaison contour / Hough / combiné, distribution de l'IoU et cas difficiles (cliquer un cas l'ouvre dans le Studio).
- **Méthode** : explication des 4 phases.

## Résultats (509 images)

| Mesure | Valeur |
|---|---|
| Détection correcte (IoU ≥ 0,90) | **97,5 %** |
| IoU moyen / médian | 0,990 / 0,999 |
| Erreur médiane des coins | 0,3 px (3,7 px sans l'affinage sous-pixel) |
| ZNCC page redressée / scan d'origine | 0,816 (0,876 avec les coins vrais) |
| Contour seul / Hough seul / combiné | 90,2 % / 85,5 % / 97,5 % |

Par fond : bois 98 %, bureau sombre 100 %, tissu 97 %, bureau clair 95 %, encombré 97 %.

Trois améliorations ont compté, mesurées sur la base :
1. **Seuils de Canny tirés du gradient** : la règle « médiane ± 33 % » ne trouvait aucun bord sur les images claires (0 % de détection).
2. **Polarité des bords** : le papier doit être plus clair que le fond. Cela élimine les quadrilatères formés par les veines du bois ou les objets (93,9 % → 97,5 %).
3. **Affinage sous-pixel des coins** en pleine résolution (erreur médiane 3,2 px → 0,3 px ; ZNCC 0,61 → 0,82).

Contrôle sur de vraies photos (250 images SmartDoc 2015, non utilisées pour le réglage) : 50 % de détection correcte. On obtient 58 à 85 % sur les fonds simples, mais presque 0 % sur les deux fonds très encombrés. Les photos réelles restent plus difficiles que la perspective simulée.

## Limites
- Fond clair peu contrasté, fonds encombrés de lignes droites.
- Documents pliés ou courbés : une homographie ne suffit plus.
- La perspective est simulée : une photo réelle ajoute la distorsion de l'objectif et des reflets.
