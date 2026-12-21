"""Document Perspective Correction : les 4 phases du sujet 11.

1. Prétraitement      : lissage (bilatéral + gaussien + fermeture) puis filtre de Canny.
2. Caractéristiques   : lignes de Hough + plus grand contour quadrilatère à 4 coins.
3. Apprentissage      : calcul de la matrice de perspective H (3x3) à partir des 4 coins
                        (méthode DLT écrite à la main, vérifiée avec cv2.getPerspectiveTransform).
4. Reconnaissance     : redressement à plat avec cv2.warpPerspective (+ rendu « scan » optionnel).

Toutes les fonctions travaillent sur des images BGR (convention OpenCV).
"""
from __future__ import annotations

import time

import cv2
import numpy as np

TARGET_H = 500  # hauteur de travail des phases 1-2 (les coins sont remis à l'échelle ensuite)


# ----------------------------------------------------------------------------------------------
# Phase 1 : prétraitement
# ----------------------------------------------------------------------------------------------
def resize_keep_ratio(img, target_h=TARGET_H):
    ratio = img.shape[0] / float(target_h)
    small = cv2.resize(img, (int(round(img.shape[1] / ratio)), target_h), interpolation=cv2.INTER_AREA)
    return small, ratio


def auto_canny(gray, pct=90):
    """Canny avec seuils automatiques tirés de la distribution du gradient.

    La règle classique « médiane ± 33 % » échoue sur les images claires (feuille blanche sur
    bureau clair : seuils trop hauts, aucun bord). Ici, le seuil haut est le percentile `pct`
    de la norme du gradient de Sobel (|gx| + |gy|, la norme L1 utilisée par Canny),
    et le seuil bas vaut la moitié du seuil haut.
    """
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    upper = float(max(20.0, np.percentile(np.abs(gx) + np.abs(gy), pct)))
    lower = 0.5 * upper
    return cv2.Canny(gray, lower, upper), (int(lower), int(upper))


def preprocess(img, text_kernel=7, pct=90):
    small, ratio = resize_keep_ratio(img)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.bilateralFilter(gray, 9, 75, 75)          # retire le bruit, garde les bords nets
    blurred = cv2.GaussianBlur(blurred, (5, 5), 0)          # stabilise les gradients
    if text_kernel:                                         # efface le texte sombre sur la feuille claire
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (text_kernel, text_kernel))
        blurred = cv2.morphologyEx(blurred, cv2.MORPH_CLOSE, k)
    edges, thresholds = auto_canny(blurred, pct)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    return dict(small=small, ratio=ratio, gray=gray, blurred=blurred, edges=edges, thresholds=thresholds)


# ----------------------------------------------------------------------------------------------
# Phase 2 : extraction de caractéristiques
# ----------------------------------------------------------------------------------------------
def hough_lines(edges, thresh_ratio=0.15):
    """Transformée de Hough standard : chaque droite x·cosθ + y·sinθ = ρ (triées par votes)."""
    t = int(thresh_ratio * min(edges.shape[:2]))
    lines = cv2.HoughLines(edges, 1, np.pi / 180, t)
    return np.empty((0, 2), np.float32) if lines is None else lines.reshape(-1, 2)


def merge_lines(lines, rho_tol=20, theta_tol=np.deg2rad(10)):
    kept = []
    for rho, th in lines:
        dup = any((abs(rho - r) < rho_tol and abs(th - t) < theta_tol) or
                  (abs(rho + r) < rho_tol and abs(abs(th - t) - np.pi) < theta_tol)
                  for r, t in kept)
        if not dup:
            kept.append((rho, th))
    return np.array(kept, np.float32).reshape(-1, 2)


def split_orientations(lines):
    """k-means (k=2) sur (cos2θ, sin2θ) : bords « horizontaux » vs « verticaux » du document."""
    feats = np.stack([np.cos(2 * lines[:, 1]), np.sin(2 * lines[:, 1])], 1).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    _, labels, _ = cv2.kmeans(feats, 2, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    return lines[labels == 0], lines[labels == 1]


def order_points(pts):
    """Ordre : haut-gauche, haut-droit, bas-droit, bas-gauche."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -np.argmin(pts.sum(1)), axis=0)


def is_valid_quad(q, shape, min_area=0.08, max_area=0.98):
    q = np.asarray(q, np.float32).reshape(4, 2)
    h, w = shape[:2]
    if not cv2.isContourConvex(q.reshape(-1, 1, 2).astype(np.int32)):
        return False
    area = cv2.contourArea(q)
    if area < min_area * h * w or area > max_area * h * w:
        return False
    m = 0.1 * max(h, w)
    if (q[:, 0] < -m).any() or (q[:, 0] > w + m).any() or (q[:, 1] < -m).any() or (q[:, 1] > h + m).any():
        return False
    for k in range(4):
        v1, v2 = q[k - 1] - q[k], q[(k + 1) % 4] - q[k]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if min(n1, n2) < 0.1 * min(h, w):
            return False
        if abs(v1 @ v2 / (n1 * n2)) > np.cos(np.deg2rad(45)):  # angles entre 45° et 135°
            return False
    return True


def _perimeter_samples(q, n):
    a = np.asarray(q, np.float32)
    b = np.roll(a, -1, 0)
    t = np.linspace(0, 1, n, endpoint=False, dtype=np.float32)[:, None]
    pts = (a[:, None, :] + t[None] * (b - a)[:, None, :]).reshape(-1, 2)
    c = a.mean(0)
    # normale de chaque côté, orientée vers l'intérieur du quadrilatère
    d = b - a
    nrm = np.stack([-d[:, 1], d[:, 0]], 1) / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
    mid = (a + b) / 2
    nrm *= np.sign(((c - mid) * nrm).sum(1, keepdims=True) + 1e-9)
    return pts, np.repeat(nrm, n, axis=0)


def edge_support(q, dist, n=60, tol=3.0, gray=None, offset=4.0, min_contrast=3.0):
    """Part du périmètre du quadrilatère appuyée sur un bord de Canny (0..1).

    Si `gray` est donné, un point ne compte que si, de part et d'autre du côté, l'intérieur
    (le papier) est plus clair que l'extérieur (le fond) : un document est une feuille claire.
    Cela élimine les quadrilatères formés par des lignes du fond (veines du bois, objets).
    """
    h, w = dist.shape
    pts, nrm = _perimeter_samples(q, n)
    x, y = pts[:, 0].astype(int), pts[:, 1].astype(int)
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    hits = np.zeros(len(pts), bool)
    hits[inside] = dist[y[inside], x[inside]] <= tol
    if gray is not None:
        pin = (pts + offset * nrm).astype(np.float32)
        pout = (pts - offset * nrm).astype(np.float32)
        g = gray.astype(np.float32)
        vin = cv2.remap(g, pin[:, 0:1], pin[:, 1:2], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
        vout = cv2.remap(g, pout[:, 0:1], pout[:, 1:2], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
        hits &= (vin - vout) > min_contrast
    return float(hits.mean())


def largest_quad_contour(edges, dist=None, gray=None, min_support=0.5):
    """Plus grand contour qui, simplifié par Douglas-Peucker, donne un quadrilatère valide.

    Si `dist` et `gray` sont donnés, on écarte les quadrilatères mal appuyés sur les bords
    (contour qui a « fusionné » avec un objet du fond) et on passe au contour suivant.
    """
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    for c in contours:
        peri = cv2.arcLength(c, True)
        for eps in (0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(c, eps * peri, True)
            if len(approx) == 4 and is_valid_quad(approx, edges.shape):
                q = order_points(approx)
                if dist is None or edge_support(q, dist, gray=gray) >= min_support:
                    return q, contours
    return None, contours


def intersection(l1, l2):
    A = np.array([[np.cos(l1[1]), np.sin(l1[1])], [np.cos(l2[1]), np.sin(l2[1])]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, np.array([l1[0], l2[0]])).astype(np.float32)


def hough_quad(edges, max_per_family=10, dist=None, gray=None):
    """Meilleur quadrilatère formé par 2 lignes de chaque famille (score = support × √aire)."""
    lines = merge_lines(hough_lines(edges))[:40]
    if len(lines) < 4:
        return None, lines
    f1, f2 = split_orientations(lines)
    f1, f2 = f1[:max_per_family], f2[:max_per_family]
    if dist is None:
        dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
    best, best_score = None, -1.0
    for a in range(len(f1)):
        for b in range(a + 1, len(f1)):
            for c in range(len(f2)):
                for d in range(c + 1, len(f2)):
                    pts = [intersection(p, q) for p in (f1[a], f1[b]) for q in (f2[c], f2[d])]
                    if any(p is None for p in pts):
                        continue
                    q = order_points(np.array(pts))
                    if not is_valid_quad(q, edges.shape):
                        continue
                    s = edge_support(q, dist, gray=gray) * np.sqrt(cv2.contourArea(q))
                    if s > best_score:
                        best, best_score = q, s
    return best, lines


def detect_document(pre, min_support=0.35):
    """Combine les deux méthodes et garde le quadrilatère le mieux appuyé sur les bords.

    Retourne (coins en pixels de l'image réduite ou None, méthode, confiance 0..1, infos).
    Si aucun quadrilatère n'est assez appuyé sur des bords, l'image est rejetée :
    c'est le cas d'une image sans document.
    """
    edges = pre["edges"]
    dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
    gray = pre["blurred"]
    q_c, contours = largest_quad_contour(edges, dist=dist, gray=gray)
    q_h, lines = hough_quad(edges, dist=dist, gray=gray)
    cands = []
    for q, name in ((q_c, "contour"), (q_h, "hough")):
        if q is not None:
            cands.append((edge_support(q, dist, gray=gray), name, q))
    info = dict(contours=contours, lines=lines,
                quad_contour=q_c, quad_hough=q_h,
                scores={name: round(s, 3) for s, name, _ in cands})
    if not cands:
        return None, "aucun", 0.0, info
    # Le contour est plus précis quand il existe : on le garde sauf s'il est nettement moins appuyé.
    cands.sort(key=lambda c: (c[0] + (0.05 if c[1] == "contour" else 0)), reverse=True)
    s, name, q = cands[0]
    if s < min_support:
        return None, "rejeté", s, info
    return q, name, s, info


def refine_corners(img, corners, search=None, n=60):
    """Affine les 4 coins en pleine résolution (précision sous-pixel).

    La détection travaille sur une image réduite à 500 px : 1 px d'erreur y vaut ≈ 2 px ou plus
    dans l'image d'origine. Pour chaque côté du quadrilatère, on cherche, perpendiculairement au
    côté, le point de gradient maximal (bord de la feuille), puis on ajuste une droite robuste
    (cv2.fitLine, perte de Huber). Les nouveaux coins sont les intersections des côtés voisins.
    """
    corners = order_points(corners)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gray = cv2.GaussianBlur(gray, (0, 0), 1.2).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    if search is None:
        search = max(4.0, 2.5 * img.shape[0] / TARGET_H)
    offs = np.arange(-search, search + 0.25, 0.5, dtype=np.float32)
    s = np.linspace(0.08, 0.92, n, dtype=np.float32)
    lines = []
    for k in range(4):
        a, b = corners[k], corners[(k + 1) % 4]
        d = b - a
        t = d / (np.linalg.norm(d) + 1e-9)
        nrm = np.array([-t[1], t[0]], np.float32)
        base = a[None] + s[:, None] * d[None]                          # n points sur le côté
        pts = base[:, None, :] + offs[None, :, None] * nrm[None, None]  # n × m positions testées
        mx, my = pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32)
        g = np.abs(cv2.remap(gx, mx, my, cv2.INTER_LINEAR) * nrm[0] +
                   cv2.remap(gy, mx, my, cv2.INTER_LINEAR) * nrm[1])    # gradient le long de la normale
        best = g.argmax(1)
        strength = g[np.arange(n), best]
        keep = strength > max(10.0, 0.3 * np.median(strength))
        if keep.sum() < n // 3:
            lines.append(None)
            continue
        sel = pts[np.arange(n), best][keep]
        vx, vy, x0, y0 = cv2.fitLine(sel.reshape(-1, 1, 2), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = corners.copy()
    for k in range(4):
        l1, l2 = lines[k - 1], lines[k]                # côté arrivant au coin k et côté partant de k
        if l1 is None or l2 is None:
            continue
        (p1, v1), (p2, v2) = l1, l2
        A = np.array([v1, -v2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            continue
        u = np.linalg.solve(A, p2 - p1)
        c = p1 + u[0] * v1
        if np.linalg.norm(c - corners[k]) <= 2 * search:  # garde-fou : pas de saut aberrant
            out[k] = c
    return out.astype(np.float32)


def locate_document(img, refine=True):
    """Phases 1-2 complètes : coins du document dans l'image d'origine (ou None)."""
    pre = preprocess(img)
    q, method, conf, info = detect_document(pre)
    corners = None
    if q is not None:
        corners = q * pre["ratio"]
        if refine:
            corners = refine_corners(img, corners)
    return corners, method, conf, info, pre


# ----------------------------------------------------------------------------------------------
# Phase 3 : calcul de la matrice de transformation perspective
# ----------------------------------------------------------------------------------------------
def output_size(corners):
    """Taille du document redressé : plus grandes longueurs des côtés opposés."""
    tl, tr, br, bl = corners
    w = max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))
    h = max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))
    return int(round(w)), int(round(h))


def homography_dlt(src, dst):
    """Direct Linear Transform : résout A·h = 0 (8 équations, 9 inconnues) par SVD.

    Pour chaque correspondance (x, y) -> (u, v) :
        [-x -y -1  0  0  0  u·x  u·y  u]
        [ 0  0  0 -x -y -1  v·x  v·y  v]
    h = dernier vecteur singulier droit, puis normalisation h33 = 1.
    """
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(A, np.float64))
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2]


def compute_homography(corners):
    corners = np.asarray(corners, np.float32)
    w, h = output_size(corners)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    H_cv = cv2.getPerspectiveTransform(corners, dst)
    H_dlt = homography_dlt(corners, dst)
    # Erreur de reprojection des 4 coins avec la matrice DLT
    proj = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), H_dlt).reshape(-1, 2)
    reproj = float(np.abs(proj - dst).max())
    return dict(H=H_cv, H_dlt=H_dlt, size=(w, h), dst=dst,
                max_diff=float(np.abs(H_cv - H_dlt).max()), reproj_error=reproj)


# ----------------------------------------------------------------------------------------------
# Phase 4 : redressement (inférence)
# ----------------------------------------------------------------------------------------------
def warp(img, H, size):
    return cv2.warpPerspective(img, H, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def enhance(warped, mode="scan"):
    if mode == "scan":  # noir et blanc façon scanner
        g = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        bg = cv2.medianBlur(cv2.dilate(g, np.ones((7, 7), np.uint8)), 31)
        norm = cv2.divide(g, bg, scale=255)                         # retire les ombres
        bw = cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 15)
        return cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
    if mode == "color":  # couleurs ravivées (CLAHE sur la luminance)
        lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    return warped


# ----------------------------------------------------------------------------------------------
# Évaluation
# ----------------------------------------------------------------------------------------------
def quad_iou(q1, q2):
    q1 = np.asarray(q1, np.float32).reshape(4, 2)
    q2 = np.asarray(q2, np.float32).reshape(4, 2)
    inter, _ = cv2.intersectConvexConvex(order_points(q1), order_points(q2))
    union = cv2.contourArea(order_points(q1)) + cv2.contourArea(order_points(q2)) - inter
    return float(inter / union) if union > 0 else 0.0


def rectification_score(warped, reference):
    """Corrélation croisée normalisée (ZNCC, -1..1) entre la page redressée et le scan d'origine.

    Les deux images sont mises à la taille du scan, en niveaux de gris, légèrement lissées.
    1.0 = redressement parfait ; une page mal redressée (texte décalé) donne une valeur faible.
    """
    h, w = reference.shape[:2]
    a = cv2.cvtColor(cv2.resize(warped, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    a = cv2.GaussianBlur(a, (0, 0), 1.5).astype(np.float32)
    b = cv2.GaussianBlur(b, (0, 0), 1.5).astype(np.float32)
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


# ----------------------------------------------------------------------------------------------
# Pipeline complet
# ----------------------------------------------------------------------------------------------
def run(img, corners=None, mode="scan", with_visuals=True):
    """Exécute les 4 phases. `corners` (image originale) permet d'imposer des coins corrigés à la main."""
    t0 = time.perf_counter()
    timings = {}
    pre = preprocess(img)
    timings["pretraitement"] = time.perf_counter() - t0

    t1 = time.perf_counter()
    if corners is None:
        q, method, conf, info = detect_document(pre)
        corners_full = None if q is None else refine_corners(img, q * pre["ratio"])
    else:
        info = dict(contours=[], lines=np.empty((0, 2)), scores={})
        corners_full, method, conf = order_points(corners), "manuel", 1.0
    timings["caracteristiques"] = time.perf_counter() - t1

    out = dict(method=method, confidence=round(float(conf), 3), scores=info["scores"],
               thresholds=pre["thresholds"], n_lines=int(len(info["lines"])),
               n_contours=int(len(info["contours"])), image_size=(img.shape[1], img.shape[0]),
               corners=None, visuals={}, timings=timings)
    if with_visuals:
        out["visuals"].update(_visuals_phase12(pre, info, None if corners_full is None else corners_full / pre["ratio"]))

    if corners_full is None:
        timings["total"] = time.perf_counter() - t0
        return out

    t2 = time.perf_counter()
    hom = compute_homography(corners_full)
    timings["matrice"] = time.perf_counter() - t2

    t3 = time.perf_counter()
    warped = warp(img, hom["H"], hom["size"])
    enhanced = enhance(warped, mode)
    timings["redressement"] = time.perf_counter() - t3
    timings["total"] = time.perf_counter() - t0

    out.update(corners=corners_full.round(2).tolist(), H=hom["H"].tolist(), H_dlt=hom["H_dlt"].tolist(),
               H_max_diff=hom["max_diff"], reproj_error=hom["reproj_error"], output_size=hom["size"])
    out["visuals"]["warped"] = warped
    out["visuals"]["enhanced"] = enhanced
    return out


def _visuals_phase12(pre, info, quad):
    small = pre["small"]
    hough = small.copy()
    lines = info["lines"]
    if len(lines) >= 2:
        g1, g2 = split_orientations(lines)
        for fam, col in ((g1, (255, 120, 60)), (g2, (60, 200, 255))):
            for rho, th in fam:
                a, b = np.cos(th), np.sin(th)
                x0, y0 = a * rho, b * rho
                cv2.line(hough, (int(x0 - 2000 * b), int(y0 + 2000 * a)),
                         (int(x0 + 2000 * b), int(y0 - 2000 * a)), col, 1, cv2.LINE_AA)
    cont = small.copy()
    if info["contours"]:
        cv2.drawContours(cont, info["contours"], -1, (0, 220, 255), 1, cv2.LINE_AA)
    det = small.copy()
    if quad is not None:
        overlay = det.copy()
        cv2.fillPoly(overlay, [quad.astype(np.int32)], (129, 185, 16))
        det = cv2.addWeighted(overlay, 0.25, det, 0.75, 0)
        cv2.polylines(det, [quad.astype(np.int32)], True, (129, 185, 16), 2, cv2.LINE_AA)
        for x, y in quad.astype(int):
            cv2.circle(det, (int(x), int(y)), 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(det, (int(x), int(y)), 6, (129, 185, 16), 2, cv2.LINE_AA)
    return dict(original=small, gray=pre["gray"], blurred=pre["blurred"], edges=pre["edges"],
                hough=hough, contours=cont, detection=det)
