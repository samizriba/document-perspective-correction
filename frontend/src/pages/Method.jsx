const PHASES = [
  {
    n: 1, title: 'Prétraitement : lissage et filtre de Canny',
    text: "On réduit l'image à 500 px de haut (les coins sont remis à l'échelle à la fin), on passe en niveaux de gris, puis on lisse pour que Canny ne garde que les vrais bords de la feuille.",
    items: [
      'Filtre bilatéral (9, 75, 75) : retire le bruit en gardant les bords nets',
      'Flou gaussien 5×5 : stabilise les gradients',
      'Fermeture morphologique 7×7 : efface le texte sombre de la page',
      'Canny avec seuils automatiques : haut = 90ᵉ percentile de |Gx| + |Gy|, bas = haut / 2',
      'Fermeture 5×5 des bords pour reconnecter les contours coupés',
    ],
  },
  {
    n: 2, title: 'Extraction : lignes de Hough et plus grand quadrilatère',
    text: 'Deux méthodes complémentaires proposent les 4 coins. On garde la mieux appuyée sur les bords de Canny.',
    items: [
      'Contour : cv2.findContours, puis approxPolyDP (2 à 5 % du périmètre), puis le plus grand polygone à 4 sommets convexe, aux angles entre 45° et 135°',
      'Hough : cv2.HoughLines (x·cosθ + y·sinθ = ρ), fusion des doublons, k-means en 2 familles d\'orientation',
      'Coins de Hough = intersections de 2 droites de chaque famille ; score = support des bords × √aire',
      'Support des bords = part du périmètre qui tombe à moins de 3 px d\'un bord (transformée de distance)',
      'Polarité : un point du périmètre ne compte que si l\'intérieur (papier) est plus clair que l\'extérieur (fond)',
      'Rejet si le support est inférieur à 35 % : image sans document fiable',
      'Affinage sous-pixel en pleine résolution : gradient maximal perpendiculaire à chaque côté, cv2.fitLine, intersections',
    ],
  },
  {
    n: 3, title: 'Apprentissage : matrice de transformation perspective',
    text: "Les 4 correspondances coin de la photo vers coin de la page plate déterminent l'homographie H (3×3, 8 degrés de liberté).",
    items: [
      'Taille de sortie : plus grandes longueurs des côtés opposés du quadrilatère',
      'cv2.getPerspectiveTransform(src, dst)',
      'Vérification par une DLT écrite à la main : système A·h = 0, résolu par SVD (NumPy)',
      'Les deux matrices coïncident (écart inférieur à 1e-6) ; erreur de reprojection des coins quasi nulle',
    ],
  },
  {
    n: 4, title: 'Reconnaissance : redressement à plat',
    text: "cv2.warpPerspective applique H à l'image en pleine résolution (interpolation bicubique). La distorsion de perspective disparaît.",
    items: [
      'Rendu « Scan N&B » : on divise par le fond estimé (retire les ombres), puis seuillage adaptatif gaussien',
      'Rendu « Couleur » : CLAHE sur la luminance (espace Lab)',
      "Contrôle qualité : ZNCC entre la page redressée et le scan Kaggle d'origine",
    ],
  },
]

export default function Method() {
  return (
    <div className="stack">
      {PHASES.map((p) => (
        <div key={p.n} className="card card-pad phase-card">
          <div className="phase-num">{p.n}</div>
          <div>
            <h3>{p.title}</h3>
            <p className="muted" style={{ fontSize: 14 }}>{p.text}</p>
            <ul>{p.items.map((t) => <li key={t}>{t}</li>)}</ul>
          </div>
        </div>
      ))}
    </div>
  )
}
