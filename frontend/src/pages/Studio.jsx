import { useEffect, useMemo, useRef, useState } from 'react'
import { api, CLASS_LABELS, fmtPct } from '../api'
import CornerEditor from '../components/CornerEditor'
import CompareSlider from '../components/CompareSlider'
import { IconCheck, IconDownload, IconReset, IconShuffle, IconUpload, IconWand, IconX } from '../components/Icons'

const PHASES = [
  { n: 1, title: 'Prétraitement', sub: 'Lissage + Canny', key: 'pretraitement' },
  { n: 2, title: 'Caractéristiques', sub: 'Hough + contour 4 coins', key: 'caracteristiques' },
  { n: 3, title: 'Matrice H', sub: 'Transformation perspective', key: 'matrice' },
  { n: 4, title: 'Redressement', sub: 'warpPerspective', key: 'redressement' },
]
const METHOD_LABEL = { contour: 'Contour', hough: 'Hough', manuel: 'Coins manuels', aucun: 'Aucun', 'rejeté': 'Rejeté' }

export default function Studio({ dataset, initialSample, onSampleConsumed }) {
  const [source, setSource] = useState(null)     // {sample} ou {image, name}
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [phase, setPhase] = useState(4)
  const [mode, setMode] = useState('scan')
  const [filter, setFilter] = useState('tous')
  const [edit, setEdit] = useState(null)         // coins en cours d'édition
  const [manual, setManual] = useState(null)     // coins imposés par l'utilisateur
  const [over, setOver] = useState(false)
  const [compact, setCompact] = useState(false)  // base de test réduite
  const fileRef = useRef(null)
  const resultsRef = useRef(null)

  const samples = useMemo(() => (dataset?.samples || []).filter((s) => filter === 'tous' || s.classe === filter), [dataset, filter])

  const run = async (src, { corners = null, m = mode } = {}) => {
    setLoading(true)
    setError(null)
    try {
      const body = { mode: m, corners, ...(src.sample ? { sample: src.sample } : { image: src.image }) }
      const res = await api.process(body)
      setResult(res)
      setEdit(res.corners || defaultQuad(res.image_size))
      if (!res.corners) setPhase(2)
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  const open = (src) => {
    setSource(src)
    setManual(null)
    setPhase(4)
    run(src, { corners: null })
    // Amène les résultats à l'écran, sous la base de test
    setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 50)
  }

  useEffect(() => {
    if (initialSample) {
      open({ sample: initialSample })
      onSampleConsumed?.()
    }
  }, [initialSample]) // eslint-disable-line react-hooks/exhaustive-deps

  const onFile = (file) => {
    if (!file || !file.type.startsWith('image/')) return setError('Choisissez un fichier image (JPG, PNG…).')
    const reader = new FileReader()
    reader.onload = () => open({ image: reader.result, name: file.name })
    reader.readAsDataURL(file)
  }

  const random = () => {
    const pool = dataset?.samples || []
    if (pool.length) open({ sample: pool[Math.floor(Math.random() * pool.length)].image })
  }

  const applyCorners = () => {
    setManual(edit)
    setPhase(4)
    run(source, { corners: edit })
  }

  const changeMode = (m) => {
    setMode(m)
    if (source) run(source, { corners: manual, m })
  }

  const detected = !!result?.corners
  const output = result && (mode === 'none' ? result.visuals.warped : result.visuals.enhanced)

  return (
    <div className="studio">
      <div className="studio-top">
        <div className="studio-intro">
          <div
            className={`drop ${over ? 'over' : ''}`}
            onClick={() => fileRef.current?.click()}
            onDragOver={(e) => { e.preventDefault(); setOver(true) }}
            onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); onFile(e.dataTransfer.files[0]) }}
          >
            <div className="drop-icon"><IconUpload width={22} height={22} /></div>
            <strong>Déposez une photo de document</strong>
            <span>ou cliquez pour parcourir · JPG, PNG</span>
            <input ref={fileRef} type="file" accept="image/*" hidden onChange={(e) => onFile(e.target.files[0])} />
          </div>
          <div className="card card-pad intro-card">
            <h3>Comment ça marche</h3>
            <p className="muted">Cliquez une image de la base de test ou déposez votre photo. Le pipeline détecte les bords, trouve les 4 coins, calcule la matrice de perspective et remet la page à plat.</p>
            <button className="btn btn-primary" onClick={random} disabled={!dataset?.samples?.length}><IconShuffle width={16} height={16} />Essayer un exemple au hasard</button>
          </div>
        </div>

        <div className="card card-pad testbase">
          <div className="card-head">
            <div>
              <h3>Base de test</h3>
              <span className="hint">{dataset?.total ?? '…'} images · {dataset?.classes?.length ?? 0} classes · {samples.length} affichées</span>
            </div>
            <div className="row">
              <button className="btn btn-sm" onClick={random} disabled={!dataset?.samples?.length}><IconShuffle width={15} height={15} />Au hasard</button>
              <button className="btn btn-sm" onClick={() => setCompact((v) => !v)}>{compact ? 'Agrandir' : 'Réduire'}</button>
            </div>
          </div>
          <div className="chips" style={{ marginBottom: 14 }}>
            {['tous', ...(dataset?.classes || [])].map((c) => (
              <button key={c} className={`chip ${filter === c ? 'active' : ''}`} onClick={() => setFilter(c)}>
                {c === 'tous' ? 'Tous' : CLASS_LABELS[c] || c}
                <span className="chip-count">{c === 'tous' ? dataset?.total : dataset?.per_class?.[c]}</span>
              </button>
            ))}
          </div>
          {dataset?.total === 0 && <p className="faint" style={{ fontSize: 13 }}>Base absente : lancez scripts/prepare_dataset.py.</p>}
          <div className={`gallery ${compact ? 'compact' : ''}`}>
            {samples.map((s) => (
              <button key={s.image} className={`thumb ${source?.sample === s.image ? 'active' : ''}`} onClick={() => open({ sample: s.image })} title={`${CLASS_LABELS[s.classe]} · ${s.scan}`}>
                <img src={api.thumb(s.image, 260)} alt={s.scan} loading="lazy" />
                <span className="thumb-tag">{CLASS_LABELS[s.classe] || s.classe}</span>
              </button>
            ))}
          </div>
        </div>
      </div>

      <section className="stack" ref={resultsRef}>
        {error && <div className="alert">{error}</div>}

        {loading && !result && (
          <div className="card empty"><div className="row"><div className="spinner" /> <span className="muted">Traitement en cours…</span></div></div>
        )}

        {result && (
          <div className="stack fade-in" style={{ position: 'relative' }}>
            <div className="kpis">
              <Kpi label="Méthode retenue" value={METHOD_LABEL[result.method] || result.method} />
              <Kpi label="Confiance (support des bords)" value={fmtPct(result.confidence, 0)} />
              <Kpi label="IoU / vérité terrain" value={result.iou != null ? result.iou.toFixed(3) : '—'} tone={result.iou == null ? null : result.iou >= 0.9 ? 'good' : 'bad'} />
              <Kpi label="ZNCC / scan d'origine" value={result.zncc != null ? result.zncc.toFixed(3) : '—'} />
              <Kpi label="Temps total" value={result.timings.total} unit="ms" />
            </div>

            <div className="stepper">
              {PHASES.map((p) => {
                const ok = p.n <= 2 || detected
                const fail = p.n === 2 && !detected
                return (
                  <button key={p.n} className={`step ${phase === p.n ? 'active' : ''} ${ok && !fail ? 'done' : ''} ${fail ? 'fail' : ''}`} onClick={() => setPhase(p.n)}>
                    <div className="step-top">
                      <span className="step-n">{phase === p.n ? p.n : fail ? <IconX width={13} height={13} /> : ok ? <IconCheck width={13} height={13} /> : p.n}</span>
                      <span className="step-ms num">{result.timings[p.key] != null ? `${result.timings[p.key]} ms` : '—'}</span>
                    </div>
                    <div className="step-title">{p.title}</div>
                    <div className="step-sub">{p.sub}</div>
                  </button>
                )
              })}
            </div>

            {!detected && (
              <div className="alert">
                Aucun document fiable détecté ({METHOD_LABEL[result.method]}). Placez les 4 coins à la main ci-dessous puis cliquez sur « Redresser avec ces coins ».
              </div>
            )}

            <div style={{ position: 'relative' }}>
              {loading && <div className="loading-veil"><div className="spinner" /></div>}
              {phase === 1 && <Phase1 r={result} />}
              {phase === 2 && <Phase2 r={result} edit={edit} setEdit={setEdit} apply={applyCorners} reset={() => setEdit(result.corners || defaultQuad(result.image_size))} />}
              {phase === 3 && <Phase3 r={result} />}
              {phase === 4 && <Phase4 r={result} output={output} mode={mode} changeMode={changeMode} source={source} />}
            </div>
          </div>
        )}
      </section>
    </div>
  )
}

function defaultQuad([w, h]) {
  return [[w * 0.2, h * 0.15], [w * 0.8, h * 0.15], [w * 0.8, h * 0.85], [w * 0.2, h * 0.85]]
}

function Kpi({ label, value, unit, tone }) {
  return (
    <div className="kpi">
      <div className="kpi-label">{label}</div>
      <div className="kpi-value" style={tone ? { color: `var(--${tone})` } : null}>{value}{unit && <small>{unit}</small>}</div>
    </div>
  )
}

function Frame({ src, title, note }) {
  return (
    <figure className="frame">
      <div className="viewer"><img src={src} alt={title} /></div>
      <figcaption><b>{title}</b><span>{note}</span></figcaption>
    </figure>
  )
}

function Phase1({ r }) {
  const v = r.visuals
  return (
    <div className="card card-pad">
      <div className="card-head">
        <h3>Phase 1 · Prétraitement</h3>
        <span className="hint">Image réduite à 500 px de haut</span>
      </div>
      <div className="frame-grid">
        <Frame src={v.original} title="Image réduite" note="cv2.resize" />
        <Frame src={v.gray} title="Niveaux de gris" note="cv2.cvtColor" />
        <Frame src={v.blurred} title="Lissage" note="bilatéral + gaussien + fermeture 7×7" />
        <Frame src={v.edges} title="Contours de Canny" note={`seuils ${r.thresholds[0]} / ${r.thresholds[1]}`} />
      </div>
      <div className="formula" style={{ marginTop: 16 }}>
        <b>Seuils automatiques :</b> seuil haut = 90ᵉ percentile de la norme du gradient de Sobel |G<sub>x</sub>| + |G<sub>y</sub>|, seuil bas = moitié du seuil haut.
        La fermeture morphologique 7×7 efface le texte sombre de la page avant Canny, pour ne garder que le bord de la feuille.
      </div>
    </div>
  )
}

function Phase2({ r, edit, setEdit, apply, reset }) {
  const v = r.visuals
  const [w, h] = r.image_size
  return (
    <div className="stack">
      <div className="card card-pad">
        <div className="card-head">
          <h3>Phase 2 · Extraction de caractéristiques</h3>
          <span className="hint num">{r.n_lines} lignes de Hough · {r.n_contours} contours</span>
        </div>
        <div className="frame-grid">
          <Frame src={v.hough} title="Lignes de Hough" note="2 familles d'orientation (k-means)" />
          <Frame src={v.contours} title="Contours" note="10 plus grands" />
          <Frame src={v.detection} title="Quadrilatère retenu" note={Object.entries(r.scores).map(([k, s]) => `${k} ${fmtPct(s, 0)}`).join(' · ') || 'aucun candidat'} />
        </div>
      </div>
      <div className="card card-pad">
        <div className="card-head">
          <div>
            <h3>Ajuster les coins</h3>
            <div className="legend-row" style={{ marginTop: 6 }}>
              <span><i className="swatch" style={{ borderColor: '#10b981' }} />Coins détectés (déplaçables)</span>
              {r.groundtruth && <span><i className="swatch dashed" style={{ borderColor: '#0a0a0a' }} />Vérité terrain</span>}
            </div>
          </div>
          <div className="row">
            <button className="btn btn-sm" onClick={reset}><IconReset width={15} height={15} />Réinitialiser</button>
            <button className="btn btn-sm btn-primary" onClick={apply}><IconWand width={15} height={15} />Redresser avec ces coins</button>
          </div>
        </div>
        <CornerEditor src={r.source} width={w} height={h} corners={edit} groundtruth={r.groundtruth} onChange={setEdit} />
      </div>
    </div>
  )
}

function Matrix({ m, digits = 4 }) {
  return (
    <div className="matrix mono">
      {m.flat().map((x, i) => <span key={i}>{Math.abs(x) < 1e-3 && x !== 0 ? x.toExponential(2) : x.toFixed(digits)}</span>)}
    </div>
  )
}

function Phase3({ r }) {
  if (!r.H) return <div className="card card-pad muted">Pas de coins : la matrice ne peut pas être calculée.</div>
  const [W, H] = r.output_size
  const dst = [[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]
  const names = ['Haut-gauche', 'Haut-droit', 'Bas-droit', 'Bas-gauche']
  return (
    <div className="grid g2">
      <div className="card card-pad">
        <div className="card-head"><h3>Matrice d'homographie H</h3><span className="badge accent">cv2.getPerspectiveTransform</span></div>
        <div className="row" style={{ justifyContent: 'center', padding: '10px 0 18px' }}><Matrix m={r.H} /></div>
        <div className="card-head" style={{ marginTop: 6 }}><h3>Même matrice par DLT (SVD, NumPy)</h3><span className="badge good"><span className="dot" />identique</span></div>
        <div className="row" style={{ justifyContent: 'center', padding: '10px 0 18px' }}><Matrix m={r.H_dlt} /></div>
        <dl className="kv">
          <dt>Écart max OpenCV / DLT</dt><dd className="mono">{r.H_max_diff.toExponential(2)}</dd>
          <dt>Erreur de reprojection des coins</dt><dd className="mono">{r.reproj_error.toExponential(2)} px</dd>
          <dt>Taille de sortie</dt><dd className="mono">{W} × {H} px</dd>
        </dl>
      </div>
      <div className="stack">
        <div className="card card-pad">
          <div className="card-head"><h3>Correspondances des 4 coins</h3></div>
          <table className="tbl">
            <thead><tr><th>Coin</th><th className="r">Photo (x, y)</th><th className="r">Page plate (u, v)</th></tr></thead>
            <tbody>
              {r.corners.map((c, i) => (
                <tr key={i}><td>{names[i]}</td><td className="r mono">{c[0].toFixed(1)}, {c[1].toFixed(1)}</td><td className="r mono">{dst[i][0]}, {dst[i][1]}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="formula">
          <b>Modèle :</b> [u·w, v·w, w]ᵀ = H · [x, y, 1]ᵀ, avec h₃₃ = 1 → 8 inconnues.<br />
          Chaque coin donne 2 équations linéaires :<br />
          <span className="mono">[-x -y -1 0 0 0 ux uy u]·h = 0</span><br />
          <span className="mono">[0 0 0 -x -y -1 vx vy v]·h = 0</span><br />
          Les 4 coins donnent le système A·h = 0 (8 × 9). h est le vecteur singulier de A associé à la plus petite valeur singulière (SVD).
          La largeur et la hauteur de sortie sont les plus grandes longueurs des côtés opposés.
        </div>
      </div>
    </div>
  )
}

function Phase4({ r, output, mode, changeMode, source }) {
  if (!r.H) return <div className="card card-pad muted">Pas de coins : placez-les dans la phase 2.</div>
  const base = (source?.name || source?.sample || 'document').split('/').pop().replace(/\.[^.]+$/, '')
  return (
    <div className="stack">
      <div className="card card-pad">
        <div className="card-head">
          <h3>Phase 4 · Document redressé</h3>
          <div className="row wrap">
            <div className="seg">
              {[['scan', 'Scan N&B'], ['color', 'Couleur'], ['none', 'Brut']].map(([k, l]) => (
                <button key={k} className={mode === k ? 'active' : ''} onClick={() => changeMode(k)}>{l}</button>
              ))}
            </div>
            <a className="btn btn-sm btn-primary" href={output} download={`${base}_redresse.jpg`} style={{ textDecoration: 'none' }}>
              <IconDownload width={15} height={15} />Télécharger
            </a>
          </div>
        </div>
        <CompareSlider before={r.visuals.detection} after={output} beforeLabel="Photo + coins" afterLabel="Redressé" />
      </div>
      {r.scan && (
        <div className="card card-pad">
          <div className="card-head">
            <h3>Comparaison avec le scan Kaggle d'origine</h3>
            <span className="badge accent num">ZNCC {r.zncc?.toFixed(3)}</span>
          </div>
          <div className="grid g2">
            <Frame src={r.visuals.warped} title="Redressé par le pipeline" note={`${r.output_size[0]} × ${r.output_size[1]} px`} />
            <Frame src={api.scan(r.scan)} title="Scan d'origine (référence)" note={r.scan} />
          </div>
        </div>
      )}
    </div>
  )
}
