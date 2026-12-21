import { useEffect, useState } from 'react'
import { api } from './api'
import { IconBook, IconChart, IconDatabase, IconScan, IconWand } from './components/Icons'
import Studio from './pages/Studio'
import Dataset from './pages/Dataset'
import Evaluation from './pages/Evaluation'
import Method from './pages/Method'

const PAGES = [
  { id: 'studio', label: 'Studio', icon: IconWand, eyebrow: 'Sujet 11 · Vision par ordinateur', title: 'Correction de perspective', desc: 'Détection des 4 coins du document, calcul de la matrice de perspective et redressement à plat.' },
  { id: 'dataset', label: 'Base de données', icon: IconDatabase, eyebrow: 'Données', title: 'Base de données', desc: 'Pages scannées Kaggle, posées en perspective sur 5 types de fond, avec vérité terrain exacte.' },
  { id: 'evaluation', label: 'Évaluation', icon: IconChart, eyebrow: 'Résultats', title: 'Évaluation du pipeline', desc: 'Précision de la détection des coins (IoU) et qualité du redressement (ZNCC) sur toute la base.' },
  { id: 'method', label: 'Méthode', icon: IconBook, eyebrow: 'Les 4 phases', title: 'Méthode', desc: 'Prétraitement, extraction de caractéristiques, matrice de perspective, redressement.' },
]

export default function App() {
  const [page, setPage] = useState('studio')
  const [dataset, setDataset] = useState(null)
  const [evaluation, setEvaluation] = useState(null)
  const [pending, setPending] = useState(null)
  const [apiError, setApiError] = useState(null)

  useEffect(() => {
    api.dataset().then(setDataset).catch((e) => setApiError(e.message))
    api.evaluation().then(setEvaluation).catch(() => setEvaluation({ available: false }))
  }, [])

  const openInStudio = (sample) => { setPending(sample); setPage('studio') }
  const current = PAGES.find((p) => p.id === page)

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-logo"><IconScan width={20} height={20} style={{ color: '#fff' }} /></div>
          <div>
            <div className="brand-name">Rectify</div>
            <div className="brand-sub">Document Perspective Correction</div>
          </div>
        </div>
        <nav className="nav">
          <div className="nav-label">Navigation</div>
          {PAGES.map(({ id, label, icon: Icon }) => (
            <button key={id} className={page === id ? 'active' : ''} onClick={() => setPage(id)}>
              <Icon />{label}
            </button>
          ))}
        </nav>
        <div className="sidebar-foot">
          <strong>OpenCV · FastAPI · React</strong>
          Canny → Hough / contour → H → warpPerspective
        </div>
      </aside>

      <main className="main">
        <header className="page-head">
          <div>
            <div className="eyebrow">{current.eyebrow}</div>
            <h1>{current.title}</h1>
            <p>{current.desc}</p>
          </div>
        </header>
        {apiError && <div className="alert" style={{ marginBottom: 18 }}>API injoignable ({apiError}). Lancez <code>python backend/app.py</code>.</div>}
        {page === 'studio' && <Studio dataset={dataset} initialSample={pending} onSampleConsumed={() => setPending(null)} />}
        {page === 'dataset' && <Dataset dataset={dataset} onOpen={openInStudio} />}
        {page === 'evaluation' && <Evaluation evaluation={evaluation} classes={dataset?.classes} onOpen={openInStudio} />}
        {page === 'method' && <Method />}
      </main>
    </div>
  )
}
