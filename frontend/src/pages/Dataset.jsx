import { api, CLASS_LABELS } from '../api'

const DESC = {
  bois: 'Veines de bois, contraste moyen',
  bureau_sombre: 'Fond sombre, fort contraste',
  tissu: 'Texture tissée colorée',
  bureau_clair: 'Fond clair, peu de contraste',
  encombre: 'Objets et lignes parasites',
}

export default function Dataset({ dataset, onOpen }) {
  if (!dataset) return <div className="card card-pad muted">Chargement…</div>
  if (!dataset.total) return <div className="alert">Base absente : lancez <code>python scripts/prepare_dataset.py</code>.</div>
  const byClass = (c) => dataset.samples.filter((s) => s.classe === c).slice(0, 6)

  return (
    <div className="stack">
      <div className="grid g4">
        <Stat label="Scans Kaggle (pages à plat)" value={dataset.n_scans} />
        <Stat label="Photos en perspective" value={dataset.total} />
        <Stat label="Classes (types de fond)" value={dataset.classes.length} />
        <Stat label="Portrait / paysage" value={`${dataset.orientation.portrait || 0} / ${dataset.orientation.paysage || 0}`} />
      </div>

      <div className="card card-pad">
        <div className="card-head">
          <h3>Origine des données</h3>
          <span className="badge accent">Kaggle · licence MIT</span>
        </div>
        <p className="muted" style={{ fontSize: 14 }}>
          <b style={{ color: 'var(--text)' }}>Scanned Document: Table Dataset</b> (jayasooryantm/table-extraction) : 509 pages d'articles
          scientifiques scannées à plat, avec texte, tableaux et formules. Aucune carte d'identité ni image hors document.
          Les scans n'ont pas de distorsion : chaque page est donc posée en perspective sur un fond (rotation ±25°,
          inclinaison de la caméra, ombre portée, éclairage non uniforme, bruit, flou, JPEG).
          Les 4 coins sont connus exactement, et le scan d'origine sert de référence pour juger le redressement.
        </p>
      </div>

      <div className="card card-pad">
        <div className="card-head">
          <h3>Échantillons par classe</h3>
          <span className="hint">Cliquez une image pour l'ouvrir dans le Studio</span>
        </div>
        {dataset.classes.map((c) => (
          <div className="class-row" key={c}>
            <div className="class-name">
              {CLASS_LABELS[c] || c}
              <small>{dataset.per_class[c]} images · {DESC[c]}</small>
            </div>
            {byClass(c).map((s) => (
              <button key={s.image} className="thumb" onClick={() => onOpen(s.image)} title={s.scan}>
                <img src={api.thumb(s.image, 180)} alt={s.scan} loading="lazy" />
              </button>
            ))}
          </div>
        ))}
      </div>
    </div>
  )
}

function Stat({ label, value }) {
  return (
    <div className="kpi" style={{ padding: '18px 20px' }}>
      <div className="kpi-label">{label}</div>
      <div className="kpi-value" style={{ fontSize: 28 }}>{value}</div>
    </div>
  )
}
