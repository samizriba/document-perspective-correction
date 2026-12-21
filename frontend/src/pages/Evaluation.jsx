import { api, CLASS_LABELS, fmtPct } from '../api'
import { HBarChart, Histogram } from '../components/Charts'

export default function Evaluation({ evaluation, classes, onOpen }) {
  if (!evaluation) return <div className="card card-pad muted">Chargement…</div>
  if (!evaluation.available) return <div className="alert info">Pas encore de résultats : lancez <code>python scripts/evaluate.py</code>.</div>
  const e = evaluation
  const order = (classes || Object.keys(e.per_class)).filter((c) => e.per_class[c])

  return (
    <div className="stack">
      <div className="kpis">
        <Kpi label={`Précision (IoU ≥ ${e.iou_threshold})`} value={fmtPct(e.accuracy)} />
        <Kpi label="IoU moyen" value={e.mean_iou.toFixed(3)} />
        <Kpi label="Erreur médiane des coins" value={e.median_corner_error_px ?? e.mean_corner_error_px} unit="px" sub={e.median_corner_error_raw_px != null ? `sans affinage : ${e.median_corner_error_raw_px} px` : null} />
        <Kpi label="ZNCC redressé / scan" value={e.mean_zncc.toFixed(3)} sub={`coins vrais : ${e.mean_zncc_gt.toFixed(3)}`} />
        <Kpi label="Temps de détection" value={e.mean_ms} unit="ms / image" sub={e.workers ? `${e.workers} processus en parallèle` : null} />
      </div>

      <div className="grid g2">
        <div className="card card-pad">
          <div className="card-head"><h3>Précision par type de fond</h3><span className="hint">part des images avec IoU ≥ {e.iou_threshold}</span></div>
          <HBarChart
            data={order.map((c) => ({ label: CLASS_LABELS[c] || c, value: e.per_class[c].accuracy, detail: `${fmtPct(e.per_class[c].accuracy)} · IoU moyen ${e.per_class[c].mean_iou.toFixed(3)} · ${e.per_class[c].n} images` }))}
            format={(v) => `${Math.round(v * 100)} %`}
          />
          <table className="tbl" style={{ marginTop: 14 }}>
            <thead><tr><th>Fond</th><th className="r">Images</th><th className="r">Précision</th><th className="r">IoU moyen</th><th className="r">ZNCC</th></tr></thead>
            <tbody>
              {order.map((c) => (
                <tr key={c}><td>{CLASS_LABELS[c] || c}</td><td className="r">{e.per_class[c].n}</td><td className="r">{fmtPct(e.per_class[c].accuracy)}</td><td className="r">{e.per_class[c].mean_iou.toFixed(3)}</td><td className="r">{e.per_class[c].mean_zncc.toFixed(3)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="stack">
          <div className="card card-pad">
            <div className="card-head"><h3>Contour seul, Hough seul ou combiné</h3><span className="hint">précision (IoU ≥ {e.iou_threshold})</span></div>
            <HBarChart
              data={[
                { label: 'Contour seul', value: e.per_method_alone.contour },
                { label: 'Hough seul', value: e.per_method_alone.hough },
                { label: 'Combiné', value: e.per_method_alone.combine },
              ]}
              format={(v) => `${Math.round(v * 100)} %`}
            />
          </div>
          <div className="card card-pad">
            <div className="card-head"><h3>Distribution de l'IoU</h3><span className="hint">{e.n_images} images</span></div>
            <Histogram counts={e.iou_histogram.counts} edges={e.iou_histogram.edges} xLabel="IoU détection / vérité terrain" />
          </div>
        </div>
      </div>

      <div className="card card-pad">
        <div className="card-head"><h3>Cas les plus difficiles</h3><span className="hint">Cliquez pour analyser et corriger les coins dans le Studio</span></div>
        <div className="grid" style={{ gridTemplateColumns: 'repeat(5, minmax(0, 1fr))' }}>
          {e.worst.map((w) => (
            <button key={w.image} className="thumb" style={{ aspectRatio: 'auto', textAlign: 'left' }} onClick={() => onOpen(w.image)}>
              <img src={api.thumb(w.image, 200)} alt={w.image} loading="lazy" style={{ aspectRatio: '4/3' }} />
              <div style={{ padding: '8px 10px', fontSize: 12 }}>
                <div style={{ fontWeight: 600 }}>{CLASS_LABELS[w.classe] || w.classe}</div>
                <div className="faint num">IoU {w.iou.toFixed(3)} · {w.method}</div>
              </div>
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}

function Kpi({ label, value, unit, sub }) {
  return (
    <div className="kpi">
      <div className="kpi-label">{label}</div>
      <div className="kpi-value">{value}{unit && <small>{unit}</small>}</div>
      {sub && <div className="faint num" style={{ fontSize: 11.5 }}>{sub}</div>}
    </div>
  )
}
