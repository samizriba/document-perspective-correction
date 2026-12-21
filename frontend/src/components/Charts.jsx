import { useState } from 'react'

/** Barres horizontales, une seule série (une couleur), valeurs étiquetées en bout de barre. */
export function HBarChart({ data, max = 1, format = (v) => v, reference, referenceLabel, width = 560 }) {
  const [hover, setHover] = useState(null)
  const labelW = 120
  const valueW = 64
  const rowH = 34
  const barH = 16
  const plotW = width - labelW - valueW
  const h = data.length * rowH + 24
  const x = (v) => labelW + (Math.max(0, v) / max) * plotW
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => t * max)

  return (
    <div className="chart">
      <svg width="100%" viewBox={`0 0 ${width} ${h}`} role="img">
        {ticks.map((t) => (
          <g key={t}>
            <line className="grid-line" x1={x(t)} x2={x(t)} y1={0} y2={h - 20} />
            <text className="axis-label" x={x(t)} y={h - 4} textAnchor="middle">{format(t)}</text>
          </g>
        ))}
        {data.map((d, i) => {
          const y = i * rowH + (rowH - barH) / 2
          const w = Math.max(4, x(d.value) - labelW)
          return (
            <g
              key={d.label}
              onMouseEnter={() => setHover({ ...d, cx: ((labelW + w / 2) / width) * 100, cy: y })}
              onMouseLeave={() => setHover(null)}
            >
              <rect x={0} y={i * rowH} width={width} height={rowH} fill="transparent" />
              <text className="cat-label" x={labelW - 12} y={y + barH / 2 + 4} textAnchor="end">{d.label}</text>
              <path
                className={`bar ${hover && hover.label !== d.label ? 'dim' : ''}`}
                d={`M${labelW},${y} h${w - 4} a4,4 0 0 1 4,4 v${barH - 8} a4,4 0 0 1 -4,4 h${-(w - 4)} z`}
              />
              <text className="value-label" x={labelW + w + 8} y={y + barH / 2 + 4}>{format(d.value)}</text>
            </g>
          )
        })}
        {reference != null && (
          <g>
            <line className="ref-line" x1={x(reference)} x2={x(reference)} y1={0} y2={h - 20} />
            {referenceLabel && <text className="axis-label" x={x(reference) + 4} y={10}>{referenceLabel}</text>}
          </g>
        )}
      </svg>
      {hover && (
        <div className="tooltip" style={{ left: `${hover.cx}%`, top: `${(hover.cy / h) * 100}%` }}>
          <b>{hover.label}</b>
          <span>{hover.detail || format(hover.value)}</span>
        </div>
      )}
    </div>
  )
}

/** Histogramme vertical (une série) avec info-bulle par barre. */
export function Histogram({ counts, edges, width = 560, height = 220, xLabel }) {
  const [hover, setHover] = useState(null)
  const pad = { l: 36, r: 8, t: 10, b: 34 }
  const plotW = width - pad.l - pad.r
  const plotH = height - pad.t - pad.b
  const maxC = Math.max(1, ...counts)
  const nice = Math.ceil(maxC / 50) * 50 || 1
  const bw = plotW / counts.length
  const y = (c) => pad.t + plotH - (c / nice) * plotH
  const yt = [0, nice / 2, nice]

  return (
    <div className="chart">
      <svg width="100%" viewBox={`0 0 ${width} ${height}`} role="img">
        {yt.map((t) => (
          <g key={t}>
            <line className="grid-line" x1={pad.l} x2={width - pad.r} y1={y(t)} y2={y(t)} />
            <text className="axis-label" x={pad.l - 8} y={y(t) + 4} textAnchor="end">{t}</text>
          </g>
        ))}
        {counts.map((c, i) => {
          const x0 = pad.l + i * bw + 1
          const top = y(c)
          const hh = pad.t + plotH - top
          return (
            <g key={i} onMouseEnter={() => setHover({ i, c, cx: ((x0 + bw / 2) / width) * 100, cy: top })} onMouseLeave={() => setHover(null)}>
              <rect x={x0} y={pad.t} width={bw - 2} height={plotH} fill="transparent" />
              {c > 0 && (
                <path
                  className={`bar ${hover && hover.i !== i ? 'dim' : ''}`}
                  d={hh > 4
                    ? `M${x0},${top + 4} a4,4 0 0 1 4,-4 h${bw - 10} a4,4 0 0 1 4,4 v${hh - 4} h${-(bw - 2)} z`
                    : `M${x0},${top} h${bw - 2} v${hh} h${-(bw - 2)} z`}
                />
              )}
            </g>
          )
        })}
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <text key={t} className="axis-label" x={pad.l + t * plotW} y={height - 14} textAnchor="middle">{t.toFixed(2)}</text>
        ))}
        {xLabel && <text className="axis-label" x={pad.l + plotW / 2} y={height} textAnchor="middle">{xLabel}</text>}
      </svg>
      {hover && (
        <div className="tooltip" style={{ left: `${hover.cx}%`, top: `${(hover.cy / height) * 100}%` }}>
          <b>IoU {edges[hover.i].toFixed(2)} – {edges[hover.i + 1].toFixed(2)}</b>
          <span>{hover.c} image{hover.c > 1 ? 's' : ''}</span>
        </div>
      )}
    </div>
  )
}
