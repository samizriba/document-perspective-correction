import { useRef, useState } from 'react'

const NAMES = ['HG', 'HD', 'BD', 'BG']

/** Image + quadrilatère dont on peut déplacer les 4 coins à la souris (coordonnées image). */
export default function CornerEditor({ src, width, height, corners, groundtruth, onChange }) {
  const svgRef = useRef(null)
  const [drag, setDrag] = useState(null)
  const r = Math.max(width, height) * 0.011

  const toImage = (e) => {
    const svg = svgRef.current
    const pt = svg.createSVGPoint()
    pt.x = e.clientX
    pt.y = e.clientY
    const p = pt.matrixTransform(svg.getScreenCTM().inverse())
    return [Math.min(width, Math.max(0, p.x)), Math.min(height, Math.max(0, p.y))]
  }

  const onMove = (e) => {
    if (drag == null) return
    const next = corners.map((c, i) => (i === drag ? toImage(e) : c))
    onChange(next)
  }

  const poly = (pts) => pts.map((p) => p.join(',')).join(' ')

  return (
    <div className="editor">
      <img src={src} alt="Image source" />
      <svg
        ref={svgRef}
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="none"
        onPointerMove={onMove}
        onPointerUp={() => setDrag(null)}
        onPointerLeave={() => setDrag(null)}
      >
        {groundtruth && (
          <polygon points={poly(groundtruth)} fill="none" stroke="#ffffff" strokeWidth={r * 0.28} strokeDasharray={`${r} ${r * 0.7}`} />
        )}
        {corners && (
          <>
            <polygon points={poly(corners)} fill="rgba(16,185,129,0.18)" stroke="#10b981" strokeWidth={r * 0.32} strokeLinejoin="round" />
            {corners.map(([x, y], i) => (
              <g key={i} className="handle" onPointerDown={(e) => { e.currentTarget.setPointerCapture?.(e.pointerId); setDrag(i) }}>
                <circle cx={x} cy={y} r={r * 2.4} fill="transparent" />
                <circle cx={x} cy={y} r={r} fill="#fff" stroke="#10b981" strokeWidth={r * 0.35} />
                <text x={x} y={y - r * 1.8} textAnchor="middle" fontSize={r * 1.5} fontWeight="700" fill="#fff" stroke="#0a0a0a" strokeWidth={r * 0.35} paintOrder="stroke">
                  {NAMES[i]}
                </text>
              </g>
            ))}
          </>
        )}
      </svg>
    </div>
  )
}
