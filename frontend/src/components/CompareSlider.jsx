import { useRef, useState } from 'react'
import { IconArrows } from './Icons'

/** Avant / après : on fait glisser la poignée pour révéler l'image redressée. */
export default function CompareSlider({ before, after, height = 560, beforeLabel = 'Photo', afterLabel = 'Redressé' }) {
  const ref = useRef(null)
  const [pos, setPos] = useState(50)
  const [down, setDown] = useState(false)

  const update = (e) => {
    const rect = ref.current.getBoundingClientRect()
    setPos(Math.min(100, Math.max(0, ((e.clientX - rect.left) / rect.width) * 100)))
  }

  return (
    <div
      ref={ref}
      className="compare"
      style={{ height }}
      onPointerDown={(e) => { setDown(true); e.currentTarget.setPointerCapture(e.pointerId); update(e) }}
      onPointerMove={(e) => down && update(e)}
      onPointerUp={() => setDown(false)}
      role="slider"
      aria-label="Comparaison avant / après"
      aria-valuenow={Math.round(pos)}
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.key === 'ArrowLeft') setPos((p) => Math.max(0, p - 5))
        if (e.key === 'ArrowRight') setPos((p) => Math.min(100, p + 5))
      }}
    >
      <div className="compare-layer" style={{ padding: 16 }}><img src={before} alt={beforeLabel} draggable={false} /></div>
      <div className="compare-layer" style={{ padding: 16, clipPath: `inset(0 0 0 ${pos}%)`, background: '#0a0a0a' }}>
        <img src={after} alt={afterLabel} draggable={false} />
      </div>
      <span className="compare-tag" style={{ left: 12 }}>{beforeLabel}</span>
      <span className="compare-tag" style={{ right: 12 }}>{afterLabel}</span>
      <div className="compare-handle" style={{ left: `${pos}%` }}>
        <div className="compare-knob"><IconArrows /></div>
      </div>
    </div>
  )
}
