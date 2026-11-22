import { useState, useEffect, type CSSProperties } from 'react'

interface SliderProps {
  label: string
  value: number
  min: number
  max: number
  step?: number
  onChange: (value: number, commit: boolean) => void
}

export default function Slider({ label, value, min, max, step = 0.1, onChange }: SliderProps) {
  const [local, setLocal] = useState(value)

  useEffect(() => setLocal(value), [value])
  const progress = max > min ? Math.min(100, Math.max(0, (local - min) / (max - min) * 100)) : 0

  return (
    <label className="slider-row">
      <span className="slider-label">{label}</span>
      <span className="slider-track" style={{ '--slider-progress': `${progress}%` } as CSSProperties}>
      <span className="slider-rail" aria-hidden="true"><span className="slider-fill" /></span>
      <input
        type="range"
        aria-label={label}
        min={min}
        max={max}
        step={step}
        value={local}
        onChange={(e) => {
          const v = parseFloat(e.target.value)
          setLocal(v)
          onChange(v, false)
        }}
        onPointerUp={(e) => onChange(parseFloat((e.target as HTMLInputElement).value), true)}
        onKeyUp={(e) => {
          if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End', 'PageUp', 'PageDown'].includes(e.key)) {
            onChange(parseFloat(e.currentTarget.value), true)
          }
        }}
      />
      </span>
      <input
        type="number"
        aria-label={`${label} value`}
        className="slider-number"
        min={min}
        max={max}
        step={step}
        value={local}
        onChange={(e) => {
          const v = parseFloat(e.target.value)
          if (Number.isNaN(v)) return
          setLocal(v)
          onChange(v, true)
        }}
      />
    </label>
  )
}
