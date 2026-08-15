import { useState, useEffect } from 'react'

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

  return (
    <label className="slider-row">
      <span className="slider-label">{label}</span>
      <input
        type="range"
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
      />
      <input
        type="number"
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
