import { useMemo, useRef, useState } from 'react'

/**
 * Click-to-place polygon editor, in the sketch's own (u, v) plane.
 *
 * The kernel has accepted `{kind: 'polygon', points: [[u,v], …]}` and extruded
 * it since M0; this is the missing UI. Two shapes and a number field was the
 * whole sketch workflow before it.
 *
 * The guards here mirror `sketch/profile.py`, which refuses the same cases —
 * fewer than three points, or a loop enclosing no area — because the kernel
 * without them returns an *empty solid* rather than an error, which meshes to
 * nothing and solves to a confident zero. A self-intersecting loop is worse:
 * the even-odd fill rule cancels the crossed region, so a bowtie measured
 * 0.46x its intended area while looking perfectly plausible. It is warned
 * about rather than refused, since it is legal and occasionally deliberate.
 *
 * Duplicating the checks is intentional. The Python side is the one that
 * cannot be bypassed; this one exists so the user learns before committing a
 * parameter edit rather than after a failed solve.
 */

const SIZE = 260 // px, square
const PAD = 16

export interface SketchCanvasProps {
  points: number[][]
  /** Half-width of the visible sketch area in mm; the view spans ±extent. */
  extent?: number
  onChange: (points: number[][], commit: boolean) => void
}

function polygonArea(pts: number[][]): number {
  let s = 0
  for (let i = 0; i < pts.length; i++) {
    const [x1, y1] = pts[i]
    const [x2, y2] = pts[(i + 1) % pts.length]
    s += x1 * y2 - y1 * x2
  }
  return Math.abs(s) / 2
}

function segmentsCross(p1: number[], p2: number[], p3: number[], p4: number[]): boolean {
  const orient = (a: number[], b: number[], c: number[]) =>
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
  const d1 = orient(p3, p4, p1)
  const d2 = orient(p3, p4, p2)
  const d3 = orient(p1, p2, p3)
  const d4 = orient(p1, p2, p4)
  return d1 > 0 !== d2 > 0 && d3 > 0 !== d4 > 0
}

function selfIntersects(pts: number[][]): boolean {
  const n = pts.length
  for (let i = 0; i < n; i++) {
    for (let j = i + 2; j < n; j++) {
      if (i === 0 && j === n - 1) continue // shared closing vertex
      if (segmentsCross(pts[i], pts[(i + 1) % n], pts[j], pts[(j + 1) % n])) return true
    }
  }
  return false
}

export default function SketchCanvas({ points, extent = 30, onChange }: SketchCanvasProps) {
  const svgRef = useRef<SVGSVGElement>(null)
  const [dragging, setDragging] = useState<number | null>(null)
  const [selected, setSelected] = useState<number | null>(null)

  const scale = (SIZE - 2 * PAD) / (2 * extent)
  const toPx = (uv: number[]) => [PAD + (uv[0] + extent) * scale, SIZE - PAD - (uv[1] + extent) * scale]
  const toUV = (px: number, py: number) => [
    (px - PAD) / scale - extent,
    (SIZE - PAD - py) / scale - extent,
  ]

  const eventUV = (e: React.MouseEvent): number[] | null => {
    const svg = svgRef.current
    if (!svg) return null
    const r = svg.getBoundingClientRect()
    const [u, v] = toUV(e.clientX - r.left, e.clientY - r.top)
    // snap to 0.5mm so clicked profiles are editable numbers, not 3.847221
    return [Math.round(u * 2) / 2, Math.round(v * 2) / 2]
  }

  const area = useMemo(() => (points.length >= 3 ? polygonArea(points) : 0), [points])
  const crossed = useMemo(() => (points.length >= 4 ? selfIntersects(points) : false), [points])
  const valid = points.length >= 3 && area > 1e-6

  return (
    <div className="sketch-canvas">
      <svg
        ref={svgRef}
        width={SIZE}
        height={SIZE}
        style={{ background: '#181b21', borderRadius: 4, cursor: 'crosshair', touchAction: 'none' }}
        onMouseDown={(e) => {
          if (dragging !== null) return
          const uv = eventUV(e)
          if (uv) onChange([...points, uv], true)
        }}
        onMouseMove={(e) => {
          if (dragging === null) return
          const uv = eventUV(e)
          if (!uv) return
          const next = points.map((p, i) => (i === dragging ? uv : p))
          onChange(next, false) // live, uncommitted — commit on mouse-up
        }}
        onMouseUp={() => {
          if (dragging !== null) {
            onChange(points, true)
            setDragging(null)
          }
        }}
        onMouseLeave={() => setDragging(null)}
      >
        {/* axes, so "origin" is visible rather than implied */}
        <line x1={toPx([-extent, 0])[0]} y1={toPx([0, 0])[1]} x2={toPx([extent, 0])[0]} y2={toPx([0, 0])[1]} stroke="#3a3f4a" />
        <line x1={toPx([0, 0])[0]} y1={toPx([0, -extent])[1]} x2={toPx([0, 0])[0]} y2={toPx([0, extent])[1]} stroke="#3a3f4a" />

        {points.length >= 2 && (
          <polygon
            points={points.map((p) => toPx(p).join(',')).join(' ')}
            fill={valid && !crossed ? 'rgba(127,168,201,0.25)' : 'rgba(201,143,90,0.20)'}
            stroke={valid && !crossed ? '#7fa8c9' : '#c98f5a'}
            strokeWidth={1.5}
          />
        )}

        {points.map((p, i) => {
          const [cx, cy] = toPx(p)
          return (
            <circle
              key={i}
              cx={cx}
              cy={cy}
              r={selected === i ? 6 : 4}
              fill={selected === i ? '#e8d15a' : '#7fa8c9'}
              stroke="#181b21"
              strokeWidth={1}
              style={{ cursor: 'grab' }}
              onMouseDown={(e) => {
                e.stopPropagation()
                setDragging(i)
                setSelected(i)
              }}
            />
          )
        })}
      </svg>

      <div className="sketch-canvas-controls">
        <button
          disabled={selected === null}
          onClick={() => {
            if (selected === null) return
            onChange(points.filter((_, i) => i !== selected), true)
            setSelected(null)
          }}
          title="Remove the selected point"
        >
          − Point
        </button>
        <button disabled={!points.length} onClick={() => onChange([], true)} title="Clear the loop">
          Clear
        </button>
        <span className="param-note">
          {points.length} pts{points.length >= 3 ? `, ${area.toFixed(1)} mm²` : ''}
        </span>
      </div>

      {points.length > 0 && points.length < 3 && (
        <p className="param-note warn">
          A loop needs at least 3 points. Fewer cannot enclose an area, and the kernel returns an empty
          solid rather than an error — it would mesh to nothing and solve to zero.
        </p>
      )}
      {points.length >= 3 && !valid && (
        <p className="param-note warn">
          These points enclose no area (collinear or coincident). That extrudes to an empty solid.
        </p>
      )}
      {crossed && (
        <p className="param-note warn">
          The loop crosses itself. The even-odd fill rule cancels the crossed region, so this makes a solid
          smaller than the outline suggests — a measured bowtie came out at 0.46× its intended area.
        </p>
      )}
      <p className="param-note">Click to add a point, drag to move, select and press − to remove.</p>
    </div>
  )
}
