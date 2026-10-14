import { useDocStore } from '../store'
import { legendScale } from '../tierDiff'

// Endpoints of the backend's log-normalized stiffness scale, which spans the
// preset library from the softest elastomer to the stiffest metal. A ramp
// without labeled ends is just decoration — these make it readable.
const SOFT_END = '69 kPa'
const RIGID_END = '69 GPa'

export default function StiffnessLegend() {
  const viewMode = useDocStore((s) => s.viewMode)
  const hasStiffness = useDocStore((s) => !!s.mesh?.stiffness)
  const solve = useDocStore((s) => s.solve)
  const baselineSolve = useDocStore((s) => s.baselineSolve)
  const showSolved = useDocStore((s) => s.showSolved)
  const comparison = useDocStore((s) => s.comparison)
  const animation = useDocStore((s) => s.animation)

  // A comparison's whole claim is that one scale spans every part on screen,
  // so the legend has to say what that scale is in millimetres. Without the
  // endpoint the picture is just three differently-coloured shapes.
  if (comparison) {
    return (
      <div className="legend">
        <span className="legend-title">displacement, shared scale</span>
        <span className="legend-end">0</span>
        <span className="legend-ramp legend-ramp-deformation" />
        <span className="legend-end">{comparison.peakDisplacement.toFixed(2)} mm</span>
      </div>
    )
  }

  // Scene draws animation before either retained solve, regardless of
  // showSolved. Its colours use one peak across its own frames.
  if (animation) {
    return (
      <div className="legend">
        <span className="legend-title">displacement, animation scale</span>
        <span className="legend-end">0</span>
        <span className="legend-ramp legend-ramp-deformation" />
        <span className="legend-end">{animation.peakDisplacement.toFixed(2)} mm</span>
      </div>
    )
  }

  // The solved view carries its own coloring, so its legend takes priority —
  // showing the stiffness scale next to deformation colors would mislabel
  // what the viewport is actually displaying.
  //
  // Which peak to name is `legendScale`'s call, not this component's, and for
  // a reason worth stating: when a retained tier is drawn beside the current
  // one the viewport colours EVERY vertex against the larger of the two peaks,
  // so printing `solve.maxDisplacement` here labelled the top of the ramp with
  // the smaller number whenever the retained tier was the larger — 4.82 mm
  // against the 11.40 mm the top colour meant, a 2.365x under-read, and
  // silent in the other ordering because then the two numbers coincide.
  if (solve && showSolved) {
    const scale = legendScale(baselineSolve, solve)
    return (
      <div className="legend">
        <span className="legend-title">
          {scale.shared ? 'displacement, shared scale' : 'displacement'}
        </span>
        <span className="legend-end">0</span>
        <span className="legend-ramp legend-ramp-deformation" />
        <span className="legend-end">{scale.peak.toFixed(2)} mm</span>
      </div>
    )
  }

  if (viewMode !== 'stiffness') return null

  if (!hasStiffness) {
    return <div className="legend legend-empty">no material authored — add a Material or Gradient feature</div>
  }

  return (
    <div className="legend">
      <span className="legend-title">Young's modulus (log)</span>
      <span className="legend-end">{SOFT_END}</span>
      <span className="legend-ramp" />
      <span className="legend-end">{RIGID_END}</span>
    </div>
  )
}
