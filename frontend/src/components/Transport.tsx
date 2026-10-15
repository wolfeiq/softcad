import { useDocStore } from '../store'
import MeshScopeNotice from './MeshScopeNotice'

function ResultNotes({ notes }: { notes: string[] }) {
  return <details className="transport-notes">
    <summary>Result notes</summary>
    <div className="transport-notes-body">
      {notes.map((note, index) => <p key={index}>{note}</p>)}
    </div>
  </details>
}

/** Playback transport for a computed animation: play/pause, scrub, and the
 *  label of the frame on screen. Hidden entirely when there is nothing to
 *  play, so the viewport is not cluttered by dead controls. */
export default function Transport() {
  const animating = useDocStore((s) => s.animating)
  const progress = useDocStore((s) => s.animationProgress)
  const animation = useDocStore((s) => s.animation)
  const frameIndex = useDocStore((s) => s.frameIndex)
  const playing = useDocStore((s) => s.playing)
  const setFrame = useDocStore((s) => s.setFrame)
  const setPlaying = useDocStore((s) => s.setPlaying)
  const clearAnimation = useDocStore((s) => s.clearAnimation)
  const comparison = useDocStore((s) => s.comparison)
  const clearComparison = useDocStore((s) => s.clearComparison)

  // While computing, occupy the same spot the finished transport will: a
  // solve that takes minutes with nothing on screen is indistinguishable from
  // one that has failed.
  if (animating) {
    const pct = progress && progress.total ? (progress.done / progress.total) * 100 : 0
    return (
      <div className="transport transport-busy">
        <span className="transport-spinner" aria-hidden="true" />
        <span className="transport-progress">
          <span className="transport-progress-fill" style={{ width: `${pct}%` }} />
        </span>
        <span className="transport-readout">
          <span className="transport-label">solving frames</span>
          <span className="transport-value">
            {progress ? `${progress.done} / ${progress.total}` : '…'}
          </span>
        </span>
      </div>
    )
  }

  if (comparison) {
    const frames = comparison.materials[0]?.frames.length ?? 0
    const last = Math.max(frames - 1, 0)
    const index = Math.min(frameIndex, last)
    const label = comparison.labels[index] ?? ''
    // softest first, matching the left-to-right order in the viewport
    const ordered = [...comparison.materials].sort((a, b) => a.youngsModulus - b.youngsModulus)
    const softest = ordered[0]
    const frameSolves = ordered.map(material => material.frameSolves?.[index])
    const steps = frameSolves.map(frame => frame ? `${frame.steps}/${frame.maxSteps}` : '?').join(' / ')
    const unfinished = ordered.reduce((count, material) => count + (material.frameSolves?.filter(frame => !frame.converged).length ?? 0), 0)

    return (
      <div className="transport">
        <button
          className="transport-play"
          onClick={() => setPlaying(!playing)}
          title={playing ? 'Pause' : 'Play'}
        >
          {playing ? '❚❚' : '▶'}
        </button>

        <input
          className="transport-scrub"
          type="range"
          min={0}
          max={last}
          step={1}
          value={index}
          onChange={(e) => {
            setPlaying(false)
            setFrame(parseInt(e.target.value, 10))
          }}
          aria-label="Comparison frame"
        />

        <span className="transport-readout">
          <span className="transport-label">{label} · {steps} steps</span>
          <span className="transport-value">
            {ordered.map((m) => m.peak.toFixed(1)).join(' / ')} mm
          </span>
        </span>

        {/* A failed fit, unfinished frame or missing check can all prevent
            qualification. The server's notes explain which, without inventing
            a fit failure from a boolean. Notes always have a visible cue. */}
        <span
          className={comparison.certifiable && comparison.notes.length === 0 ? 'transport-mode' : 'transport-mode warn'}
          title={
            comparison.notes.join(' ') ||
            (comparison.certifiable
              ? 'Every part is drawn on one shared deflection scale. Numerical rest is not an accuracy check.'
              : 'Complete convergence and material qualification are unavailable.')
          }
        >
          {!comparison.certifiable
            ? unfinished ? `not certifiable — ${unfinished} unfinished frames` : 'not certifiable — see notes'
            : softest
              ? `${softest.name} softest${comparison.notes.length ? ' — see notes' : ''}`
              : 'comparison'}
        </span>

        <ResultNotes notes={comparison.notes.length ? comparison.notes : [
          comparison.certifiable
            ? 'All frames reached numerical rest. This does not establish physical accuracy.'
            : 'Complete convergence and material qualification are unavailable. Do not use this animation as a material ranking.',
        ]} />

        <button className="transport-close" onClick={clearComparison} title="Close comparison">
          ✕
        </button>
        <MeshScopeNotice diagnostics={comparison.meshDiagnostics} label="Comparison mesh" />
      </div>
    )
  }

  if (!animation) return null

  const last = animation.frames.length - 1
  const index = Math.min(frameIndex, last)
  const label = animation.labels[index] ?? ''
  const current = animation.displacement[index]
  const frameSolve = animation.frameSolves?.[index]
  // stored normalized against the whole animation's peak, so scale back up
  const currentMm = current ? Math.max(...current) * animation.peakDisplacement : 0

  return (
    <div className="transport">
      <button
        className="transport-play"
        onClick={() => setPlaying(!playing)}
        title={playing ? 'Pause' : 'Play'}
      >
        {playing ? '❚❚' : '▶'}
      </button>

      <input
        className="transport-scrub"
        type="range"
        min={0}
        max={last}
        step={1}
        value={index}
        onChange={(e) => {
          setPlaying(false)
          setFrame(parseInt(e.target.value, 10))
        }}
        aria-label="Animation frame"
      />

      <span className="transport-readout">
        <span className="transport-label">
          {label}{animation.mode === 'ramp' ? ` · ${frameSolve ? `${frameSolve.steps}/${frameSolve.maxSteps}` : '?'} steps` : ''}
        </span>

        <span className="transport-value">{currentMm.toFixed(1)} mm</span>
      </span>

      {/* Reaching numerical rest at all ramp frames is checked explicitly.
          Dynamic frames have no quasi-static convergence promise. */}
      <span
        className={animation.mode === 'ramp' && animation.converged === true && animation.notes.length === 0 ? 'transport-mode' : 'transport-mode warn'}
        title={animation.notes.join(' ') || 'Numerical rest does not establish physical accuracy; missing checks are not a pass.'}
      >
        {animation.mode === 'ramp'
          ? animation.converged === true
            ? 'quasi-static — numerical rest reached'
            : animation.converged === false ? 'quasi-static — unfinished frames' : 'quasi-static — rest unchecked'
          : 'dynamic — timing not physical'}
      </span>

      <ResultNotes notes={animation.notes.length ? animation.notes : [
        'Numerical rest does not establish physical accuracy; missing checks are not a pass.',
      ]} />

      <button className="transport-close" onClick={clearAnimation} title="Close animation">
        ✕
      </button>
      <MeshScopeNotice diagnostics={animation.meshDiagnostics} label="Playback mesh" />
    </div>
  )
}
