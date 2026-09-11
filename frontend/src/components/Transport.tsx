import { useDocStore } from '../store'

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
          <span className="transport-label">{label}</span>
          <span className="transport-value">
            {ordered.map((m) => m.peak.toFixed(1)).join(' / ')} mm
          </span>
        </span>

        {/* The comparison's caveats end here, and until this commit they ended
            nowhere: the server sent them and neither the message type nor the
            store branch had a field to receive them. Two things can be wrong
            with a comparison and they read differently on screen — a law that
            failed its own fit checks makes the ranking itself uncertifiable
            and says so in place of the softest-material readout, while a
            solver warning qualifies a result that still stands and rides in
            the tooltip. Same rule as the animation chip beside it: a warning
            that reaches no user is not a warning. */}
        <span
          className={comparison.certifiable ? 'transport-mode' : 'transport-mode warn'}
          title={
            comparison.notes.join(' ') ||
            'Every part is drawn on one shared deflection scale'
          }
        >
          {!comparison.certifiable
            ? 'not certifiable — untrusted fit'
            : softest
              ? `${softest.name} softest`
              : 'comparison'}
        </span>

        <button className="transport-close" onClick={clearComparison} title="Close comparison">
          ✕
        </button>
      </div>
    )
  }

  if (!animation) return null

  const last = animation.frames.length - 1
  const index = Math.min(frameIndex, last)
  const label = animation.labels[index] ?? ''
  const current = animation.displacement[index]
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
        <span className="transport-label">{label}</span>
        <span className="transport-value">{currentMm.toFixed(1)} mm</span>
      </span>

      {/* `ramp` frames are true static solutions, so the mode chip is just a
          label. `dynamic` frames are not, and its per-frame millisecond figure
          is the most quotable number on this bar — the timing comes from the
          solver's damping constant, and no viscoelastic model exists in the
          tool, so nothing about that clock is the material's. The chip carries
          that rather than leaving it in a docstring the browser never shows. */}
      <span
        className={animation.mode === 'ramp' ? 'transport-mode' : 'transport-mode warn'}
        title={animation.notes.join(' ') || 'Every frame is a true static solution.'}
      >
        {animation.mode === 'ramp' ? 'quasi-static' : 'dynamic — timing not physical'}
      </span>

      <button className="transport-close" onClick={clearAnimation} title="Close animation">
        ✕
      </button>
    </div>
  )
}
