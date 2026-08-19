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

      <span className="transport-mode">
        {animation.mode === 'ramp' ? 'quasi-static' : 'dynamic'}
      </span>

      <button className="transport-close" onClick={clearAnimation} title="Close animation">
        ✕
      </button>
    </div>
  )
}
