import { useDocStore } from '../store'

/** Playback transport for a computed animation: play/pause, scrub, and the
 *  label of the frame on screen. Hidden entirely when there is nothing to
 *  play, so the viewport is not cluttered by dead controls. */
export default function Transport() {
  const animation = useDocStore((s) => s.animation)
  const frameIndex = useDocStore((s) => s.frameIndex)
  const playing = useDocStore((s) => s.playing)
  const setFrame = useDocStore((s) => s.setFrame)
  const setPlaying = useDocStore((s) => s.setPlaying)
  const clearAnimation = useDocStore((s) => s.clearAnimation)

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
