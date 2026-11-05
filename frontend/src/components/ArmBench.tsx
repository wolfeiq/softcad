import { useEffect, useRef, useState } from 'react'
import { projectBusy, useDocStore, type HttpJob } from '../store'
import { downloadProjectBlob, projectResponse } from '../projectRequests'

export default function ArmBench() {
  const ready = useDocStore(s => s.status === 'connected' && !!s.revisionId && !s.pendingEdits && !projectBusy(s))
  const revision = useDocStore(s => s.revisionId)
  const prediction = useDocStore(s => s.solve?.revisionId === s.revisionId ? s.solve?.armPrediction : null)
  const active = useRef<HttpJob | null>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    setError('')
    return () => { active.current?.cancel(); active.current = null }
  }, [revision])
  async function download() {
    let job: HttpJob | null = null
    try {
      job = useDocStore.getState().beginHttpJob('export_arm_bench')
      active.current = job; setError('')
      await downloadProjectBlob(job, await projectResponse(job, 'arm-bench.zip'), `${job.projectId}-arm-bench.zip`)
    } catch (cause) {
      if (!job || job.isCurrent()) setError(cause instanceof Error ? cause.message : String(cause))
    } finally {
      if (active.current === job) active.current = null
      job?.finish()
    }
  }
  const tip = prediction?.tip
  return <section aria-label="Arm tip and bench comparison">
    <h3>Compare with a specimen</h3>
    {tip?.status === 'computed' && prediction ? <p>Predicted tip (X, Y, Z): <strong>{tip.predicted_mm.map(x => x.toFixed(2)).join(', ')} mm</strong><br />
      {prediction.quality} · {prediction.converged ? 'solver converged' : 'not converged'} · uncalibrated. {tip.basis}</p>
      : <p>{tip?.status === 'unavailable' ? tip.reason : 'Run a structural solve to include a predicted tip position. You can prepare a bench packet before solving.'}</p>}
    <button disabled={!ready} onClick={download}>Download specimen protocol &amp; bench packet</button>
    <p className="param-note">Includes the design revision, load case, any current prediction, an unfilled test plan and blank specimen and measurement sheets.</p>
    {error && <p role="alert" className="param-note warn">{error}</p>}
  </section>
}
