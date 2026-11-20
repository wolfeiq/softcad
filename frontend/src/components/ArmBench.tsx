import { useEffect, useRef, useState } from 'react'
import { projectBusy, useDocStore, type HttpJob } from '../store'
import { downloadProjectBlob, projectResponse } from '../projectRequests'
import ArmExperiment from './ArmExperiment'

export default function ArmBench({ guided=false }: {guided?: boolean}) {
  const ready = useDocStore(s => s.status === 'connected' && !!s.revisionId && !s.pendingEdits && !projectBusy(s))
  const revision = useDocStore(s => s.revisionId)
  const prediction = useDocStore(s => s.solve?.revisionId === s.revisionId ? s.solve?.armPrediction : null)
  const active = useRef<HttpJob | null>(null)
  const [error, setError] = useState('')
  const setup = useDocStore(s => s.rootId ? s.nodes[s.rootId] : undefined)
  const settings = setup?.params.tooling as {port_radius_mm:number; radial_clearance_mm:number} | undefined
  const savedPort = settings?.port_radius_mm ?? 1
  const savedClearance = settings?.radial_clearance_mm ?? .2
  const [port, setPort] = useState(String(savedPort))
  const [clearance, setClearance] = useState(String(savedClearance))
  const changed = Number(port)!==savedPort || Number(clearance)!==savedClearance
  useEffect(()=>{ setPort(String(savedPort)); setClearance(String(savedClearance)) },[revision,savedPort,savedClearance])
  useEffect(() => {
    setError('')
    return () => { active.current?.cancel(); active.current = null }
  }, [revision])
  async function download(tooling = false) {
    let job: HttpJob | null = null
    try {
      const operation = tooling ? 'arm-tooling.zip' : 'arm-bench.zip'
      job = useDocStore.getState().beginHttpJob(tooling ? 'export_arm_tooling' : 'export_arm_bench')
      active.current = job; setError('')
      await downloadProjectBlob(job, await projectResponse(job, operation, tooling ? {} : undefined), `${job.projectId}-${operation}`)
    } catch (cause) {
      if (!job || job.isCurrent()) setError(cause instanceof Error ? cause.message : String(cause))
    } finally {
      if (active.current === job) active.current = null
      job?.finish()
    }
  }
  const tip = prediction?.tip
  return <section aria-label="Arm tip and bench comparison">
    <details open={guided || undefined}><summary>Molds, cores &amp; fixture</summary>
      <p>Cast an unreinforced body on three removable cores and bond a separately cast inlet cap. Check fit and sealing on your process.</p>
      <label>Inlet bore radius (mm) <input type="number" min=".25" step=".05" value={port} onChange={e => setPort(e.target.value)} /></label>
      <label>Radial key clearance (mm) <input type="number" min=".05" max="1" step=".05" value={clearance} onChange={e => setClearance(e.target.value)} /></label>
      {changed && <button disabled={!ready || setup?.type!=='ArmSetup' || !(Number(port)>=.25 && Number(clearance)>=.05 && Number(clearance)<=1)}
        onClick={()=>setup && useDocStore.getState().setParam(setup.id,'tooling',{port_radius_mm:Number(port),radial_clearance_mm:Number(clearance)},true)}>Save tooling dimensions</button>}
      <button className={guided ? 'product-primary' : undefined} disabled={!ready || changed} onClick={() => download(true)}>Download mold, cores and fixture</button>
    </details>
    <h3>Prepare the bench test</h3>
    {tip?.status === 'computed' && prediction ? <p>Predicted tip (X, Y, Z): <strong>{tip.predicted_mm.map(x => x.toFixed(2)).join(', ')} mm</strong><br />
      {prediction.quality} · {prediction.converged ? 'solver converged' : 'not converged'} · uncalibrated. {tip.basis}</p>
      : <p>{tip?.status === 'unavailable' ? tip.reason : 'Run a structural solve to include a predicted tip position. You can prepare a bench packet before solving.'}</p>}
    <button disabled={!ready} onClick={() => download()}>Download specimen protocol &amp; bench packet</button>
    <p className="param-note">Includes the design revision, load case, any current prediction, an unfilled test plan and blank specimen and measurement sheets.</p>
    {error && <p role="alert" className="param-note warn">{error}</p>}
    {!guided && <ArmExperiment />}
  </section>
}
