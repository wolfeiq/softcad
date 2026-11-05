import { useEffect, useRef, useState } from 'react'
import { downloadProjectBlob, projectResponse } from '../projectRequests'
import { projectBusy, useDocStore, type HttpJob } from '../store'

type Kind = 'plan' | 'observations' | 'calibration' | 'model' | 'prediction' | 'workspace' | 'schedule' | 'reference' | 'tracking'
type RecordRow = { id: string; kind: Kind; owner?: string; revision?: string; evidence_source?: string }
type Result = { kind: Kind; settled?: unknown[]; excluded?: unknown[]; pinn?: { rms_mm: number; worst_mm: number };
  data_only?: { rms_mm: number }; reduced_beam?: { rms_mm: number }; held_out_tolerances_met?: boolean;
  target_error_mm?: number; predicted_tip_mm?: number[]; samples?: { pressure_kpa: number[] }[]; reason?: string;
  comparison_error_mm?: number; converged?: boolean; stiffness_scale?: number; at_search_boundary?: boolean;
  held_out_fitted?: { error_mm:number }[]; rms_mm?: number; final_target_error_mm?: number;
  evaluation?: {observed_tip_mm:number[]}[]; points?: { pressure_kpa:number[]; tip_mm:number[] }[];
  centerline_mm?: number[][] }
const planFields = [
  ['owner','Experiment owner'], ['fixture_id','Fixture ID'], ['material_batch','Material batch'],
  ['calibration_specimens','Calibration specimen IDs, comma-separated'], ['held_out_specimens','Held-out specimen IDs, comma-separated'],
  ['max_gauge_kpa','Approved maxima for chambers 1, 2, 3 (kPa, comma-separated)'],
  ['max_payload_g','Maximum payload (g)'], ['settle_window_s','Settling window (s)'],
  ['max_pressure_drift_kpa','Pressure drift tolerance (kPa)'], ['max_tip_drift_mm','Tip drift tolerance (mm)'],
  ['max_held_out_rms_tip_error_mm','RMS tip error tolerance (mm)'], ['max_held_out_worst_tip_error_mm','Worst tip error tolerance (mm)'],
]
function numbers(value: string) {
  const tokens = value.split(',').map(s => s.trim())
  if (tokens.length !== 3 || tokens.some(s => !s || !Number.isFinite(Number(s)))) throw new Error('Enter three comma-separated numbers.')
  return tokens.map(Number)
}

function CenterlinePlot({points}: {points:number[][]}) {
  const lateral = Math.max(.001,...points.flatMap(p=>[Math.abs(p[0]),Math.abs(p[1])]))
  const height = Math.max(.001,...points.map(p=>Math.abs(p[2])))
  const profile = (axis:number) => points.map(p=>`${125+90*p[axis]/lateral},${135-115*p[2]/height}`).join(' ')
  return <figure><figcaption>Estimated centerline · X in blue, Y in orange</figcaption>
    <svg viewBox="0 0 250 155" role="img" aria-label="Lateral position against height above the base">
      <path d="M35 135 H215 M125 135 V20" fill="none" stroke="currentColor" opacity=".4"/>
      <polyline points={profile(0)} fill="none" stroke="#438ad6" strokeWidth="2"/>
      <polyline points={profile(1)} fill="none" stroke="#de7c41" strokeDasharray="4 2" strokeWidth="2"/>
    </svg>
    <small>Lateral range ±{lateral.toPrecision(3)} mm · height {height.toFixed(2)} mm. The axes use separate scales. Bending between the measured tip and fixed base follows the assumed beam shape.</small>
  </figure>
}

export default function ArmExperiment({ guided=false }: {guided?:boolean}) {
  const project = useDocStore(s => s.projectId)
  const revision = useDocStore(s => s.revisionId)
  const ready = useDocStore(s => s.status === 'connected' && !!s.revisionId && !s.pendingEdits && !projectBusy(s))
  const [rows,setRows] = useState<RecordRow[]>([])
  const [chosen,setChosen] = useState<Partial<Record<Kind,string>>>({})
  const [draft,setDraft] = useState<Record<string,string>>({})
  const [file,setFile] = useState<File | null>(null)
  const [trackingFile,setTrackingFile] = useState<File | null>(null)
  const [target,setTarget] = useState('')
  const [pressures,setPressures] = useState('0, 0, 0')
  const [useCalibration,setUseCalibration] = useState(false)
  const [payload,setPayload] = useState('0')
  const [duration,setDuration] = useState('10')
  const [maxKpa,setMaxKpa] = useState('1')
  const [feedback,setFeedback] = useState('')
  const [reviewId,setReviewId] = useState('')
  const activeReview = useRef('')
  const [result,setResult] = useState<Result | null>(null)
  const outputRef = useRef<HTMLDivElement | null>(null)
  const jobRef = useRef<HttpJob | null>(null)
  useEffect(() => {
    if (result) outputRef.current?.scrollIntoView({block:'nearest'})
  }, [result])
  useEffect(() => {
    const controller = new AbortController()
    setReviewId('')
    activeReview.current = ''
    setRows([]); setChosen({}); setFile(null); setTrackingFile(null); setDraft({}); setResult(null); setFeedback(''); setUseCalibration(false)
    if (project && revision) fetch(`/export/${encodeURIComponent(project)}/arm-studies`,{signal:controller.signal})
      .then(async r => { if (!r.ok) throw new Error('Could not load the experiment archive.'); return r.json() })
      .then(data => { if (!controller.signal.aborted && data.design_revision === revision) setRows(data.records) })
      .catch(e => { if (!controller.signal.aborted) setFeedback(String(e)) })
    return () => { controller.abort(); jobRef.current?.cancel(); jobRef.current = null }
  }, [project,revision])
  async function review(id: string) {
    activeReview.current = id
    setReviewId(id)
    setResult(null)
    if (!id || !project) return
    try {
      const r = await fetch(`/export/${encodeURIComponent(project)}/arm-studies/${encodeURIComponent(id)}`)
      if (!r.ok) throw new Error('Could not open this saved result.')
      const data = await r.json()
      const state = useDocStore.getState()
      if (activeReview.current===id && state.projectId===project && state.revisionId===revision && data.design_revision===revision) {
        setResult(data.entry)
        setFeedback(`Reviewing ${data.entry.kind} · ${id.slice(0,10)}`)
      }
    } catch (e) { if (activeReview.current===id) setFeedback(String(e)) }
  }
  const selected = (kind: Kind) => chosen[kind] ?? rows.filter(r => r.kind===kind).at(-1)?.id ?? ''
  const picker = (kind: Kind) => <label>Saved {kind}<select value={selected(kind)} onChange={e => setChosen({...chosen,[kind]:e.target.value})}>
    {!rows.some(r => r.kind===kind) && <option value="">None saved yet</option>}
    {rows.filter(r => r.kind===kind).map((r,i) => <option key={r.id} value={r.id}>{kind} {i+1} · {r.evidence_source==='numerical_reference'?'simulation · ':r.evidence_source==='imported_specimen_measurements'?'specimens · ':''}{r.owner ?? r.id.slice(0,10)}</option>)}
  </select></label>
  async function run(action: string) {
    let job: HttpJob | null = null
    try {
      job = useDocStore.getState().beginHttpJob('arm_'+action)
      activeReview.current = ''; setReviewId('')
      jobRef.current = job; setFeedback(''); setResult(null)
      if (action==='archive') {
        await downloadProjectBlob(job,await projectResponse(job,'arm-studies.zip'),`${job.projectId}-experiments.zip`)
        return
      }
      let inputs: Record<string,unknown> = {}
      let parent = '', csv = ''
      if (action==='freeze') {
        for (const [key] of planFields) {
          const value = (draft[key] ?? '').trim()
          if (!value) throw new Error('Complete every field before freezing the plan.')
          inputs[key] = key.endsWith('_specimens') ? value.split(',').map(s => s.trim()) : key==='max_gauge_kpa' ? numbers(value) : value
        }
      } else if (action==='import' || action==='tracking') {
        parent = selected(action==='tracking'?'schedule':'plan')
        const inputFile = action==='tracking'?trackingFile:file
        if (!inputFile || inputFile.size>1_000_000) throw new Error('Choose a measurements.csv file up to 1 MB.')
        csv = await inputFile.text()
      } else if (action==='train' || action==='calibrate') {
        parent = selected('observations')
        if (action==='train' && useCalibration) inputs = {calibration_id:selected('calibration')}
      } else if (action==='predict') {
        parent = selected('model')
        inputs = {loads:[...numbers(pressures),Number(payload)]}
      }
      else if (action==='simulate-study') inputs={max_kpa:Number(maxKpa),payload_g:Number(payload)}
      else if (action==='reference') parent = selected('schedule')
      else if (action==='workspace') { parent = selected('model'); inputs = {payload_g:Number(payload)} }
      else {
        parent = selected('model')
        inputs = {target_mm:numbers(target),payload_g:Number(payload),duration_s:Number(duration),steps:11}
      }
      if (!job.isCurrent()) return
      const response = await projectResponse(job,'arm-experiment',{action,parent_id:parent,inputs,csv})
      const saved = await response.json()
      if (!job.isCurrent()) return
      setRows(old => [...old.filter(v=>v.id!==saved.id),{id:saved.id,kind:saved.entry.kind,owner:saved.entry.plan?.owner,evidence_source:saved.entry.evidence_source}])
      setChosen(old => ({...old,[saved.entry.kind]:saved.id}))
      setResult(saved.entry); setFeedback(`Saved ${saved.entry.kind} · ${saved.id.slice(0,10)}`)
    } catch (e) { if (!job || job.isCurrent()) setFeedback(e instanceof Error ? e.message : String(e)) }
    finally { if (jobRef.current===job) jobRef.current=null; job?.finish() }
  }
  return <details className="arm-study" open={guided || undefined}><summary>Run an arm experiment</summary>
    <details><summary>Try positioning before building a specimen</summary>
      <p>Generate eight pressure cases for training and three reserved cases for comparison using the structural reference solver. This can take several minutes. All results are labeled as simulation.</p>
      <label>Simulation sweep maximum (kPa)<input type="number" min=".01" max="5" step=".1" value={maxKpa} onChange={e=>setMaxKpa(e.target.value)}/></label>
      <label>Simulation payload (g)<input type="number" min="0" max="50" step=".1" value={payload} onChange={e=>setPayload(e.target.value)}/></label>
      <button disabled={!ready || !(Number(maxKpa)>0 && Number(maxKpa)<=5) || !payload} onClick={()=>run('simulate-study')}>Generate reference cases and fit fast model</button>
    </details>
    <details><summary>Freeze the specimen test plan</summary>
      <p>Set the hardware envelope and acceptance tolerances before fitting. The plan saves this design revision.</p>
      {planFields.map(([key,label]) => <label key={key}>{label}<input value={draft[key]??''} onChange={e=>setDraft({...draft,[key]:e.target.value})}/></label>)}
      <button disabled={!ready} onClick={()=>run('freeze')}>Freeze plan</button>
    </details>
    <details><summary>Import measured trials</summary>{picker('plan')}
      <label>Completed measurements.csv<input type="file" accept=".csv,text/csv" onChange={e=>setFile(e.target.files?.[0]??null)} /></label>
      <button disabled={!ready || !selected('plan') || !file} onClick={()=>run('import')}>Check and save observations</button>
    </details>
    <details><summary>Fit and compare models</summary>{picker('observations')}
      <p>Fit one effective material stiffness using five preset scales from 0.5× to 2×. Each trial needs a structural solve. This can take several minutes.</p>
      <button disabled={!ready || !selected('observations')} onClick={()=>run('calibrate')}>Calibrate reference stiffness</button>
      {selected('calibration') && <>{picker('calibration')}<label><input type="checkbox" checked={useCalibration} onChange={e=>setUseCalibration(e.target.checked)}/>Use fitted stiffness for the beam, physics loss and endpoint check</label></>}
      <p>Compare a linear beam, a data-only network and a network trained with a beam equilibrium residual. Evaluation uses held-out specimens.</p>
      <button disabled={!ready || !selected('observations')} onClick={()=>run('train')}>Train and benchmark</button>
    </details>
    <details><summary>Plan a positioning trial</summary>{picker('model')}
      <label>Chamber pressures 1, 2, 3 (kPa)<input value={pressures} onChange={e=>setPressures(e.target.value)}/></label>
      <button disabled={!ready || !selected('model') || !payload} onClick={()=>run('predict')}>Predict tip at these pressures and payload</button>
      <label>Target X, Y, Z (mm)<input placeholder="0, 0, 90" value={target} onChange={e=>setTarget(e.target.value)}/></label>
      <label>Payload (g)<input type="number" min="0" value={payload} onChange={e=>setPayload(e.target.value)}/></label>
      <button disabled={!ready || !selected('model') || !payload} onClick={()=>run('workspace')}>Explore reachable tip samples</button>
      <label>Planned ramp duration (s)<input type="number" min="1" max="3600" value={duration} onChange={e=>setDuration(e.target.value)}/></label>
      <button disabled={!ready || !selected('model') || !target || !payload || !duration} onClick={()=>run('position')}>Optimize pressures and save offline schedule</button>
      <p>The schedule assumes slow equilibrium and ideal pressure tracking. Export it for review before a hardware trial.</p>
      {picker('schedule')}<button disabled={!ready || !selected('schedule')} onClick={()=>run('reference')}>Check endpoint with Tier 2 reference solve</button>
      <label>Measured tracking trial (.csv)<input type="file" accept=".csv" onChange={e=>setTrackingFile(e.target.files?.[0]??null)}/></label>
      <p>Use a held-out specimen from the fitted model’s plan. Record the actual pressures and tip from time zero through the end of the ramp using the bench packet columns.</p>
      <button disabled={!ready || !selected('schedule') || !trackingFile} onClick={()=>run('tracking')}>Compare measured tracking with schedule</button>
    </details>
    <button disabled={!ready || !rows.length} onClick={()=>run('archive')}>Download experiment archive</button>
    {rows.length>0 && <label>Review a saved result<select value={reviewId} onChange={e=>void review(e.target.value)}>
      <option value="">Select a record</option>{rows.map(r=><option key={r.id} value={r.id}>{r.kind} · {r.id.slice(0,10)}</option>)}
    </select></label>}
    <div ref={outputRef} className={feedback || result ? 'arm-result' : undefined}>
    {feedback && <p role="status">{feedback}</p>}
    {result?.kind==='workspace' && result.points && <><p>{result.points.length} predicted positions within the fitted pressure range. Select a position to use it as the target.</p>
      <select aria-label="Sampled tip positions" defaultValue="" onChange={e=>setTarget(e.target.value)}><option value="">Choose a sampled target</option>
      {result.points.map((p,i)=><option key={i} value={p.tip_mm.join(', ')}>{p.tip_mm.map(v=>v.toFixed(3)).join(', ')} mm · {p.pressure_kpa.map(v=>v.toFixed(2)).join(', ')} kPa</option>)}</select></>}
    {result?.kind==='tracking' && <p>Measured tracking RMS {result.rms_mm?.toFixed(3)} mm · final distance to target {result.final_target_error_mm?.toFixed(3)} mm.</p>}
    {result?.kind==='prediction' && <p>Predicted tip X, Y, Z · {result.predicted_tip_mm?.map(v=>v.toFixed(3)).join(', ')} mm.</p>}
    {result?.kind==='prediction' && result.centerline_mm && <CenterlinePlot points={result.centerline_mm}/>}
    {result?.kind==='calibration' && <p>Fitted stiffness {result.stiffness_scale}× nominal. Held-out tip errors (mm) · {result.held_out_fitted?.map(v=>v.error_mm.toFixed(2)).join(', ')}. {result.at_search_boundary && 'The best scale is at the search boundary.'}</p>}
    {result?.kind==='observations' && <p>{result.settled?.length} settled trials · {result.excluded?.length} excluded. Reasons are saved with the data.</p>}
    {result?.kind==='model' && <p>Held-out RMS tip error (mm) · physics-informed {result.pinn?.rms_mm.toFixed(2)}, beam {result.reduced_beam?.rms_mm.toFixed(2)}, data-only {result.data_only?.rms_mm.toFixed(2)}. {result.held_out_tolerances_met==null?'Numerical reference comparison.':`Frozen specimen error and support checks ${result.held_out_tolerances_met?'passed':'failed'}.`}</p>}
    {result?.kind==='model' && result.evaluation?.length && <p>Example target from a reserved case (mm) · {result.evaluation[0].observed_tip_mm.map(v=>v.toFixed(3)).join(', ')}.</p>}
    {result?.kind==='schedule' && <p>Predicted endpoint error {result.target_error_mm?.toFixed(2)} mm · final gauge pressures {result.samples?.at(-1)?.pressure_kpa.map(v=>v.toFixed(2)).join(', ')} kPa.</p>}
    {result?.kind==='reference' && <p>{result.converged?'Converged':'Unconverged'} reference solve · {result.comparison_error_mm===undefined ? result.reason : `reference to model gap ${result.comparison_error_mm.toFixed(2)} mm`}</p>}
    {result && <details><summary>Inspect saved values and assumptions</summary><pre className="arm-record-values">{JSON.stringify(result,null,2)}</pre></details>}
    </div>
  </details>
}
