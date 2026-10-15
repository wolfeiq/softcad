import { useEffect, useRef, useState } from 'react'
import { projectBusy, useDocStore, type HttpJob } from '../store'
import { downloadProjectBlob, projectResponse } from '../projectRequests'
import { withDlpRecipe } from '../fabricationSettings'
import { buildDlpRecipe, dlpFields, readDlpPreview, sameDlpRecipe, type DlpFields, type DlpPreview } from '../dlpCalibration'
import type { DlpRecipe } from '../types'
import './fabricationChecks.css'

interface Edit { projectId: string | null; revision: string | null; epoch: number; fields: DlpFields; submitted: DlpRecipe | null }
interface Review { revision: string; epoch: number; intent: number; preview: DlpPreview }

export default function DlpCalibrationEditor() {
  const state = useDocStore(s => s)
  const { projectId, revisionId, documentEpoch: epoch, fabricationSettings: settings, status, pendingEdits } = state
  const recipe = settings?.schema_version === 5 ? settings.dlp : undefined
  const [draft, setDraft] = useState<Edit | null>(null)
  const [review, setReview] = useState<Review | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [busy, setBusy] = useState<'preview' | 'export' | null>(null)
  const active = useRef<HttpJob | null>(null)
  const intent = useRef(0)
  const renderIntent = intent.current
  const editing = draft?.projectId === projectId ? draft : null
  const fields = editing?.fields ?? dlpFields(recipe)
  const stale = !!editing && (editing.revision !== revisionId || editing.epoch !== epoch)
  const saved = !!editing?.submitted && editing.revision !== revisionId && sameDlpRecipe(editing.submitted, recipe)
  const unavailable = status !== 'connected' || !projectId || !revisionId || pendingEdits > 0 || projectBusy(state) || !!busy
  let validated: DlpRecipe | null = null, issue: string | null = null
  try { validated = buildDlpRecipe(fields) } catch (caught) { issue = (caught as Error).message }
  const visible = review && status === 'connected' && pendingEdits === 0 && !stale && review.revision === revisionId && review.epoch === epoch && review.intent === intent.current && sameDlpRecipe(review.preview.recipe, validated) ? review.preview : null

  useEffect(() => {
    if (saved && !pendingEdits) { setDraft(null); setReview(null); setNotice('DLP recipe saved. Download now uses this saved input revision.') }
  }, [saved, pendingEdits])
  useEffect(() => {
    const unsubscribe = useDocStore.subscribe((next, previous) => {
      if (next.documentEpoch !== previous.documentEpoch || next.projectId !== previous.projectId || next.revisionId !== previous.revisionId || next.status !== previous.status) {
        intent.current++; active.current?.cancel(); active.current = null
        setBusy(null); setReview(null); setError(null); setNotice(null)
      }
    })
    return () => { unsubscribe(); active.current?.cancel(); active.current = null }
  }, [])
  const update = (patch: Partial<DlpFields>) => {
    intent.current++; active.current?.cancel(); active.current = null; setBusy(null)
    setDraft({ ...(editing ?? { projectId, revision: revisionId, epoch, fields, submitted: null }), fields: { ...fields, ...patch }, submitted: null })
    setReview(null); setError(null); setNotice(null)
  }
  const currentDocument = () => {
    const latest = useDocStore.getState()
    return latest.projectId === projectId && latest.revisionId === revisionId && latest.documentEpoch === epoch && latest.status === 'connected' && !latest.pendingEdits && !projectBusy(latest)
  }
  const live = () => intent.current === renderIntent && currentDocument()
  const preview = async () => {
    if (unavailable || stale || !validated || !revisionId || !live()) return
    let job: HttpJob | null = null
    const requestIntent = intent.current
    try {
      job = useDocStore.getState().beginHttpJob('dlp_preview'); active.current = job; setBusy('preview'); setError(null); setReview(null)
      const response = await projectResponse(job, 'dlp-preview', validated)
      const result = readDlpPreview(await response.json(), validated, revisionId)
      if (active.current === job && job.isCurrent() && intent.current === requestIntent) setReview({ revision: revisionId, epoch, intent: requestIntent, preview: result })
    } catch (caught) { if (!job || (job.isCurrent() && intent.current === requestIntent)) setError(caught instanceof Error ? caught.message : String(caught)) }
    finally { if (active.current === job) { active.current = null; setBusy(null) }; job?.finish() }
  }
  const save = () => {
    if (unavailable || stale || !visible || !validated || !revisionId || !live()) return
    if (useDocStore.getState().setFabricationSettings(withDlpRecipe(settings, visible.recipe), revisionId)) {
      setDraft({ projectId, revision: revisionId, epoch, fields, submitted: visible.recipe }); setError(null); setNotice(null)
    }
  }
  const download = async () => {
    if (unavailable || editing || !recipe || !state.mesh?.stiffness?.length || !state.rootId || !live()) return
    let job: HttpJob | null = null
    try {
      job = useDocStore.getState().beginHttpJob('volume_recipe'); active.current = job; setBusy('export'); setError(null); setNotice(null)
      await downloadProjectBlob(job, await projectResponse(job, 'volume-recipe', {}), `${job.projectId}_dlp.zip`)
      if (job.isCurrent()) setNotice('DLP ZIP downloaded with the saved calibration, source CSV and revision manifest. Physical validation remains unknown.')
    } catch (caught) { if (!job || job.isCurrent()) setError(caught instanceof Error ? caught.message : String(caught)) }
    finally { if (active.current === job) { active.current = null; setBusy(null) }; job?.finish() }
  }
  const upload = async (file?: File) => {
    if (!file || unavailable || stale || !live()) return
    const capturedIntent = ++intent.current
    setDraft({ ...(editing ?? { projectId, revision: revisionId, epoch, fields, submitted: null }), fields, submitted: null })
    setReview(null); setError(null); setNotice(null)
    try {
      if (file.size > 65_536) throw new Error('The calibration CSV exceeds 64 KiB.')
      const csv = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(await file.arrayBuffer())
      if (capturedIntent === intent.current && currentDocument()) update({ csv })
    } catch (caught) { if (capturedIntent === intent.current && currentDocument()) setError(caught instanceof Error ? caught.message : String(caught)) }
  }
  return <div className="fabrication-checks dlp-calibration"><section aria-labelledby="dlp-title">
    <h3 id="dlp-title">Grayscale DLP calibration</h3>
    <p>Import your measured printer–resin calibration, review its units, then save and download grayscale slices.</p>
    <fieldset disabled={unavailable || stale}>
      {(['printer', 'resin', 'process', 'source'] as const).map(key => <label key={key}><span>{key === 'source' ? 'Measurement source / reference' : key[0].toUpperCase() + key.slice(1)}</span>
        <input aria-label={`DLP ${key}`} value={fields[key]} maxLength={240} onChange={e => update({ [key]: e.target.value })} /></label>)}
      <label><span>Measured modulus unit</span><select aria-label="DLP modulus unit" value={fields.unit} onChange={e => update({ unit: e.target.value as DlpFields['unit'] })}>
        <option value="">Choose the measurement unit</option>{['Pa', 'kPa', 'MPa'].map(unit => <option key={unit}>{unit}</option>)}
      </select></label>
      <label><span>Calibration CSV</span><textarea aria-label="DLP calibration CSV" rows={6} value={fields.csv} placeholder="modulus,level" onChange={e => update({ csv: e.target.value })} /></label>
      <label><span>Or upload CSV (64 KiB maximum)</span><input aria-label="Upload DLP calibration CSV" type="file" accept=".csv,text/csv" onChange={e => { void upload(e.target.files?.[0]); e.target.value = '' }} /></label>
      <p className="fabrication-checks-hint">Header: <code>modulus,level</code>. Include 2–256 rows with positive, unique moduli and integer grayscale levels from 0 to 255. Preview converts the chosen unit to Pa and retains your row order.</p>
      <label><span>Isotropic voxel pitch (mm)</span><input aria-label="DLP voxel pitch (mm)" type="number" step="any" value={fields.spacing} onChange={e => update({ spacing: e.target.value })} /></label>
      <label className="mold-compensation-toggle"><input aria-label="DLP data is measured" type="checkbox" checked={fields.measured} onChange={e => update({ measured: e.target.checked })} /><span>I declare these data were measured for this printer, resin and process.</span></label>
    </fieldset>
    {issue && <p className="fabrication-checks-hint">{issue}</p>}
    {stale && !saved && <p role="alert">The design or connection changed. Your text is retained; reload the saved DLP recipe before continuing.</p>}
    <button type="button" className="export-button" disabled={unavailable || stale || !!issue} onClick={() => void preview()}>{busy === 'preview' ? 'Reviewing calibration…' : 'Review calibration'}</button>
    {visible && <div role="status"><strong>Calibration reviewed — physical validation unknown</strong><p>{visible.calibration.moduli_pa.length} rows; range {visible.calibration.range_pa[0]}–{visible.calibration.range_pa[1]} Pa.</p>
      <details><summary>Converted rows and source identity</summary><table><thead><tr><th>Row</th><th>Modulus (Pa)</th><th>Level</th></tr></thead><tbody>{visible.calibration.moduli_pa.map((modulus, index) => <tr key={index}><td>{index + 1}</td><td>{modulus}</td><td>{visible.calibration.levels[index]}</td></tr>)}</tbody></table><p>CSV SHA-256: <code>{visible.calibration.source_sha256}</code></p></details>
    </div>}
    <button type="button" className="export-button" disabled={unavailable || stale || !visible || (!!recipe && !editing)} onClick={save}>{editing?.submitted && pendingEdits ? 'Saving DLP recipe…' : 'Save DLP recipe'}</button>
    {editing && <button type="button" disabled={!!pendingEdits || status !== 'connected'} onClick={() => { intent.current++; setDraft(null); setReview(null); setError(null); setNotice(null) }}>Reload saved DLP recipe</button>}
    {editing?.submitted && !pendingEdits && !saved && state.errorMessage && <p role="alert">DLP recipe was not saved: {state.errorMessage}</p>}
    <button type="button" className="export-button" disabled={unavailable || !!editing || !recipe || !state.rootId || !state.mesh?.stiffness?.length} onClick={() => void download()}>{busy === 'export' ? 'Sampling DLP slices…' : 'Download saved DLP slices (zip)'}</button>
    {recipe && <p className="fabrication-checks-hint">Saved input revision: <code>{revisionId}</code>. {editing ? 'Unsaved edits; download is disabled.' : 'Download uses the saved recipe.'}</p>}
    <details><summary>Scope and manufacturing limits</summary><p>This records your measurement declaration; it does not independently validate the data or certify printer compatibility. The pitch is isotropic and must be chosen explicitly. Export refuses sampled moduli outside the calibration range, declared rigid inserts, grids above one million voxels and more than 2,048 Z slices. Check the slice orientation, dimensions and process settings before manufacturing.</p></details>
    {notice && <p role="status">{notice}</p>}{error && <p className="fabrication-checks-error" role="alert">{error}</p>}
  </section></div>
}
