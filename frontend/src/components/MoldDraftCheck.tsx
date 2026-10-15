import { useEffect, useRef, useState } from 'react'
import { projectBusy, useDocStore, type HttpJob } from '../store'
import { projectResponse } from '../projectRequests'
import { sameFabricationDocument, type FabricationDocument } from '../fabricationInputs'
import { buildDraftSettings, draftFields, readMoldDraftReport, sameDraftSettings, type DraftFields, type MoldDraftReport } from '../moldDraft'
import type { FabricationSettings } from '../types'

interface Draft {
  projectId: string | null; revisionId: string | null; epoch: number; fields: DraftFields; submitted: FabricationSettings | null
}
interface Run { document: FabricationDocument; revisionId: string; settings: FabricationSettings; job: HttpJob }
const angle = (value: number | null) => value === null ? 'Not measured' : `${value > 0 ? '+' : ''}${value.toLocaleString(undefined, { maximumFractionDigits: 3 })}°`

export default function MoldDraftCheck({ disabled = false }: { disabled?: boolean }) {
  const state = useDocStore(state => state)
  const { projectId, revisionId, documentEpoch: epoch, fabricationSettings: settings, status, pendingEdits } = state
  const [draft, setDraft] = useState<Draft | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState<{ run: Run; report: MoldDraftReport } | null>(null)
  const active = useRef<Run | null>(null)
  const editing = draft?.projectId === projectId ? draft : null
  const fields = editing?.fields ?? draftFields(settings)
  const stale = !!editing && (editing.revisionId !== revisionId || editing.epoch !== epoch)
  const saved = !!editing?.submitted && revisionId !== editing.revisionId && sameDraftSettings(editing.submitted, settings)
  const unavailable = disabled || status !== 'connected' || !projectId || !revisionId || pendingEdits > 0 || projectBusy(state) || busy
  const current = { ...state, epoch }
  const visible = result && sameFabricationDocument(result.run.document, current) && result.run.revisionId === revisionId &&
    sameDraftSettings(result.run.settings, settings) && !editing ? result.report : null
  let validated: FabricationSettings | null = null, issue: string | null = null
  try { validated = buildDraftSettings(fields, settings) } catch (caught) { issue = (caught as Error).message }

  useEffect(() => {
    if (saved && !pendingEdits) { setDraft(null); setError(null); setNotice('Draft settings saved. Run the check for this input revision.') }
  }, [saved, pendingEdits])

  useEffect(() => {
    const unsubscribe = useDocStore.subscribe((next, previous) => {
      if (next.documentEpoch !== previous.documentEpoch || next.projectId !== previous.projectId || next.status !== previous.status ||
        next.revisionId !== previous.revisionId || next.nodes !== previous.nodes || next.rootId !== previous.rootId) {
        active.current?.job.cancel(); active.current = null
        setBusy(false); setResult(null); setError(null); setNotice(null)
      }
    })
    return () => { unsubscribe(); active.current?.job.cancel(); active.current = null }
  }, [])

  const update = (patch: Partial<DraftFields>) => {
    setDraft({ ...(editing ?? { projectId, revisionId, epoch, fields, submitted: null }), fields: { ...fields, ...patch }, submitted: null })
    setError(null); setNotice(null); setResult(null)
  }
  const liveInputs = () => {
    const latest = useDocStore.getState()
    return latest.projectId === projectId && latest.revisionId === revisionId && latest.documentEpoch === epoch &&
      latest.status === 'connected' && latest.pendingEdits === 0 && !projectBusy(latest)
  }
  const save = () => {
    if (unavailable || stale || !revisionId || !validated || !liveInputs()) return
    if (useDocStore.getState().setFabricationSettings(validated, revisionId)) {
      setDraft({ projectId, revisionId, epoch, fields, submitted: validated }); setError(null); setNotice(null)
    }
  }
  const isCurrent = (run: Run) => {
    const latest = useDocStore.getState()
    return active.current === run && run.job.isCurrent() && run.revisionId === latest.revisionId &&
      sameDraftSettings(run.settings, latest.fabricationSettings) && sameFabricationDocument(run.document, { ...latest, epoch: latest.documentEpoch })
  }
  const runCheck = async () => {
    if (unavailable || editing || !settings?.draft || !revisionId || !liveInputs()) return
    const latest = useDocStore.getState()
    if (!latest.rootId || !latest.mesh) return
    let run: Run | null = null
    try {
      const job = latest.beginHttpJob('draft')
      run = { document: { projectId, nodes: latest.nodes, rootId: latest.rootId, status, epoch }, revisionId, settings, job }
      active.current = run; setBusy(true); setError(null); setResult(null); setNotice(null)
      const response = await projectResponse(job, 'draft', {})
      const report = readMoldDraftReport(await response.json(), revisionId, settings)
      if (isCurrent(run)) setResult({ run, report })
    } catch (caught) {
      if (!run || isCurrent(run)) setError(caught instanceof Error ? caught.message : String(caught))
    } finally {
      if (run && active.current === run) { active.current = null; setBusy(false) }
      run?.job.finish()
    }
  }
  return <section aria-labelledby="fabrication-draft-title">
    <h3 id="fabrication-draft-title">Check mold draft angles</h3>
    <p>Save a parting plane and required angle, then sample the current undeformed shape. Each half pulls outward along its own positive or negative axis direction. Zero is parallel to the pull, negative angles oppose it, and +90° is perpendicular.</p>
    <p className="fabrication-checks-hint">These settings belong only to this nominal draft check. Saving them preserves the separate mold recipe; the two parting planes are not synchronized automatically.</p>
    {!settings?.draft && <p>No draft settings have been saved for this design. The proposed defaults below must be saved before running.</p>}
    <fieldset disabled={unavailable || stale}>
      <label><span>Parting axis</span><select aria-label="Draft parting axis" value={fields.axis} onChange={event => update({ axis: event.target.value })}>
        {['x', 'y', 'z'].map(axis => <option key={axis} value={axis}>{axis}</option>)}
      </select></label>
      <label><span>Parting position (mm)</span><input aria-label="Draft parting position (mm)" type="number" step="any" value={fields.position} onChange={event => update({ position: event.target.value })} /></label>
      <label><span>Required draft angle (degrees)</span><input aria-label="Required draft angle (degrees)" type="number" min="0" max="90" step="any" value={fields.degrees} onChange={event => update({ degrees: event.target.value })} /></label>
      <details><summary>Draft sampling settings</summary>
        <label><span>Samples per axis (8–64)</span><input aria-label="Draft samples per axis" type="number" min="8" max="64" step="1" value={fields.resolution} onChange={event => update({ resolution: event.target.value })} /></label>
        <label><span>Sampling region</span><select aria-label="Draft sampling region" value={fields.bounds} onChange={event => update({ bounds: event.target.value as DraftFields['bounds'] })}>
          <option value="auto">Automatic bounds around the part</option><option value="custom">Explicit bounds in mm</option>
        </select></label>
        {fields.bounds === 'custom' && (['lo', 'hi'] as const).map(side => <div key={side}>{['x', 'y', 'z'].map((axis, index) => <label key={axis}>
          <span>{side === 'lo' ? 'Minimum' : 'Maximum'} {axis} (mm)</span><input aria-label={`Draft ${side} ${axis}`} type="number" step="any" value={fields[side][index]}
            onChange={event => update({ [side]: fields[side].map((value, i) => i === index ? event.target.value : value) as [string, string, string] })} />
        </label>)}</div>)}
        <p>More samples can reveal smaller regions but do not guarantee coverage. Explicit bounds can omit part of the shape; automatic bounds are also estimated.</p>
      </details>
    </fieldset>
    {issue && <p className="fabrication-checks-error" role="alert">{issue} Saved settings have not changed.</p>}
    {stale && !saved && <p className="fabrication-checks-error" role="alert">The design or active variant changed while you were editing. Your text is retained. Reload saved draft settings before applying.</p>}
    {editing?.submitted && !pendingEdits && !saved && state.errorMessage && <p className="fabrication-checks-error" role="alert">Draft settings were not saved: {state.errorMessage}</p>}
    <button type="button" className="export-button" disabled={unavailable || stale || !!issue || (!!settings?.draft && !editing)} onClick={save}>
      {editing?.submitted && pendingEdits ? 'Saving draft settings…' : 'Save draft settings'}
    </button>
    {editing && <button type="button" disabled={pendingEdits > 0 || status !== 'connected'} onClick={() => { setDraft(null); setError(null); setNotice(null) }}>Reload saved draft settings</button>}
    <button type="button" className="export-button" disabled={unavailable || !!editing || !settings?.draft || !state.rootId || !state.mesh} onClick={() => void runCheck()}>
      {busy ? 'Checking draft angles…' : 'Run saved draft check'}
    </button>
    {notice && <p role="status">{notice}</p>}
    {error && <p className="fabrication-checks-error" role="alert">{error}</p>}
    {visible && <div className={`fabrication-checks-result ${visible.status === 'unknown' || visible.sampled_threshold_met === false ? 'warning' : 'neutral'}`} role="status">
      <strong>{visible.status === 'unknown' ? 'Unknown: sampling is empty or incomplete' : 'Nominal sampled draft angles'}</strong>
      {visible.status === 'unknown' && visible.valid_normal_count > 0 && <p>Statistics below describe only the usable subset. Invalid or ambiguous samples prevent a threshold verdict.</p>}
      <dl>
        <div><dt>Minimum sampled angle</dt><dd>{angle(visible.statistics.minimum_degrees)}</dd></div>
        <div><dt>Median sampled angle</dt><dd>{angle(visible.statistics.median_degrees)}</dd></div>
        <div><dt>Fifth percentile sampled angle</dt><dd>{angle(visible.statistics.percentile_degrees)}</dd></div>
        <div><dt>Usable samples below {visible.settings.draft.required_degrees}°</dt><dd>{visible.statistics.fraction_below_required === null ? 'Unknown' : `${(visible.statistics.fraction_below_required * 100).toLocaleString(undefined, { maximumFractionDigits: 3 })}% of usable samples (not surface area)`}</dd></div>
        <div><dt>Surface-band candidates / usable normals</dt><dd>{visible.sample_count} / {visible.valid_normal_count}</dd></div>
        <div><dt>Invalid normals / invalid field samples / parting-line samples</dt><dd>{visible.invalid_normal_count} / {visible.invalid_field_count} / {visible.parting_line_count}</dd></div>
        <div><dt>Sampled threshold</dt><dd>{visible.sampled_threshold_met === null ? 'Unknown' : visible.sampled_threshold_met ? 'Met by the sampled percentile only' : 'Not met by the sampled percentile'}</dd></div>
        <div><dt>Input revision</dt><dd><code>{visible.revision_id}</code></dd></div>
      </dl>
      <p>Sampling is not area-weighted. A percentile can miss small adverse regions, and a general implicit field does not guarantee a band of physical wall distance. These results do not certify mold release; physical release and deformed demolding remain unverified.</p>
      <details><summary>Report settings and sampling details</summary>
        <p>Parting {visible.settings.draft.axis} = {visible.settings.draft.position_mm} mm; requested angle {visible.settings.draft.required_degrees}°; {visible.sampling.resolution} samples per axis.</p>
        <p>Sampled bounds: {visible.sampling.bounds_mm.map(row => row.join(', ')).join(' → ')} mm. Grid spacing {visible.sampling.spacing_mm} mm; gradient step {visible.sampling.gradient_step_mm} mm.</p>
        {visible.notes.map((note, index) => <p key={index}>{note}</p>)}
      </details>
      <a className="export-button" href={`/export/${encodeURIComponent(projectId!)}/draft.json?expected_revision_id=${encodeURIComponent(visible.revision_id)}`} download>Download draft report JSON</a>
    </div>}
  </section>
}
