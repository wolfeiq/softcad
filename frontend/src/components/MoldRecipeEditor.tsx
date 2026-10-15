import { useEffect, useRef, useState } from 'react'
import { projectBusy, useDocStore, type HttpJob } from '../store'
import { downloadProjectBlob, projectResponse } from '../projectRequests'
import { sameFabricationDocument, type FabricationDocument } from '../fabricationInputs'
import { withMoldRecipe } from '../fabricationSettings'
import { buildMoldRecipe, moldFields, moldUndercutRequest, newChannelFields, planeAxes, sameMoldRecipe, type ChannelFields, type MoldFields } from '../moldRecipe'
import type { FabricationSettings, MoldRecipe, UndercutReport } from '../types'
import './fabricationChecks.css'

interface Edit { projectId: string | null; revisionId: string | null; epoch: number; fields: MoldFields; submitted: FabricationSettings | null }
interface Run { document: FabricationDocument; revisionId: string; recipe: MoldRecipe; job: HttpJob; intent: number }

export default function MoldRecipeEditor() {
  const state = useDocStore(state => state)
  const { projectId, revisionId, documentEpoch: epoch, fabricationSettings: settings, status, pendingEdits } = state
  const [draft, setDraft] = useState<Edit | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [busy, setBusy] = useState<'mold' | 'undercuts' | null>(null)
  const [result, setResult] = useState<{ run: Run; report: UndercutReport } | null>(null)
  const active = useRef<Run | null>(null)
  const intent = useRef(0)
  const editing = draft?.projectId === projectId ? draft : null
  const recipe = settings?.mold
  const fields = editing?.fields ?? moldFields(recipe)
  const stale = !!editing && (editing.revisionId !== revisionId || editing.epoch !== epoch)
  const saved = !!editing?.submitted?.mold && revisionId !== editing.revisionId && sameMoldRecipe(editing.submitted.mold, recipe)
  const unavailable = status !== 'connected' || !projectId || !revisionId || pendingEdits > 0 || projectBusy(state) || !!busy
  const visible = result && !editing && result.run.revisionId === revisionId && sameMoldRecipe(result.run.recipe, recipe) &&
    sameFabricationDocument(result.run.document, { ...state, epoch }) ? result.report : null
  let validated: MoldRecipe | null = null, issue: string | null = null
  try { validated = buildMoldRecipe(fields) } catch (caught) { issue = (caught as Error).message }

  useEffect(() => {
    if (saved && !pendingEdits) { setDraft(null); setError(null); setNotice('Mold recipe saved. Checks and downloads now use this input revision.') }
  }, [saved, pendingEdits])
  useEffect(() => {
    const unsubscribe = useDocStore.subscribe((next, previous) => {
      if (next.documentEpoch !== previous.documentEpoch || next.projectId !== previous.projectId || next.revisionId !== previous.revisionId ||
        next.status !== previous.status || next.nodes !== previous.nodes || next.rootId !== previous.rootId) {
        active.current?.job.cancel(); active.current = null
        setBusy(null); setResult(null); setError(null); setNotice(null)
      }
    })
    return () => { unsubscribe(); active.current?.job.cancel(); active.current = null }
  }, [])

  const update = (patch: Partial<MoldFields>) => {
    intent.current++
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
    const submitted = withMoldRecipe(settings, validated)
    if (useDocStore.getState().setFabricationSettings(submitted, revisionId)) {
      setDraft({ projectId, revisionId, epoch, fields, submitted }); setError(null); setNotice(null)
    }
  }
  const isCurrent = (run: Run) => {
    const latest = useDocStore.getState()
    return active.current === run && intent.current === run.intent && run.job.isCurrent() && run.revisionId === latest.revisionId &&
      sameMoldRecipe(run.recipe, latest.fabricationSettings?.mold) && sameFabricationDocument(run.document, { ...latest, epoch: latest.documentEpoch })
  }
  const runSaved = async (operation: 'mold' | 'undercuts') => {
    if (unavailable || editing || !recipe || !revisionId || !liveInputs()) return
    const latest = useDocStore.getState()
    if (!latest.rootId || !latest.mesh) return
    let run: Run | null = null
    try {
      const job = latest.beginHttpJob(operation)
      run = { document: { projectId, nodes: latest.nodes, rootId: latest.rootId, status, epoch }, revisionId, recipe, job, intent: intent.current }
      active.current = run; setBusy(operation); setError(null); setNotice(null); setResult(null)
      const response = await projectResponse(job, operation === 'mold' ? 'mold-recipe' : 'undercuts', operation === 'mold' ? {} : moldUndercutRequest(recipe))
      if (operation === 'mold') {
        if (isCurrent(run)) {
          await downloadProjectBlob(job, response, `${job.projectId}_mold.zip`)
          if (isCurrent(run)) setNotice('Mold ZIP downloaded with the saved recipe, input revision and file manifest. Inspect the geometry and validate manufacturing fit before use.')
        }
      } else {
        const report = await response.json() as UndercutReport
        if (!report || typeof report.summary !== 'string' || typeof report.isMoldable !== 'boolean' ||
          !Number.isFinite(report.fraction) || report.fraction < 0 || report.fraction > 1) throw new Error('The undercut response is incomplete. Run the check again.')
        if (isCurrent(run)) setResult({ run, report })
      }
    } catch (caught) {
      if (!run || isCurrent(run)) setError(caught instanceof Error ? caught.message : String(caught))
    } finally {
      if (run && active.current === run) { active.current = null; setBusy(null) }
      run?.job.finish()
    }
  }
  const axes = planeAxes(fields.axis)
  const updateChannel = (index: number, patch: Partial<ChannelFields>) => update({ channels: fields.channels.map((channel, at) => at === index ? { ...channel, ...patch } : channel) })
  const numberInput = (key: keyof Omit<MoldFields, 'pins' | 'channels' | 'axis' | 'compensationEnabled' | 'compensationKind' | 'compensationPercent' | 'compensationCenter'>, label: string) => <label>
    <span>{label}</span><input aria-label={label} type="number" step={key === 'resolution' ? '1' : 'any'} value={fields[key]} onChange={event => update({ [key]: event.target.value })} />
  </label>
  return <div className="fabrication-checks mold-recipe"><section aria-labelledby="mold-recipe-title">
    <h3 id="mold-recipe-title">Saved mold recipe</h3>
    <p>Save the parting plane, block size, pin positions, optional straight channels and cure compensation, then check or export this recipe. Saving preserves your separate draft-check settings and is included in Undo, checkpoints and variants.</p>
    {!recipe && <p>No mold recipe has been saved. The proposed defaults below must be saved before checking or exporting.</p>}
    {recipe && <p className="fabrication-checks-hint">Saved input revision: <code>{revisionId}</code>. {editing ? 'You have unsaved recipe edits.' : 'Checks and exports use the saved recipe.'}</p>}
    <fieldset disabled={unavailable || stale}>
      <label><span>Mold parting axis</span><select aria-label="Mold parting axis" value={fields.axis} onChange={event => update({ axis: event.target.value as MoldRecipe['axis'] })}>
        {['x', 'y', 'z'].map(axis => <option key={axis} value={axis}>{axis}</option>)}
      </select></label>
      {numberInput('position', 'Mold parting position (mm)')}
      {numberInput('wall', 'Mold block wall (mm)')}
      {numberInput('offset', 'Cavity offset (mm)')}
      <p className="fabrication-checks-hint">Cavity offset is a signed implicit-field offset; the physical surface distance can differ for general shapes. It is applied after any percentage compensation below. These values are uncalibrated user inputs.</p>
      <details open={fields.compensationEnabled}><summary>Percentage cure compensation</summary>
        <label className="mold-compensation-toggle"><input type="checkbox" aria-label="Enable mold cure compensation" checked={fields.compensationEnabled}
          onChange={event => update({ compensationEnabled: event.target.checked })} /><span>Enable mold cure compensation</span></label>
        {fields.compensationEnabled && <>
          <label><span>Shrinkage convention</span><select aria-label="Mold shrinkage convention" value={fields.compensationKind}
            onChange={event => update({ compensationKind: event.target.value as MoldFields['compensationKind'] })}>
            <option value="">Choose the stated convention</option><option value="linear">Linear</option><option value="volumetric">Volumetric</option>
          </select></label>
          <label><span>Cure shrinkage (%)</span><input aria-label="Mold cure shrinkage (%)" type="number" step="any" value={fields.compensationPercent}
            onChange={event => update({ compensationPercent: event.target.value })} /></label>
          {(['x', 'y', 'z'] as const).map((axis, index) => <label key={axis}><span>Compensation centre {axis} (mm)</span>
            <input aria-label={`Compensation centre ${axis} (mm)`} type="number" step="any" value={fields.compensationCenter[index]}
              onChange={event => update({ compensationCenter: fields.compensationCenter.map((value, at) => at === index ? event.target.value : value) as [string, string, string] })} />
          </label>)}
          <p>Enter the percentage convention and all three world coordinates explicitly. Linear values are supported from 0% to 5%; volumetric values must be below 100%. These are tool input limits, not evidence of physical accuracy.</p>
        </>}
        <p>Assumes free isotropic shrinkage; physical calibration is unknown. The export enlarges only the cast-part field about the entered centre before the cavity offset. The parting plane, pins, channels, wall thickness and clearances stay at their saved world positions and dimensions. Connectivity and fit must be checked again. Positive compensation with declared rigid inserts is currently refused because constrained shrinkage is not modeled; zero or disabled compensation retains the existing insert workflow.</p>
        <p>The viewport and construction guides remain nominal and do not show the enlarged cavity. The separate Check undercuts button also samples the nominal part. Inspect the exported core and cavity and their manifest before use. The separate compensated part STL export remains available below.</p>
      </details>
      <details><summary>Registration pins ({fields.pins.length} / 32)</summary>
        <p>Pins straddle the {fields.axis} = {fields.position || '…'} mm plane and point along {fields.axis}. Half the entered total height projects across the parting plane into the other half. Enter their {axes.join(' and ')} coordinates. Changing the axis reinterprets these coordinates in the newly labelled plane.</p>
        {numberInput('pinRadius', 'Pin radius (mm)')}{numberInput('pinHeight', 'Pin total height (mm)')}{numberInput('pinClearance', 'Pin socket clearance (mm)')}
        {fields.pins.map((pin, index) => <fieldset className="mold-pin" key={index}><legend>Pin {index + 1}</legend>
          {axes.map((axis, coordinate) => <label key={coordinate}><span>{axis} position (mm)</span>
            <input aria-label={`Pin ${index + 1} ${axis} position (mm)`} type="number" step="any" value={pin[coordinate]} onChange={event => update({
              pins: fields.pins.map((entry, at) => at === index ? entry.map((value, i) => i === coordinate ? event.target.value : value) as [string, string] : entry),
            })} /></label>)}
          <button type="button" disabled={unavailable || stale} onClick={() => update({ pins: fields.pins.filter((_, at) => at !== index) })}>Remove pin {index + 1}</button>
        </fieldset>)}
        <button type="button" disabled={unavailable || stale || fields.pins.length >= 32} onClick={() => update({ pins: [...fields.pins, ['', '']] })}>Add registration pin</button>
        <p>No pin locations are chosen automatically. Place pins in the mold wall, away from the part cavity, and inspect the exported halves. Placement, printed fit and assembly are not validated; positive clearance is not proof of a fit.</p>
      </details>
      <details><summary>Manual sprues and vents ({fields.channels.length} / 32)</summary>
        <p>Each channel cuts a straight cylinder from both mold halves. Enter its centre in world x, y, z coordinates in mm, independent of the parting plane. The total length extends equally in both directions along the channel axis. Sprue or vent records your intended purpose; neither flow nor connection to the cavity or outside is checked.</p>
        {fields.channels.map((channel, index) => <fieldset className="mold-pin" key={channel.id}><legend>Channel {index + 1}</legend>
          <label><span>Label (optional, 80 characters)</span><input aria-label={`Channel ${index + 1} label`} value={channel.label} onChange={event => updateChannel(index, { label: event.target.value })} /></label>
          <label><span>Purpose</span><select aria-label={`Channel ${index + 1} purpose`} value={channel.role} onChange={event => updateChannel(index, { role: event.target.value as ChannelFields['role'] })}>
            <option value="sprue">Sprue</option><option value="vent">Vent</option>
          </select></label>
          <label><span>Cylinder axis</span><select aria-label={`Channel ${index + 1} axis`} value={channel.axis} onChange={event => updateChannel(index, { axis: event.target.value as ChannelFields['axis'] })}>
            {['x', 'y', 'z'].map(axis => <option key={axis} value={axis}>{axis}</option>)}
          </select></label>
          {['x', 'y', 'z'].map((axis, coordinate) => <label key={axis}><span>Centre {axis} (mm)</span>
            <input aria-label={`Channel ${index + 1} centre ${axis} (mm)`} type="number" step="any" value={channel.center[coordinate]} onChange={event => updateChannel(index, { center: channel.center.map((value, at) => at === coordinate ? event.target.value : value) as [string, string, string] })} /></label>)}
          <label><span>Radius (mm)</span><input aria-label={`Channel ${index + 1} radius (mm)`} type="number" step="any" value={channel.radius} onChange={event => updateChannel(index, { radius: event.target.value })} /></label>
          <label><span>Total cylinder length (mm)</span><input aria-label={`Channel ${index + 1} total length (mm)`} type="number" step="any" value={channel.length} onChange={event => updateChannel(index, { length: event.target.value })} /></label>
          <button type="button" disabled={unavailable || stale} onClick={() => update({ channels: fields.channels.filter((_, at) => at !== index) })}>Remove channel {index + 1}</button>
        </fieldset>)}
        <button type="button" disabled={unavailable || stale || fields.channels.length >= 32} onClick={() => update({ channels: [...fields.channels, newChannelFields()] })}>Add manual channel</button>
        <p>No channel geometry is chosen automatically. Save explicit coordinates and dimensions, then turn on <strong>Mold construction guides</strong> beside the viewport. Guides show saved inputs only. Inspect the exported halves: channel sizing, connectivity, casting flow, trapped air and release remain unvalidated.</p>
      </details>
      <details><summary>Mold export settings</summary>
        {numberInput('resolution', 'Mold samples per axis (8–96)')}{numberInput('seatClearance', 'Insert seat clearance (mm)')}
        <p>Resolution 8–96, at most 32 pins and 32 channels limit interactive work. Small pins, sockets, channels or walls can be missed by the mesh. Insert seat clearance is an unmeasured fit allowance, separate from the cavity offset.</p>
      </details>
    </fieldset>
    {issue && <p className="fabrication-checks-error" role="alert">{issue} Saved settings have not changed.</p>}
    {stale && !saved && <p className="fabrication-checks-error" role="alert">The design, active variant or connection changed while you were editing. Your text is retained. Reload the saved mold recipe before applying.</p>}
    {editing?.submitted && !pendingEdits && !saved && state.errorMessage && <p className="fabrication-checks-error" role="alert">Mold recipe was not saved: {state.errorMessage}</p>}
    <button type="button" className="export-button" disabled={unavailable || stale || !!issue || (!!recipe && !editing)} onClick={save}>
      {editing?.submitted && pendingEdits ? 'Saving mold recipe…' : 'Save mold recipe'}
    </button>
    {editing && <button type="button" disabled={pendingEdits > 0 || status !== 'connected'} onClick={() => { intent.current++; setDraft(null); setError(null); setNotice(null); setResult(null) }}>Reload saved mold recipe</button>}
    <button type="button" className="export-button" disabled={unavailable || !!editing || !recipe || !state.rootId || !state.mesh} onClick={() => void runSaved('undercuts')}>
      {busy === 'undercuts' ? 'Checking undercuts…' : 'Check undercuts'}
    </button>
    {visible && <div className="fabrication-checks-result warning" role="status"><strong>Nominal undercut sampling</strong><p>{visible.summary}</p>
      <p>This samples the nominal part along the saved mold axis, without percentage compensation. It does not validate pin placement, fit or physical mold release.</p><p>Input revision: <code>{revisionId}</code></p></div>}
    <button type="button" className="export-button" disabled={unavailable || !!editing || !recipe || !state.rootId || !state.mesh} onClick={() => void runSaved('mold')}>
      {busy === 'mold' ? 'Building mold…' : 'Download mold halves (zip)'}
    </button>
    <p className="fabrication-checks-hint">The ZIP includes core and cavity STLs constructed from the saved recipe, its compensation basis, undercut/insert-seat notes and a manifest tied to this input revision. It is not a complete manufacturing package or release certificate.</p>
    {notice && <p role="status">{notice}</p>}{error && <p className="fabrication-checks-error" role="alert">{error}</p>}
  </section></div>
}
