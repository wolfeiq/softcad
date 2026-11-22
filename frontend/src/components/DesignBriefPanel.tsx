import { useEffect, useState } from 'react'
import { describeOptions, type DescribeOptions, type DescribeOption } from '../api'
import { projectBusy, useDocStore } from '../store'
import type { DesignBrief } from '../types'

interface BriefFields {
  morphology: string
  environment: string
  fabrication: string
  tether: string
  tetherLength: string
  water: string
  depth: string
  current: [string, string, string]
  mission: string
  notes: string
  targets: Record<string, { value: string; unit: string }>
}

function fieldsFromBrief(brief: DesignBrief | null): BriefFields {
  return {
    morphology: brief?.morphology ?? '', environment: brief?.environment ?? '',
    fabrication: brief?.fabrication ?? '', tether: brief?.tether == null ? '' : String(brief.tether),
    tetherLength: brief?.tether_length_m?.toString() ?? '', water: brief?.water ?? '',
    depth: brief?.depth_m?.toString() ?? '',
    current: brief?.current_m_s ? brief.current_m_s.map(String) as [string, string, string] : ['', '', ''],
    mission: brief?.mission_duration_s?.toString() ?? '', notes: brief?.notes ?? '',
    targets: Object.fromEntries(Object.entries(brief?.targets ?? {}).sort(([a], [b]) => a.localeCompare(b))
      .map(([key, target]) => [key, { value: String(target.value), unit: target.unit }])),
  }
}

function buildBrief(fields: BriefFields): DesignBrief {
  const optional = (value: string, label: string, nonnegative = false) => {
    if (!value.trim()) return null
    const number = Number(value)
    if (!Number.isFinite(number) || (nonnegative && number < 0)) {
      throw new Error(`${label} must be a finite number${nonnegative ? ', zero or greater' : ''}, or left blank.`)
    }
    return number
  }
  const current = fields.current.map((value) => optional(value, 'Current velocity'))
  if (current.some((value) => value !== null) && current.some((value) => value === null)) {
    throw new Error('Enter all three current components, including zero, or leave all three blank.')
  }
  return {
    schema_version: 1,
    morphology: fields.morphology || null, environment: fields.environment || null,
    fabrication: fields.fabrication || null,
    tether: fields.tether === '' ? null : fields.tether === 'true',
    tether_length_m: optional(fields.tetherLength, 'Tether length', true),
    water: fields.water === 'fresh' || fields.water === 'sea' ? fields.water : null,
    depth_m: optional(fields.depth, 'Operating depth', true),
    current_m_s: current[0] === null ? null : current as [number, number, number],
    mission_duration_s: optional(fields.mission, 'Mission duration', true),
    notes: fields.notes,
    targets: Object.fromEntries(Object.entries(fields.targets).flatMap(([key, target]) => {
      const value = optional(target.value, key.replaceAll('_', ' '))
      return value === null ? [] : [[key, { value, unit: target.unit }]]
    })),
  }
}

interface Draft {
  fields: BriefFields
  projectId: string | null
  revisionId: string | null
  epoch: number
  submitted: DesignBrief | null
}

function Choices({ options, value }: { options: DescribeOption[]; value: string }) {
  return <>
    <option value="">Not specified</option>
    {value && !options.some((option) => option.key === value) && <option value={value}>{value} (saved value)</option>}
    {options.map((option) => <option key={option.key} value={option.key}>{option.key.replaceAll('_', ' ')}</option>)}
  </>
}

export default function DesignBriefPanel() {
  const brief = useDocStore((state) => state.brief)
  const revisionId = useDocStore((state) => state.revisionId)
  const projectId = useDocStore((state) => state.projectId)
  const epoch = useDocStore((state) => state.documentEpoch)
  const status = useDocStore((state) => state.status)
  const pendingEdits = useDocStore((state) => state.pendingEdits)
  const busy = useDocStore(projectBusy)
  const setBrief = useDocStore((state) => state.setBrief)
  const saveError = useDocStore((state) => state.errorMessage)
  const [options, setOptions] = useState<DescribeOptions | null>(null)
  const [optionsError, setOptionsError] = useState(false)
  const [attempt, setAttempt] = useState(0)
  const [draft, setDraft] = useState<Draft | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    describeOptions().then((value) => { if (active) { setOptions(value); setOptionsError(false) } })
      .catch(() => { if (active) setOptionsError(true) })
    return () => { active = false }
  }, [attempt])

  const saved = !!draft?.submitted && !pendingEdits &&
    JSON.stringify(fieldsFromBrief(draft.submitted)) === JSON.stringify(fieldsFromBrief(brief))
  useEffect(() => {
    if (saved) { setDraft(null); setNotice('Brief saved.') }
  }, [saved])
  const editing = draft && !saved ? draft : null
  const fields = editing?.fields ?? fieldsFromBrief(brief)
  const changedElsewhere = !!editing && (editing.projectId !== projectId || editing.revisionId !== revisionId || editing.epoch !== epoch)
  const unavailable = status !== 'connected' || !revisionId || pendingEdits > 0 || busy
  const update = (patch: Partial<BriefFields>) => {
    setError(null)
    setNotice(null)
    setDraft({ fields: { ...fields, ...patch }, projectId: editing?.projectId ?? projectId,
      revisionId: editing?.revisionId ?? revisionId, epoch: editing?.epoch ?? epoch, submitted: null })
  }
  const save = () => {
    const latest = useDocStore.getState()
    if (!editing || unavailable || changedElsewhere || latest.projectId !== editing.projectId ||
      latest.revisionId !== editing.revisionId || latest.documentEpoch !== editing.epoch ||
      latest.status !== 'connected' || latest.pendingEdits > 0 || projectBusy(latest)) {
      setError('The design changed or is unavailable. Reload the saved brief before applying your edits.')
      return
    }
    try {
      const value = buildBrief(fields)
      setBrief(value)
      setDraft({ ...editing, submitted: value })
      setError(null)
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : String(failure))
    }
  }
  const targets = [...(options?.targets ?? []), ...Object.entries(fields.targets)
    .filter(([key]) => !options?.targets.some((target) => target.key === key))
    .map(([key, target]) => ({ key, unit: target.unit }))]

  return <details className="design-brief">
    <summary><svg className="record-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.25" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M6 3h12v18H6ZM9 7h6M9 11h6M9 15h3" /></svg><span>Design brief <small>Requirements & environment</small></span>
      <span className="design-brief-summary-status">{pendingEdits ? 'Saving design…' : editing ? 'Unsaved edits' : brief ? 'Saved' : 'Not specified'}</span></summary>
    <div className="design-brief-content">
      <p>Save what this design should do. Requirements are not achieved results. Applying the brief preserves the geometry and makes a new input revision.</p>
      <p className="design-brief-revision">Input revision: <code>{revisionId ?? 'Unavailable — connect to a saved design'}</code></p>
      {!brief && <p>Older designs have no saved brief. Blank fields mean unknown; no operating conditions have been inferred from the shape.</p>}
      {optionsError && <p role="alert">Could not load the available design options. <button onClick={() => setAttempt((value) => value + 1)}>Retry options</button></p>}
      {!options && !optionsError && <p role="status">Loading design options…</p>}
      {changedElsewhere && !pendingEdits && <div className="design-brief-warning" role="alert">
        The design changed while you were editing. Your unsaved text is still shown. Reload the saved brief before editing this revision.
      </div>}
      <fieldset disabled={unavailable || changedElsewhere}>
        <div className="design-brief-grid">
          {(['morphology', 'environment', 'fabrication'] as const).map((key) => <label key={key}>
            <span>{{ morphology: 'Body type', environment: 'Environment', fabrication: 'Fabrication route' }[key]}</span>
            <select value={fields[key]} disabled={!options} onChange={(event) => update({ [key]: event.target.value })}>
              <Choices value={fields[key]} options={options?.[key === 'morphology' ? 'morphologies' : key === 'environment' ? 'environments' : 'fabrication'] ?? []} />
            </select>
          </label>)}
          <label><span>Tether</span><select value={fields.tether} onChange={(event) => update({ tether: event.target.value })}>
            <option value="">Not specified</option><option value="true">Tethered</option><option value="false">Untethered</option>
          </select></label>
          <label><span>Tether length (m)</span><input type="number" min="0" step="any" value={fields.tetherLength} placeholder="Not specified" onChange={(event) => update({ tetherLength: event.target.value })} /></label>
          <label><span>Water for static checks</span><select value={fields.water} onChange={(event) => update({ water: event.target.value })}>
            <option value="">Not specified</option><option value="fresh">Fresh water</option><option value="sea">Sea water</option>
          </select></label>
          <label><span>Operating depth (m)</span><input type="number" min="0" step="any" value={fields.depth} placeholder="Not specified" onChange={(event) => update({ depth: event.target.value })} /></label>
          <label><span>Mission duration (s)</span><input type="number" min="0" step="any" value={fields.mission} placeholder="Not specified" onChange={(event) => update({ mission: event.target.value })} /></label>
          {(['X', 'Y', 'Z'] as const).map((axis, index) => <label key={axis}><span>Current {axis} (m/s)</span>
            <input type="number" step="any" value={fields.current[index]} placeholder="Not specified" onChange={(event) => update({ current: fields.current.map((value, i) => i === index ? event.target.value : value) as [string, string, string] })} />
          </label>)}
        </div>
        <p className="design-brief-note">Saved water and depth supply defaults for the static swimmer checks. Current, mission duration and tether details are recorded requirements; they do not add fluid motion, endurance or tether physics to those checks.</p>
        <details className="design-brief-targets"><summary>Target requirements ({Object.values(fields.targets).filter((target) => target.value.trim()).length} stated)</summary>
          <p>Leave blank to omit a target. Values keep the units shown. Saving a target does not verify that the design meets it.</p>
          <div className="design-brief-grid">{targets.map((target) => {
            const current = fields.targets[target.key]
            const unit = current?.unit ?? target.unit ?? ''
            return <label key={target.key}><span>{target.key.replaceAll('_', ' ')} ({unit})</span>
              <input type="number" step="any" value={current?.value ?? ''} placeholder="Not specified" onChange={(event) => update({ targets: { ...fields.targets, [target.key]: { value: event.target.value, unit } } })} />
            </label>
          })}</div>
        </details>
        <label className="design-brief-notes"><span>Design notes</span><textarea value={fields.notes} rows={3} onChange={(event) => update({ notes: event.target.value })} /></label>
      </fieldset>
      {error && <p className="design-brief-warning" role="alert">{error}</p>}
      {draft?.submitted && !pendingEdits && !saved && saveError && <p className="design-brief-warning" role="alert">Brief was not saved: {saveError}</p>}
      <div className="design-brief-actions">
        <button disabled={unavailable || changedElsewhere || !editing} onClick={save}>{draft?.submitted && pendingEdits ? 'Saving brief…' : 'Apply brief to this design'}</button>
        {editing && <button disabled={pendingEdits > 0 || status !== 'connected'} onClick={() => { setDraft(null); setError(null); setNotice(null) }}>Reload saved brief</button>}
        {notice && <span role="status">{notice}</span>}
      </div>
      {status !== 'connected' && <p role="status">Reconnect to load or save this brief.</p>}
      {busy && <p role="status">Wait for the project calculation to finish or cancel it before changing the brief.</p>}
    </div>
  </details>
}
