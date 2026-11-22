import { useEffect, useRef, useState } from 'react'
import { compareRevisions, listRevisions, revisionSourceUrl, saveRevision } from '../api'
import { projectBusy, useDocStore } from '../store'
import type { RevisionComparison, RevisionList } from '../types'

interface Context { projectId: string; revisionId: string; epoch: number }
interface Compared { context: Context; base: string; target: string; result: RevisionComparison }

function dateLabel(value: string) {
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString()
}

function changeValue(present: boolean, value: unknown) {
  return present ? JSON.stringify(value, null, 2) ?? String(value) : 'Not present'
}

function invalidateRequests(...counters: { current: number }[]) {
  // Invalidation advances each live counter; copying its number would miss later requests.
  for (const counter of counters) counter.current++
}

export default function RevisionHistoryPanel() {
  const projectId = useDocStore((state) => state.projectId)
  const revisionId = useDocStore((state) => state.revisionId)
  const epoch = useDocStore((state) => state.documentEpoch)
  const status = useDocStore((state) => state.status)
  const pendingEdits = useDocStore((state) => state.pendingEdits)
  const busy = useDocStore(projectBusy)
  const storeError = useDocStore((state) => state.errorMessage)
  const restoreRevision = useDocStore((state) => state.restoreRevision)
  const [history, setHistory] = useState<{ context: Context; result: RevisionList } | null>(null)
  const [selection, setSelection] = useState<{ projectId: string; base: string; target: string } | null>(null)
  const [comparison, setComparison] = useState<Compared | null>(null)
  const [name, setName] = useState('')
  const [refresh, setRefresh] = useState(0)
  const [loading, setLoading] = useState<Context | null>(null)
  const [saving, setSaving] = useState<Context | null>(null)
  const [comparing, setComparing] = useState<Context | null>(null)
  const [restoring, setRestoring] = useState<Context | null>(null)
  const [error, setError] = useState<{ projectId: string; message: string } | null>(null)
  const [notice, setNotice] = useState<{ projectId: string; message: string } | null>(null)
  const alive = useRef(true)
  const listRequest = useRef(0)
  const compareRequest = useRef(0)
  const saveRequest = useRef(0)

  useEffect(() => {
    alive.current = true
    return () => { alive.current = false; invalidateRequests(listRequest, compareRequest, saveRequest) }
  }, [])
  useEffect(() => { setName('') }, [projectId])

  const current = (context: Context) => {
    const latest = useDocStore.getState()
    return alive.current && latest.projectId === context.projectId && latest.revisionId === context.revisionId &&
      latest.documentEpoch === context.epoch && latest.status === 'connected' && latest.pendingEdits === 0
  }
  const matching = (context: Context | null) => !!context && context.projectId === projectId &&
    context.revisionId === revisionId && context.epoch === epoch
  const context = (): Context | null => projectId && revisionId ? { projectId, revisionId, epoch } : null

  useEffect(() => {
    const ticket = ++listRequest.current
    if (!projectId || !revisionId || status !== 'connected' || pendingEdits > 0) return
    const captured = { projectId, revisionId, epoch }
    setLoading(captured)
    setError(null)
    listRevisions(projectId).then((result) => {
      if (ticket !== listRequest.current || !current(captured)) return
      if (result.revision_id !== captured.revisionId) throw new Error('The design changed while loading history. Wait for the current design, then refresh history.')
      setHistory({ context: captured, result })
    }).catch((failure) => {
      if (ticket === listRequest.current && current(captured)) setError({ projectId, message: `Could not load saved checkpoints: ${failure instanceof Error ? failure.message : String(failure)}` })
    }).finally(() => {
      if (alive.current && ticket === listRequest.current) setLoading(null)
    })
    return () => { invalidateRequests(listRequest) }
    // Requests are tied to this exact project/input context; current() rereads it before accepting a response.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, revisionId, epoch, status, pendingEdits, refresh])

  useEffect(() => {
    if (!restoring || pendingEdits > 0) return
    if (restoring.projectId !== projectId || status !== 'connected') { setRestoring(null); return }
    if (storeError) {
      setError({ projectId: restoring.projectId, message: `Restore did not finish: ${storeError}` })
      setRestoring(null)
    } else if (revisionId !== restoring.revisionId) {
      setNotice({ projectId: restoring.projectId, message: 'The current design has updated. Its revision and saved checkpoints are shown below.' })
      setRestoring(null)
    }
  }, [restoring, pendingEdits, projectId, status, revisionId, storeError])

  const entries = history?.context.projectId === projectId ? history.result.revisions : []
  const listIsCurrent = matching(history?.context ?? null)
  const selected = selection?.projectId === projectId ? selection : null
  const base = entries.some((entry) => entry.id === selected?.base) ? selected!.base : entries[0]?.id ?? ''
  const target = selected?.target && (selected.target === 'current' || entries.some((entry) => entry.id === selected.target)) ? selected.target : 'current'
  const selectedRevision = entries.find((entry) => entry.id === base)
  const displayed = comparison?.context.projectId === projectId ? comparison : null
  const comparisonIsCurrent = !!displayed && matching(displayed.context) && displayed.base === base && displayed.target === target && status === 'connected' && pendingEdits === 0
  const savingHere = matching(saving)
  const comparingHere = matching(comparing)
  const restoringHere = restoring?.projectId === projectId
  const ready = status === 'connected' && !!projectId && !!revisionId && pendingEdits === 0
  const mutationBlocked = !ready || busy || savingHere || !!restoringHere

  const select = (nextBase: string, nextTarget: string) => {
    if (!projectId) return
    compareRequest.current++
    setComparing(null)
    setComparison(null)
    setSelection({ projectId, base: nextBase, target: nextTarget })
    setError(null)
    setNotice(null)
  }

  const save = async () => {
    const captured = context()
    if (!captured || mutationBlocked || !current(captured) || projectBusy(useDocStore.getState())) return
    const title = name.trim()
    const hasControlCharacter = Array.from(name).some((character) => {
      const point = character.codePointAt(0)!
      return point < 32 || (point >= 127 && point <= 159)
    })
    if (!title || hasControlCharacter) {
      setError({ projectId: captured.projectId, message: 'Give this checkpoint a name without control characters.' })
      return
    }
    const ticket = ++saveRequest.current
    setSaving(captured)
    setError(null)
    setNotice(null)
    try {
      const saved = await saveRevision(captured.projectId, title, captured.revisionId)
      if (ticket !== saveRequest.current || !current(captured)) return
      if (saved.source_revision_id !== captured.revisionId) throw new Error('The saved checkpoint does not match the requested input revision. Refresh history to inspect it.')
      setName('')
      setSelection({ projectId: captured.projectId, base: saved.id, target: 'current' })
      setComparison(null)
      compareRequest.current++
      setComparing(null)
      setNotice({ projectId: captured.projectId, message: `Saved “${saved.name}”. The current design and its results are unchanged.` })
      setRefresh((value) => value + 1)
    } catch (failure) {
      if (ticket === saveRequest.current && current(captured)) setError({ projectId: captured.projectId, message: `Checkpoint was not saved: ${failure instanceof Error ? failure.message : String(failure)}` })
    } finally {
      if (alive.current && ticket === saveRequest.current) setSaving(null)
    }
  }

  const compare = async () => {
    const captured = context()
    if (!captured || !ready || !listIsCurrent || !base || savingHere || restoringHere || !current(captured)) return
    const ticket = ++compareRequest.current
    setComparing(captured)
    setComparison(null)
    setError(null)
    try {
      const result = await compareRevisions(captured.projectId, base, target)
      if (ticket !== compareRequest.current || !current(captured)) return
      if (result.revision_id !== captured.revisionId || result.base.id !== base || result.target.id !== target) {
        throw new Error('This comparison no longer matches the selected checkpoints and current design. Refresh history and compare again.')
      }
      setComparison({ context: captured, base, target, result })
    } catch (failure) {
      if (ticket === compareRequest.current && current(captured)) setError({ projectId: captured.projectId, message: `Could not compare checkpoints: ${failure instanceof Error ? failure.message : String(failure)}` })
    } finally {
      if (alive.current && ticket === compareRequest.current) setComparing(null)
    }
  }

  const restore = () => {
    const latest = useDocStore.getState()
    if (!displayed || !comparisonIsCurrent || target !== 'current' || mutationBlocked ||
      !current(displayed.context) || projectBusy(latest)) {
      if (projectId) setError({ projectId, message: 'The design or comparison changed. Compare this checkpoint with Current design again before restoring.' })
      return
    }
    setError(null)
    setNotice(null)
    if (restoreRevision(displayed.base, displayed.context.revisionId)) setRestoring(displayed.context)
    else setError({ projectId: displayed.context.projectId, message: useDocStore.getState().errorMessage ?? 'Restore was not started. Refresh the design and compare again.' })
  }

  return <details className="revision-history">
    <summary><svg className="record-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.25" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M4 6v5h5M4 11a8 8 0 1 1 2 7M12 7v5l3 2" /></svg><span>Saved revisions <small>Checkpoints, comparison & restore</small></span></summary>
    <div className="revision-history-content">
      <p>Keep named checkpoints of the feature tree, design brief and saved fabrication settings. These snapshots are separate from editable design variants and exclude calculation results and fitted material records. Variants are not merged automatically.</p>
      <p className="design-brief-revision">Current input revision: <code>{revisionId ?? 'Unavailable — reconnect to load the design'}</code></p>
      <div className="revision-history-save">
        <label><span>Checkpoint name</span><input value={name} placeholder="For example, wider hull before ballast" disabled={mutationBlocked} onChange={(event) => setName(event.target.value)} /></label>
        <button disabled={mutationBlocked || !name.trim()} onClick={save}>{savingHere ? 'Saving checkpoint…' : 'Save current as checkpoint'}</button>
      </div>
      <p>Saving a checkpoint keeps current results. Restoring changes the inputs and clears outdated results.</p>
      <button disabled={!ready || matching(loading) || savingHere || !!restoringHere} onClick={() => setRefresh((value) => value + 1)}>Refresh history</button>
      <small className="revision-history-refresh-note">Refresh to see checkpoints saved by another viewer.</small>
      {matching(loading) && <p role="status">Loading saved checkpoints…</p>}
      {status !== 'connected' && <p role="status">Reconnect to load, compare or restore saved revisions.</p>}
      {pendingEdits > 0 && <p role="status">Waiting for the current design update to finish.</p>}
      {busy && <p role="status">Wait for the project calculation to finish or cancel it before saving or restoring a checkpoint.</p>}
      {error?.projectId === projectId && <div className="design-brief-warning" role="alert"><p>{error.message}</p>
        <p>Refresh history to retry. If stored history cannot be read, <a href={`/projects/${encodeURIComponent(projectId!)}/source`} download>download the original project source</a> before repairing a copy or opening it with a compatible version.</p>
      </div>}
      {notice?.projectId === projectId && <p role="status">{notice.message}</p>}
      {listIsCurrent && !entries.length && <p>No saved checkpoints yet. Give this version a name above to keep it.</p>}
      {entries.length > 0 && <>
        <div className="revision-history-selectors">
          <label><span>Saved checkpoint</span><select value={base} disabled={!ready || savingHere || !!restoringHere} onChange={(event) => select(event.target.value, target)}>
            {entries.map((entry) => <option key={entry.id} value={entry.id}>{entry.name}{entry.automatic ? ' · automatic backup' : ''} · {entry.id}</option>)}
          </select></label>
          <label><span>Compare with</span><select value={target} disabled={!ready || savingHere || !!restoringHere} onChange={(event) => select(base, event.target.value)}>
            <option value="current">Current design</option>
            {entries.map((entry) => <option key={entry.id} value={entry.id}>{entry.name} · {entry.id}</option>)}
          </select></label>
        </div>
        {selectedRevision && <div className="revision-history-metadata">
          <strong>{selectedRevision.name}</strong>
          <p>{selectedRevision.automatic ? 'Automatic backup before a restore' : 'Named checkpoint'} · <time dateTime={selectedRevision.created_at}>{dateLabel(selectedRevision.created_at)}</time></p>
          <p>Checkpoint ID: <code>{selectedRevision.id}</code><br />Saved input revision: <code>{selectedRevision.source_revision_id}</code></p>
          <a href={revisionSourceUrl(projectId!, selectedRevision.id)} download>Download selected checkpoint JSON</a>
        </div>}
        <button disabled={!ready || !listIsCurrent || comparingHere || savingHere || !!restoringHere} onClick={compare}>{comparingHere ? 'Comparing…' : 'Compare selected revisions'}</button>
      </>}
      {displayed && <section className="revision-history-comparison" aria-label="Revision comparison">
        <h3>{displayed.result.base.name} → {displayed.result.target.name}</h3>
        <p>Changes from the saved checkpoint to the comparison target. Paths identify individual document fields; array values are shown in full.</p>
        {!comparisonIsCurrent && <p className="design-brief-warning" role="status">This comparison is outdated. The current design changed; compare again before restoring.</p>}
        <p>{displayed.result.changes.length} changed field{displayed.result.changes.length === 1 ? '' : 's'}.</p>
        {displayed.result.changes.length === 0 ? <p>The saved design inputs match. A restore still creates a new current input revision.</p> :
          <div className="revision-history-diff"><table><thead><tr><th>Field path</th><th>Saved checkpoint</th><th>Comparison target</th></tr></thead>
            <tbody>{displayed.result.changes.map((change, index) => <tr key={`${change.path}-${index}`}>
              <th scope="row"><code>{change.path}</code></th>
              <td><pre>{changeValue(change.before_present, change.before)}</pre></td>
              <td><pre>{changeValue(change.after_present, change.after)}</pre></td>
            </tr>)}</tbody></table></div>}
        <div className="revision-history-restore">
          <strong>Restore “{displayed.result.base.name}” as the current design</strong>
          <p>This replaces current features, the brief and saved fabrication settings, creates a fresh input revision and clears results. First, the server saves an automatic checkpoint of the current design inputs. Local unapplied form text is not included. The original saved checkpoint is kept.</p>
          {target !== 'current' && <p>Compare with Current design to review what will be replaced before restoring.</p>}
          <button disabled={mutationBlocked || !comparisonIsCurrent || target !== 'current'} onClick={restore}>{restoringHere ? 'Restoring checkpoint…' : 'Restore selected checkpoint'}</button>
        </div>
      </section>}
    </div>
  </details>
}
