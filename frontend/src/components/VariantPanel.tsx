import { useEffect, useRef, useState } from 'react'
import { compareRevisions, compareVariants, listRevisions, listVariants, variantSourceUrl } from '../api'
import { projectBusy, useDocStore } from '../store'
import type { RevisionComparison, RevisionList, VariantComparison, VariantList } from '../types'

interface Context { projectId: string; revisionId: string; activeVariantId: string; epoch: number }
type Review = { context: Context; selected: string } & (
  { kind: 'variant'; result: VariantComparison } | { kind: 'checkpoint'; result: RevisionComparison }
)

function invalidateRequests(...counters: { current: number }[]) {
  for (const counter of counters) counter.current++
}

function valueLabel(present: boolean, value: unknown) {
  return present ? JSON.stringify(value, null, 2) ?? String(value) : 'Not present'
}

function dateLabel(value: string) {
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString()
}

export default function VariantPanel() {
  const projectId = useDocStore((state) => state.projectId)
  const revisionId = useDocStore((state) => state.revisionId)
  const activeVariantId = useDocStore((state) => state.activeVariantId)
  const epoch = useDocStore((state) => state.documentEpoch)
  const status = useDocStore((state) => state.status)
  const pendingEdits = useDocStore((state) => state.pendingEdits)
  const busy = useDocStore(projectBusy)
  const storeError = useDocStore((state) => state.errorMessage)
  const createVariant = useDocStore((state) => state.createVariant)
  const switchVariant = useDocStore((state) => state.switchVariant)
  const [history, setHistory] = useState<{ context: Context; result: VariantList } | null>(null)
  const [checkpoints, setCheckpoints] = useState<{ context: Context; result: RevisionList } | null>(null)
  const [selection, setSelection] = useState<{ projectId: string; id: string } | null>(null)
  const [source, setSource] = useState<{ projectId: string; id: string } | null>(null)
  const [name, setName] = useState('')
  const [refresh, setRefresh] = useState(0)
  const [loading, setLoading] = useState<Context | null>(null)
  const [comparing, setComparing] = useState<Context | null>(null)
  const [review, setReview] = useState<Review | null>(null)
  const [operation, setOperation] = useState<{ context: Context; kind: 'create' | 'switch' } | null>(null)
  const [error, setError] = useState<{ projectId: string; message: string } | null>(null)
  const [checkpointError, setCheckpointError] = useState<{ projectId: string; message: string } | null>(null)
  const [notice, setNotice] = useState<{ projectId: string; message: string } | null>(null)
  const alive = useRef(true)
  const listRequest = useRef(0)
  const compareRequest = useRef(0)

  useEffect(() => {
    alive.current = true
    return () => { alive.current = false; invalidateRequests(listRequest, compareRequest) }
  }, [])
  useEffect(() => { setName('') }, [projectId])

  const current = (captured: Context) => {
    const latest = useDocStore.getState()
    return alive.current && latest.projectId === captured.projectId && latest.revisionId === captured.revisionId &&
      latest.activeVariantId === captured.activeVariantId && latest.documentEpoch === captured.epoch &&
      latest.status === 'connected' && latest.pendingEdits === 0
  }
  const matching = (captured: Context | null) => !!captured && captured.projectId === projectId &&
    captured.revisionId === revisionId && captured.activeVariantId === activeVariantId && captured.epoch === epoch
  const context = (): Context | null => projectId && revisionId && activeVariantId ? { projectId, revisionId, activeVariantId, epoch } : null

  useEffect(() => {
    const ticket = ++listRequest.current
    if (!projectId || !revisionId || !activeVariantId || status !== 'connected' || pendingEdits > 0) return
    const captured = { projectId, revisionId, activeVariantId, epoch }
    setLoading(captured)
    setError(null)
    setCheckpointError(null)
    Promise.allSettled([listVariants(projectId), listRevisions(projectId)]).then(([variants, saved]) => {
      if (ticket !== listRequest.current || !current(captured)) return
      if (variants.status === 'fulfilled') {
        if (variants.value.revision_id === captured.revisionId && variants.value.active_variant_id === captured.activeVariantId) {
          setHistory({ context: captured, result: variants.value })
        } else setError({ projectId, message: 'The design changed while loading variants. Refresh after the current design finishes loading.' })
      } else setError({ projectId, message: `Could not load variants: ${String(variants.reason?.message ?? variants.reason)}` })
      if (saved.status === 'fulfilled' && saved.value.revision_id === captured.revisionId) {
        setCheckpoints({ context: captured, result: saved.value })
      } else setCheckpointError({ projectId, message: saved.status === 'rejected'
        ? `Could not load starting checkpoints: ${String(saved.reason?.message ?? saved.reason)}`
        : 'Starting checkpoints were loaded for a different input revision. Refresh to try again.' })
    }).finally(() => {
      if (alive.current && ticket === listRequest.current) setLoading(null)
    })
    return () => { invalidateRequests(listRequest) }
    // Every reply is accepted only against the exact live project, input and connection epoch.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, revisionId, activeVariantId, epoch, status, pendingEdits, refresh])

  useEffect(() => {
    if (!operation || pendingEdits > 0) return
    if (operation.context.projectId !== projectId || status !== 'connected') { setOperation(null); return }
    if (storeError) {
      setError({ projectId: operation.context.projectId, message: `Variant change did not finish: ${storeError}` })
      setOperation(null)
    } else if (revisionId !== operation.context.revisionId) {
      setNotice({ projectId: operation.context.projectId, message: 'The current design has updated. Its active variant and saved inputs are shown below.' })
      setName('')
      setSource(null)
      setOperation(null)
    }
  }, [operation, pendingEdits, projectId, status, revisionId, storeError])

  const entries = history?.context.projectId === projectId ? history.result.variants : []
  const listIsCurrent = matching(history?.context ?? null)
  const savedEntries = checkpoints?.context.projectId === projectId ? checkpoints.result.revisions : []
  const checkpointsAreCurrent = matching(checkpoints?.context ?? null)
  const selectedId = selection?.projectId === projectId && entries.some((entry) => entry.id === selection.id)
    ? selection.id : entries.find((entry) => entry.id !== activeVariantId)?.id ?? entries[0]?.id ?? ''
  const selected = entries.find((entry) => entry.id === selectedId)
  const active = entries.find((entry) => entry.id === activeVariantId)
  const sourceId = source?.projectId === projectId ? source.id : 'current'
  const sourceExists = sourceId === 'current' || (checkpointsAreCurrent && savedEntries.some((entry) => entry.id === sourceId))
  const displayed = review?.context.projectId === projectId ? review : null
  const ready = status === 'connected' && !!projectId && !!revisionId && !!activeVariantId && pendingEdits === 0
  const operatingHere = operation?.context.projectId === projectId
  const mutationBlocked = !ready || busy || !!operatingHere
  const reviewIsCurrent = !!displayed && matching(displayed.context) && ready &&
    (displayed.kind === 'variant' ? displayed.selected === selectedId && listIsCurrent && displayed.result.base.head_revision_id === selected?.head_revision_id
      : displayed.selected === sourceId && sourceExists)
  const sourceReviewed = sourceId === 'current' || (reviewIsCurrent && displayed?.kind === 'checkpoint')

  const clearReview = () => {
    compareRequest.current++
    setReview(null)
    setComparing(null)
    setError(null)
    setNotice(null)
  }

  const compare = async (kind: 'variant' | 'checkpoint') => {
    const captured = context()
    if (!captured || !ready || operatingHere || !current(captured)) return
    if (kind === 'variant' ? !listIsCurrent || !selected : sourceId === 'current' || !sourceExists) return
    const id = kind === 'variant' ? selectedId : sourceId
    const expectedHead = selected?.head_revision_id
    const ticket = ++compareRequest.current
    setComparing(captured)
    setReview(null)
    setError(null)
    try {
      if (kind === 'variant') {
        const result = await compareVariants(captured.projectId, id, 'current')
        if (ticket !== compareRequest.current || !current(captured)) return
        if (result.revision_id !== captured.revisionId || result.active_variant_id !== captured.activeVariantId ||
          result.base.id !== id || result.base.head_revision_id !== expectedHead ||
          result.target.id !== captured.activeVariantId || result.target.head_revision_id !== captured.revisionId) {
          throw new Error('The selected variant or current inputs changed. Refresh variants and compare again.')
        }
        setReview({ context: captured, selected: id, kind, result })
      } else {
        const result = await compareRevisions(captured.projectId, id, 'current')
        if (ticket !== compareRequest.current || !current(captured)) return
        if (result.revision_id !== captured.revisionId || result.base.id !== id || result.target.id !== 'current') {
          throw new Error('The starting checkpoint or current inputs changed. Refresh and review again.')
        }
        setReview({ context: captured, selected: id, kind, result })
      }
    } catch (failure) {
      if (ticket === compareRequest.current && current(captured)) setError({ projectId: captured.projectId, message: `Could not compare inputs: ${failure instanceof Error ? failure.message : String(failure)}` })
    } finally {
      if (alive.current && ticket === compareRequest.current) setComparing(null)
    }
  }

  const create = () => {
    const captured = context()
    if (!captured || mutationBlocked || !sourceExists || !sourceReviewed || !current(captured) || projectBusy(useDocStore.getState())) return
    const title = name.trim()
    if (!title || Array.from(name).some((character) => { const point = character.codePointAt(0)!; return point < 32 || (point >= 127 && point <= 159) })) {
      setError({ projectId: captured.projectId, message: 'Give the variant a name without control characters.' })
      return
    }
    setError(null)
    setNotice(null)
    if (createVariant(title, sourceId, captured.revisionId)) setOperation({ context: captured, kind: 'create' })
    else setError({ projectId: captured.projectId, message: useDocStore.getState().errorMessage ?? 'Variant creation was not started. Refresh the design and try again.' })
  }

  const activate = () => {
    if (!displayed || displayed.kind !== 'variant' || !reviewIsCurrent || mutationBlocked || displayed.selected === activeVariantId ||
      !current(displayed.context) || projectBusy(useDocStore.getState())) {
      if (projectId) setError({ projectId, message: 'The design or comparison changed. Compare the selected variant with the current design again before switching.' })
      return
    }
    setError(null)
    setNotice(null)
    if (switchVariant(displayed.selected, displayed.context.revisionId, displayed.result.base.head_revision_id)) {
      setOperation({ context: displayed.context, kind: 'switch' })
    } else setError({ projectId: displayed.context.projectId, message: useDocStore.getState().errorMessage ?? 'Variant switch was not started. Refresh and compare again.' })
  }

  return <details className="revision-history variant-panel">
    <summary><svg className="record-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.25" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M6 4v12a4 4 0 0 0 4 4h7M6 8h8a4 4 0 0 0 4-4M3 4h6M15 20h5M15 4h5" /></svg><span>Design variants <small>Explore alternatives & switch saved inputs</small></span></summary>
    <div className="revision-history-content">
      <p>A variant keeps an editable feature tree and design brief. Edits are saved to the active variant. Calculations and fitted material records are not copied into a variant.</p>
      <div className="variant-active">
        <strong>Active variant: {active?.name ?? (activeVariantId ? 'Loading name…' : 'Unavailable — reconnect to load variants')}</strong>
        <p>Variant ID: <code>{activeVariantId ?? 'Unknown'}</code><br />Current input revision: <code>{revisionId ?? 'Unknown'}</code></p>
      </div>
      <p>Switching saves the outgoing variant’s current inputs, then loads the selected variant with a fresh input revision and clears results. Variants are not merged automatically. Local unapplied form text is not saved.</p>
      <p>Undo and Redo apply within each variant during this server session. Switching itself is not an Undo step: switch back to return to its stored inputs. Named checkpoints remain available across all variants.</p>
      <div className="variant-create">
        <label><span>New variant name</span><input value={name} placeholder="For example, wider hull" disabled={mutationBlocked} onChange={(event) => setName(event.target.value)} /></label>
        <label><span>Start variant from</span><select value={sourceId} disabled={mutationBlocked} onChange={(event) => { if (projectId) setSource({ projectId, id: event.target.value }); clearReview() }}>
          <option value="current">Current design inputs</option>
          {savedEntries.map((entry) => <option key={entry.id} value={entry.id}>{entry.name} · checkpoint {entry.id}</option>)}
        </select></label>
      </div>
      {sourceId === 'current' ? <p>The new variant starts with exactly the current inputs. Creating it also switches to it; the outgoing variant is kept.</p>
        : <p>Review the complete differences from this checkpoint before creating and switching to the new variant. The original checkpoint is kept.</p>}
      {sourceId !== 'current' && <button disabled={!ready || !sourceExists || matching(comparing) || !!operatingHere} onClick={() => compare('checkpoint')}>Review starting checkpoint changes</button>}
      <button className="variant-create-button" disabled={mutationBlocked || !name.trim() || !sourceExists || !sourceReviewed} onClick={create}>
        {operatingHere && operation?.kind === 'create' ? 'Creating and switching…' : 'Create and switch to variant'}
      </button>
      {checkpointError?.projectId === projectId && <p className="design-brief-warning" role="alert">{checkpointError.message} You can still start from current inputs; refresh to retry loading checkpoints.</p>}
      <div className="variant-list-tools">
        <button disabled={!ready || matching(loading) || !!operatingHere} onClick={() => setRefresh((value) => value + 1)}>Refresh variants</button>
        <small>Refresh to load saved names and inputs from other viewers.</small>
      </div>
      {matching(loading) && <p role="status">Loading variants and checkpoints…</p>}
      {status !== 'connected' && <p role="status">Reconnect to create, compare or switch variants.</p>}
      {status === 'connected' && !activeVariantId && <p role="status">Variant identity is unavailable. Reconnect using a server that supports saved variants.</p>}
      {pendingEdits > 0 && <p role="status">Waiting for the current design update to finish.</p>}
      {busy && <p role="status">Wait for the project calculation to finish or cancel it before changing variants.</p>}
      {error?.projectId === projectId && <div className="design-brief-warning" role="alert"><p>{error.message}</p><p>Refresh variants to retry. If saved inputs cannot be read, <a href={`/projects/${encodeURIComponent(projectId!)}/source`} download>download the original project source</a> before repairing a copy or opening it with a compatible version.</p></div>}
      {notice?.projectId === projectId && <p role="status">{notice.message}</p>}
      {entries.length > 0 && <>
        <label><span>Variant to compare</span><select value={selectedId} disabled={!ready || !!operatingHere} onChange={(event) => { if (projectId) setSelection({ projectId, id: event.target.value }); clearReview() }}>
          {entries.map((entry) => <option key={entry.id} value={entry.id}>{entry.name}{entry.id === activeVariantId ? ' · active' : ''} · {entry.id}</option>)}
        </select></label>
        {selected && <div className="revision-history-metadata">
          <strong>{selected.name}</strong><p>Created <time dateTime={selected.created_at}>{dateLabel(selected.created_at)}</time></p>
          <p>Variant ID: <code>{selected.id}</code><br />Saved head input revision: <code>{selected.head_revision_id}</code><br />Original source input revision: <code>{selected.source_revision_id}</code></p>
          {selected.source_variant_id && <p>Created from variant: <code>{selected.source_variant_id}</code></p>}
          {selected.source_checkpoint_id && <p>Created from checkpoint: <code>{selected.source_checkpoint_id}</code></p>}
          <a href={variantSourceUrl(projectId!, selected.id, selected.head_revision_id)} download>Download selected variant head JSON</a>
          <p>This downloads the displayed head identity. A later edit to that head requires refreshing before download; use a named checkpoint for an immutable saved version.</p>
        </div>}
        <button disabled={!ready || !listIsCurrent || matching(comparing) || !!operatingHere} onClick={() => compare('variant')}>{matching(comparing) ? 'Comparing inputs…' : 'Compare selected variant with current design'}</button>
      </>}
      {displayed && <section className="revision-history-comparison" aria-label="Variant input comparison">
        <h3>{displayed.result.base.name} → {displayed.result.target.name}</h3>
        <p>Complete differences from {displayed.kind === 'variant' ? 'the selected variant' : 'the starting checkpoint'} to the current inputs. Switching or creating from this source loads the left column and keeps the outgoing inputs in their variant.</p>
        {!reviewIsCurrent && <p className="design-brief-warning" role="status">This comparison is outdated. Review the current inputs again before changing variants.</p>}
        <p>{displayed.result.changes.length} changed field{displayed.result.changes.length === 1 ? '' : 's'}.</p>
        {displayed.result.changes.length === 0 ? <p>The design inputs match. Activation still creates a fresh current input revision.</p> : <div className="revision-history-diff"><table>
          <thead><tr><th>Field path</th><th>Selected source</th><th>Current design</th></tr></thead>
          <tbody>{displayed.result.changes.map((change, index) => <tr key={`${change.path}-${index}`}><th scope="row"><code>{change.path}</code></th>
            <td><pre>{valueLabel(change.before_present, change.before)}</pre></td><td><pre>{valueLabel(change.after_present, change.after)}</pre></td></tr>)}</tbody>
        </table></div>}
        {displayed.kind === 'variant' && <div className="revision-history-restore">
          <strong>Switch to “{displayed.result.base.name}”</strong>
          <p>The outgoing variant is saved first. This changes the active inputs for every viewer of this project. There is no automatic merge; switch back to continue editing the outgoing variant.</p>
          {displayed.selected === activeVariantId && <p>This variant is already active.</p>}
          <button disabled={mutationBlocked || !reviewIsCurrent || displayed.selected === activeVariantId} onClick={activate}>{operatingHere && operation?.kind === 'switch' ? 'Switching variant…' : 'Save outgoing inputs and switch variant'}</button>
        </div>}
      </section>}
    </div>
  </details>
}
