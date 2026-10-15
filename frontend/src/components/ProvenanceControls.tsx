import { projectBusy, useDocStore } from '../store'
import { occurrencePathIssue } from '../patternInputs'
import type { FeatureNodeData, OccurrenceStep, ParamValue } from '../types'

export default function ProvenanceControls({ node, leaves, setParam }: {
  node: FeatureNodeData; leaves: FeatureNodeData[]; setParam: (key: string, value: ParamValue, commit: boolean) => void
}) {
  const state = useDocStore(state => state)
  const sel = (node.params.selector_params ?? {}) as Record<string, unknown>
  const sourceId = typeof sel.node_id === 'string' ? sel.node_id : ''
  const hasPath = Object.hasOwn(sel, 'occurrence_path')
  const mode = state.provenancePickMode?.nodeId === node.id ? state.provenancePickMode.mode : hasPath ? 'occurrence' : 'source'
  const missingSource = !leaves.some(leaf => leaf.id === sourceId)
  const issue = hasPath ? occurrencePathIssue(state.nodes, state.rootId, sourceId, sel.occurrence_path) : null
  const unavailable = state.status !== 'connected' || !state.projectId || state.pendingEdits > 0 || projectBusy(state)
  const live = () => {
    const latest = useDocStore.getState()
    return !unavailable && latest.status === 'connected' && latest.projectId === state.projectId && latest.documentEpoch === state.documentEpoch &&
      latest.revisionId === state.revisionId && latest.selectedNodeId === node.id && latest.pendingEdits === 0 && !projectBusy(latest)
  }
  const allCopies = () => {
    if (!live()) return
    state.setProvenancePickMode(node.id, 'source')
    if (hasPath) setParam('selector_params', { node_id: sourceId }, true)
  }
  const armOccurrence = () => { if (live()) state.setProvenancePickMode(node.id, 'occurrence') }
  const path = Array.isArray(sel.occurrence_path) && sel.occurrence_path.every(step => step &&
    typeof step.pattern_id === 'string' && Number.isSafeInteger(step.index) && step.index >= 0)
    ? sel.occurrence_path as OccurrenceStep[] : null
  return <>
    <label className="select-row"><span>copies</span><select aria-label="Feature copy selection" value={mode} disabled={unavailable}
      onChange={event => event.target.value === 'source' ? allCopies() : armOccurrence()}>
      <option value="source">All copies of a source feature</option><option value="occurrence">One picked occurrence</option>
    </select></label>
    <label className="select-row"><span>feature</span><select aria-label="Source feature" value={sourceId} disabled={unavailable || mode === 'occurrence'}
      onChange={event => { if (live()) setParam('selector_params', { node_id: event.target.value }, true) }}>
      {missingSource && <option value={sourceId}>{sourceId ? `Unavailable source (${sourceId})` : 'Choose a source feature'}</option>}
      {leaves.map(leaf => <option key={leaf.id} value={leaf.id}>{leaf.name || leaf.type}</option>)}
    </select></label>
    {sourceId && missingSource && <p className="param-note warn">This source is not a leaf feature in the current output. Choose an active source feature; the saved selector has not been replaced.</p>}
    {hasPath && <p className="param-note">Saved occurrence: {path?.length === 0 ? 'unpatterned source only (not its patterned copies)' : path?.map((step, index) => <span key={index}>
      {index > 0 ? ' → ' : ''}{state.nodes[step.pattern_id]?.name || state.nodes[step.pattern_id]?.type || step.pattern_id}: copy {step.index + 1}
    </span>) ?? 'unreadable path'}. Copy numbers here start at 1; nested paths run from the outer pattern to the inner pattern.</p>}
    {issue && <p className="param-note warn" role="alert">{issue} The saved path is retained. Pick a replacement occurrence or explicitly choose all copies.</p>}
    {mode === 'occurrence' ? <>
      <p className="param-note">Click the desired copy on the undeformed surface in the viewport. Its source and complete nested path will be saved together. {hasPath ? 'The saved occurrence stays unchanged until a valid pick succeeds.' : 'No individual occurrence is saved yet; the saved selector still includes all copies until a valid pick succeeds.'}</p>
      <button disabled={unavailable} onClick={armOccurrence}>Pick a replacement occurrence</button>
      <button disabled={unavailable} onClick={allCopies}>Use all copies instead</button>
    </> : <p className="param-note">Includes every occurrence of the chosen source. Choose a feature here or click its undeformed surface to select all its copies. To select just one, choose “One picked occurrence” first.</p>}
    <p className="param-note">Feature selectors are resolved again after edits. Overlapping copies use the field winner, with the first copy winning equal values; picking cannot choose a hidden coincident copy.</p>
  </>
}
