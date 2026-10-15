import { useState } from 'react'
import { projectBusy, useDocStore } from '../store'
import type { FeatureNodeData, ParamValue } from '../types'
import './shellAuthoring.css'

function thicknessIssue(text: string): string | null {
  const value = Number(text)
  if (!text.trim() || !Number.isFinite(value) || value <= 0) return 'Enter a finite shell thickness greater than zero.'
  const half = value / 2
  if (half < 2 ** -126 || half > (2 - 2 ** -23) * 2 ** 127) {
    return 'Thickness is outside the field’s supported numeric range (about 2.35e-38 to 6.81e38 nominal mm). Choose a value within that range.'
  }
  return null
}

function ShellExplanation() {
  return <p className="shell-explanation">
    A centered shell keeps a band on both sides of the input surface: half the thickness inward and half outward.
    Thickness is a geometric wall distance only where the input field measures signed distance;
    general fields can produce a different wall width. Large thickness can erase the cavity. A coarse preview may miss a thin band.
  </p>
}

export function ShellCreate() {
  const projectId = useDocStore((state) => state.projectId)
  const revisionId = useDocStore((state) => state.revisionId)
  const epoch = useDocStore((state) => state.documentEpoch)
  const activationId = useDocStore((state) => state.variantActivationId)
  const status = useDocStore((state) => state.status)
  const pendingEdits = useDocStore((state) => state.pendingEdits)
  const busy = useDocStore(projectBusy)
  const nodes = useDocStore((state) => state.nodes)
  const order = useDocStore((state) => state.order)
  const rootId = useDocStore((state) => state.rootId)
  const selectedNodeId = useDocStore((state) => state.selectedNodeId)
  const addNode = useDocStore((state) => state.addNode)
  const [input, setInput] = useState<{ projectId: string | null; revisionId: string | null; epoch: number; activationId: string | null; id: string } | null>(null)
  const [draft, setDraft] = useState<{ projectId: string | null; revisionId: string | null; epoch: number; activationId: string | null; text: string } | null>(null)
  const [error, setError] = useState<{ projectId: string | null; message: string } | null>(null)
  const choices = order.filter(id => !!nodes[id])
  const defaultInput = selectedNodeId && nodes[selectedNodeId] ? selectedNodeId : rootId && nodes[rootId] ? rootId : choices.at(-1) ?? ''
  const inputId = input?.projectId === projectId ? input.id : defaultInput
  const text = draft?.projectId === projectId ? draft.text : '2'
  const issue = thicknessIssue(text)
  const thickness = issue === null ? Number(text) : null
  const stale = [input, draft].some(value => value?.projectId === projectId &&
    (value.revisionId !== revisionId || value.epoch !== epoch || value.activationId !== activationId))
  const unavailable = status !== 'connected' || !projectId || pendingEdits > 0 || busy
  const validInput = choices.includes(inputId)

  const create = () => {
    const latest = useDocStore.getState()
    if (unavailable || stale || latest.status !== 'connected' || latest.projectId !== projectId || latest.revisionId !== revisionId || latest.variantActivationId !== activationId ||
      latest.documentEpoch !== epoch || latest.pendingEdits > 0 || projectBusy(latest) || !validInput || !latest.nodes[inputId]) return
    if (thickness === null) {
      setError({ projectId, message: issue! })
      return
    }
    setError(null)
    addNode('Shell', { thickness }, [inputId])
    setInput(null)
    setDraft(null)
  }

  return <div className="shell-authoring" aria-label="Centered shell creation">
    <strong>Centered shell</strong>
    <ShellExplanation />
    <div className="shell-controls">
      <label><span>Shell input feature</span><select value={inputId} disabled={unavailable || !choices.length} onChange={(event) => { setInput({ projectId, revisionId, epoch, activationId, id: event.target.value }); setError(null) }}>
        {!validInput && <option value={inputId}>{inputId ? 'Input unavailable — choose a feature' : 'Add a shape first'}</option>}
        {choices.map(id => <option key={id} value={id}>{nodes[id].name || nodes[id].type} · {nodes[id].type}{id === rootId ? ' · current output' : ''}</option>)}
      </select></label>
      <label><span>Shell thickness (nominal mm)</span><input type="number" min="0" step="any" value={text} disabled={unavailable}
        aria-invalid={thickness === null} onChange={(event) => { setDraft(draft?.projectId === projectId ? { ...draft, text: event.target.value } : { projectId, revisionId, epoch, activationId, text: event.target.value }); setError(null) }}
        onKeyDown={(event) => { if (event.key === 'Enter') { event.preventDefault(); create() } }} /></label>
      <button disabled={unavailable || stale || !validInput || thickness === null} onClick={create}>+ Add centered shell</button>
    </div>
    {(issue || error?.projectId === projectId) && <p className="shell-error" role="alert">{error?.projectId === projectId ? error.message : issue}</p>}
    {stale && <p className="shell-error" role="alert">The design or active variant changed. Reload shell inputs before adding this feature.</p>}
    {stale && <button disabled={unavailable} onClick={() => { setInput(null); setDraft(null); setError(null) }}>Reload shell inputs</button>}
    <p className="shell-explanation">Uses exactly the selected input and makes the Shell the current output. Select the new Shell in the feature tree, then open Edit &amp; export to change its thickness.</p>
  </div>
}

interface ShellDraft { projectId: string | null; nodeId: string; revisionId: string | null; epoch: number; text: string }

export function ShellParams({ node, setParam }: { node: FeatureNodeData; setParam: (key: string, value: ParamValue, commit: boolean) => void }) {
  const sourceNode = useDocStore((state) => node.inputs[0] ? state.nodes[node.inputs[0]] : undefined)
  const projectId = useDocStore((state) => state.projectId)
  const revisionId = useDocStore((state) => state.revisionId)
  const epoch = useDocStore((state) => state.documentEpoch)
  const status = useDocStore((state) => state.status)
  const pendingEdits = useDocStore((state) => state.pendingEdits)
  const busy = useDocStore(projectBusy)
  const [draft, setDraft] = useState<ShellDraft | null>(null)
  const editing = draft?.projectId === projectId && draft.nodeId === node.id ? draft : null
  const text = editing?.text ?? String(node.params.thickness ?? '')
  const issue = thicknessIssue(text)
  const thickness = issue === null ? Number(text) : null
  const stale = !!editing && (editing.revisionId !== revisionId || editing.epoch !== epoch)
  const unavailable = status !== 'connected' || !projectId || pendingEdits > 0 || busy
  const changed = thickness !== node.params.thickness

  const apply = () => {
    const latest = useDocStore.getState()
    if (!editing || unavailable || stale || thickness === null || !changed || latest.projectId !== projectId ||
      latest.revisionId !== editing.revisionId || latest.documentEpoch !== editing.epoch || latest.status !== 'connected' ||
      latest.pendingEdits > 0 || projectBusy(latest) || latest.selectedNodeId !== node.id || latest.nodes[node.id]?.type !== 'Shell') return
    setParam('thickness', thickness, true)
    setDraft(null)
  }

  return <section className="shell-authoring" aria-label="Shell parameters">
    <ShellExplanation />
    <p className="shell-explanation">Input feature: {sourceNode
      ? <span>{sourceNode.name ? `${sourceNode.name} · ${sourceNode.type}` : sourceNode.type}</span>
      : <code>{node.inputs[0] ?? 'Missing input'}</code>}. The input and its material stay in the feature tree.</p>
    <div className="shell-controls">
      <label><span>Shell thickness (nominal mm)</span><input type="number" min="0" step="any" value={text} disabled={unavailable}
        aria-invalid={thickness === null} onChange={(event) => setDraft(editing ? { ...editing, text: event.target.value }
          : { projectId, nodeId: node.id, revisionId, epoch, text: event.target.value })}
        onKeyDown={(event) => { if (event.key === 'Enter') { event.preventDefault(); apply() } }} /></label>
      <button disabled={unavailable || stale || thickness === null || !changed || !editing} onClick={apply}>Apply shell thickness</button>
    </div>
    {issue && <p className="shell-error" role="alert">{issue} The saved value has not changed.</p>}
    {stale && <p className="shell-error" role="alert">The design changed while you were editing. Reload the saved thickness before applying another value.</p>}
    {editing && <button disabled={unavailable} onClick={() => setDraft(null)}>Reload saved thickness</button>}
  </section>
}
