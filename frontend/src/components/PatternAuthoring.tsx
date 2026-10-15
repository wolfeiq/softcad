import { useState } from 'react'
import { projectBusy, useDocStore } from '../store'
import type { FeatureNodeData, ParamValue } from '../types'
import { patternDefaults, patternGraphIssue, patternParamIssue, patternSourceIssue, type PatternKind } from '../patternInputs'
import './shellAuthoring.css'

type TextParams = Record<string, string | string[]>
interface Context { projectId: string | null; revisionId: string | null; epoch: number; activationId: string | null }
const textParams = (params: Record<string, ParamValue>): TextParams => Object.fromEntries(Object.entries(params).map(([key, value]) => [key, Array.isArray(value) ? value.map(String) : String(value)]))
const parse = (draft: TextParams): Record<string, ParamValue> => Object.fromEntries(Object.entries(draft).map(([key, value]) => [key,
  key === 'axis' ? value : Array.isArray(value) ? value.map(part => part.trim() ? Number(part) : NaN) : value.trim() ? Number(value) : NaN]))
const different = (draft: Context, current: Context) => draft.projectId !== current.projectId || draft.revisionId !== current.revisionId || draft.epoch !== current.epoch || draft.activationId !== current.activationId
const labels: Record<string, string> = { count: 'Copy count (includes original)', direction: 'Direction', spacing: 'Spacing (mm)', center: 'Rotation center (mm)', axis: 'Rotation axis' }

function PatternExplanation({ kind }: { kind: PatternKind }) {
  return <p className="shell-explanation">{kind === 'LinearPattern'
    ? 'Copies follow the normalized direction. The first copy is the original. Negative spacing reverses the direction; zero spacing makes copies coincide.'
    : 'Copies rotate through a full circle around the chosen center and axis; the first copy is the original. Position the source away from the axis to spread the copies. A source centered on the axis can overlap itself.'}
    {' '}The input geometry and its material are copied. Supports, loads, contacts and rigid inclusions must be added after the pattern.
    {' '}Patterns do not automatically qualify a physical result. The interactive authoring limit is 64 expanded leaf evaluations; nested counts multiply and combined inputs add work.
  </p>
}

function PatternField({ name, value, disabled, change }: { name: string; value: string | string[]; disabled: boolean; change: (value: string | string[]) => void }) {
  if (Array.isArray(value)) return <div className="pattern-vector"><span>{labels[name]}</span><div className="shell-controls">{['x', 'y', 'z'].map((axis, index) => <label key={axis}>
    <span>{axis}</span><input aria-label={`${labels[name]} ${axis}`} type="number" step="any" value={value[index]} disabled={disabled}
      onChange={event => change(value.map((part, i) => i === index ? event.target.value : part))} />
  </label>)}</div></div>
  return <label><span>{labels[name]}</span>{name === 'axis' ? <select aria-label={labels[name]} value={value} disabled={disabled} onChange={event => change(event.target.value)}>
    {['x', 'y', 'z'].map(axis => <option key={axis} value={axis}>{axis}</option>)}
  </select> : <input aria-label={labels[name]} type="number" min={name === 'count' ? 1 : undefined} step={name === 'count' ? 1 : 'any'} value={value} disabled={disabled} onChange={event => change(event.target.value)} />}</label>
}

export function PatternCreate() {
  const state = useDocStore(state => state)
  const { projectId, revisionId, documentEpoch: epoch, variantActivationId: activationId, nodes, order, rootId, selectedNodeId } = state
  const context = { projectId, revisionId, epoch, activationId }
  const [draft, setDraft] = useState<(Context & { kind: PatternKind; inputId: string; values: TextParams }) | null>(null)
  const editing = draft?.projectId === projectId ? draft : null
  const kind = editing?.kind ?? 'LinearPattern'
  const choices = order.filter(id => !!nodes[id])
  const inputId = editing?.inputId ?? (selectedNodeId && nodes[selectedNodeId] ? selectedNodeId : rootId && nodes[rootId] ? rootId : choices.at(-1) ?? '')
  const values = editing?.values ?? textParams(patternDefaults(kind))
  const params = parse(values)
  const candidate = { id: '__new_pattern__', type: kind, name: '', params, inputs: [inputId] }
  const issue = patternParamIssue(kind, params) ?? patternSourceIssue(nodes, inputId) ?? patternGraphIssue({ ...nodes, [candidate.id]: candidate })
  const stale = !!editing && different(editing, context)
  const unavailable = state.status !== 'connected' || !projectId || state.pendingEdits > 0 || projectBusy(state)
  const update = (patch: Partial<Pick<NonNullable<typeof draft>, 'kind' | 'inputId' | 'values'>>) => setDraft({ ...(editing ?? { ...context, kind, inputId, values }), ...patch })
  const create = () => {
    const latest = useDocStore.getState()
    if (unavailable || stale || issue || different(context, { projectId: latest.projectId, revisionId: latest.revisionId, epoch: latest.documentEpoch, activationId: latest.variantActivationId }) ||
      latest.status !== 'connected' || latest.pendingEdits > 0 || projectBusy(latest) || !latest.nodes[inputId]) return
    latest.addNode(kind, params, [inputId])
    setDraft(null)
  }
  return <section className="shell-authoring" aria-label="Pattern creation">
    <strong>Repeat a feature</strong>
    <PatternExplanation kind={kind} />
    <div className="shell-controls">
      <label><span>Pattern type</span><select aria-label="Pattern type" value={kind} disabled={unavailable} onChange={event => {
        const next = event.target.value as PatternKind; update({ kind: next, values: textParams(patternDefaults(next)) })
      }}><option value="LinearPattern">Linear pattern</option><option value="CircularPattern">Circular pattern</option></select></label>
      <label><span>Pattern input feature</span><select aria-label="Pattern input feature" value={inputId} disabled={unavailable} onChange={event => update({ inputId: event.target.value })}>
        {!choices.includes(inputId) && <option value={inputId}>{inputId ? 'Input unavailable — choose a feature' : 'Add a shape first'}</option>}
        {choices.map(id => <option key={id} value={id}>{nodes[id].name || nodes[id].type} · {nodes[id].type}{id === rootId ? ' · current output' : ''}</option>)}
      </select></label>
      {Object.entries(values).map(([key, value]) => <PatternField key={key} name={key} value={value} disabled={unavailable} change={value => update({ values: { ...values, [key]: value } })} />)}
    </div>
    {issue && <p className="shell-error" role="alert">{issue}</p>}
    {stale && <p className="shell-error" role="alert">The design or active variant changed. Reload pattern inputs before adding this feature.</p>}
    <button disabled={unavailable || stale || !!issue} onClick={create}>+ Add {kind === 'LinearPattern' ? 'linear' : 'circular'} pattern</button>
    {editing && <button disabled={unavailable} onClick={() => setDraft(null)}>Reload pattern inputs</button>}
    <p className="shell-explanation">Uses exactly the selected input and makes the pattern the current output. Select it in the feature tree, then open Edit &amp; export to change its parameters.</p>
  </section>
}

export function PatternParameter({ node, name, setParam }: { node: FeatureNodeData; name: string; setParam: (key: string, value: ParamValue, commit: boolean) => void }) {
  const state = useDocStore(state => state)
  const context = { projectId: state.projectId, revisionId: state.revisionId, epoch: state.documentEpoch, activationId: state.variantActivationId }
  const [draft, setDraft] = useState<(Context & { nodeId: string; value: string | string[] }) | null>(null)
  const editing = draft?.projectId === state.projectId && draft.nodeId === node.id ? draft : null
  const value = editing?.value ?? textParams({ [name]: node.params[name] })[name]
  const params = { ...node.params, ...parse({ [name]: value }) }
  const issue = patternParamIssue(node.type as PatternKind, params) ?? patternSourceIssue(state.nodes, node.inputs[0]) ?? patternGraphIssue({ ...state.nodes, [node.id]: { ...node, params } })
  const stale = !!editing && different(editing, context)
  const unavailable = state.status !== 'connected' || !state.projectId || state.pendingEdits > 0 || projectBusy(state)
  const changed = JSON.stringify(params[name]) !== JSON.stringify(node.params[name])
  const apply = () => {
    const latest = useDocStore.getState()
    if (!editing || unavailable || stale || issue || !changed || different(context, { projectId: latest.projectId, revisionId: latest.revisionId, epoch: latest.documentEpoch, activationId: latest.variantActivationId }) ||
      latest.status !== 'connected' || latest.pendingEdits > 0 || projectBusy(latest) || latest.selectedNodeId !== node.id || latest.nodes[node.id]?.type !== node.type) return
    setParam(name, params[name], true)
    setDraft(null)
  }
  return <div className="pattern-parameter">
    <div className="shell-controls"><PatternField name={name} value={value} disabled={unavailable} change={value => setDraft({ ...(editing ?? { ...context, nodeId: node.id }), value })} />
      <button disabled={!editing || unavailable || stale || !!issue || !changed} onClick={apply}>Apply {name}</button></div>
    {issue && <p className="shell-error" role="alert">{issue} The saved value has not changed.</p>}
    {stale && <p className="shell-error" role="alert">The design changed while you were editing. Reload the saved {name} before applying.</p>}
    {editing && <button disabled={unavailable} onClick={() => setDraft(null)}>Reload saved {name}</button>}
  </div>
}

export function PatternParams({ node, setParam }: { node: FeatureNodeData; setParam: (key: string, value: ParamValue, commit: boolean) => void }) {
  const source = useDocStore(state => state.nodes[node.inputs[0]])
  return <section className="shell-authoring" aria-label="Pattern parameters">
    <PatternExplanation kind={node.type as PatternKind} />
    <p className="shell-explanation">Input feature: {source ? `${source.name || source.type} · ${source.type}` : node.inputs[0] ?? 'Missing input'}.</p>
    {(node.type === 'LinearPattern' ? ['count', 'direction', 'spacing'] : ['count', 'center', 'axis']).map(name => <PatternParameter key={`${node.id}:${name}`} node={node} name={name} setParam={setParam} />)}
  </section>
}
