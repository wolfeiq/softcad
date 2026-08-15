import type { ReactElement } from 'react'
import Slider from './Slider'
import { useDocStore } from '../store'
import type { FeatureNodeData, ParamValue } from '../types'

function VectorField({
  label,
  values,
  onChange,
}: {
  label: string
  values: number[]
  onChange: (values: number[], commit: boolean) => void
}) {
  const axisLabels = ['x', 'y', 'z']
  return (
    <div className="vector-field">
      <span className="vector-label">{label}</span>
      {values.map((v, i) => (
        <Slider
          key={i}
          label={axisLabels[i] ?? String(i)}
          value={v}
          min={-50}
          max={50}
          step={0.5}
          onChange={(newV, commit) => {
            const next = values.slice()
            next[i] = newV
            onChange(next, commit)
          }}
        />
      ))}
    </div>
  )
}

function BoxParams({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
  const size = (node.params.size as number[]) ?? [10, 10, 10]
  const center = (node.params.center as number[]) ?? [0, 0, 0]
  return (
    <>
      <VectorField label="size" values={size} onChange={(v, c) => setParam('size', v, c)} />
      <VectorField label="center" values={center} onChange={(v, c) => setParam('center', v, c)} />
    </>
  )
}

function SphereParams({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
  const radius = (node.params.radius as number) ?? 5
  const center = (node.params.center as number[]) ?? [0, 0, 0]
  return (
    <>
      <Slider label="radius" value={radius} min={0.1} max={50} step={0.1} onChange={(v, c) => setParam('radius', v, c)} />
      <VectorField label="center" values={center} onChange={(v, c) => setParam('center', v, c)} />
    </>
  )
}

function SketchExtrudeParams({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
  const sketch = (node.params.sketch as Record<string, ParamValue>) ?? { kind: 'rectangle', width: 10, height: 10 }
  const distance = (node.params.distance as number) ?? 10
  const taperAngle = (node.params.taper_angle as number) ?? 0

  const setSketchField = (key: string, value: number, commit: boolean) =>
    setParam('sketch', { ...sketch, [key]: value }, commit)

  return (
    <>
      <div className="param-group-label">sketch: {String(sketch.kind)}</div>
      {sketch.kind === 'rectangle' && (
        <>
          <Slider label="width" value={(sketch.width as number) ?? 10} min={0.5} max={60} step={0.5} onChange={(v, c) => setSketchField('width', v, c)} />
          <Slider label="height" value={(sketch.height as number) ?? 10} min={0.5} max={60} step={0.5} onChange={(v, c) => setSketchField('height', v, c)} />
        </>
      )}
      {sketch.kind === 'circle' && (
        <Slider label="radius" value={(sketch.radius as number) ?? 5} min={0.5} max={30} step={0.5} onChange={(v, c) => setSketchField('radius', v, c)} />
      )}
      <Slider label="distance" value={distance} min={0.5} max={100} step={0.5} onChange={(v, c) => setParam('distance', v, c)} />
      <Slider label="taper_angle" value={taperAngle} min={-89} max={89} step={1} onChange={(v, c) => setParam('taper_angle', v, c)} />
    </>
  )
}

function SmoothUnionParams({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
  const k = (node.params.k as number) ?? 1
  return <Slider label="k (blend radius)" value={k} min={0} max={20} step={0.1} onChange={(v, c) => setParam('k', v, c)} />
}

function BooleanParams({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
  const op = (node.params.op as string) ?? 'union'
  return (
    <label className="select-row">
      <span>op</span>
      <select value={op} onChange={(e) => setParam('op', e.target.value, true)}>
        <option value="union">union</option>
        <option value="intersect">intersect</option>
        <option value="subtract">subtract</option>
      </select>
    </label>
  )
}

type SetParamFn = (key: string, value: ParamValue, commit: boolean) => void

const FORMS: Record<string, (props: { node: FeatureNodeData; setParam: SetParamFn }) => ReactElement> = {
  Box: BoxParams,
  Sphere: SphereParams,
  SketchExtrude: SketchExtrudeParams,
  SmoothUnion: SmoothUnionParams,
  Boolean: BooleanParams,
}

export default function ParamPanel() {
  const selectedNodeId = useDocStore((s) => s.selectedNodeId)
  const node = useDocStore((s) => (s.selectedNodeId ? s.nodes[s.selectedNodeId] : null))
  const setParamAction = useDocStore((s) => s.setParam)

  if (!selectedNodeId || !node) {
    return (
      <div className="panel param-panel">
        <h2>Parameters</h2>
        <p className="empty">select a feature</p>
      </div>
    )
  }

  const setParam: SetParamFn = (key, value, commit) => setParamAction(node.id, key, value, commit)
  const Form = FORMS[node.type]

  return (
    <div className="panel param-panel">
      <h2>Parameters</h2>
      <div className="param-panel-title">
        {node.type} — {node.name}
      </div>
      {Form ? <Form node={node} setParam={setParam} /> : <p className="empty">no editable params for {node.type}</p>}
    </div>
  )
}
