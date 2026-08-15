import { useEffect, useState, type ReactElement } from 'react'
import Slider from './Slider'
import { listMaterials } from '../api'
import { useDocStore } from '../store'
import type { FeatureNodeData, MaterialPreset, ParamValue } from '../types'

// The preset library is static for a session; fetch once and share.
let materialsPromise: Promise<MaterialPreset[]> | null = null

function useMaterials(): MaterialPreset[] {
  const [materials, setMaterials] = useState<MaterialPreset[]>([])
  useEffect(() => {
    if (!materialsPromise) materialsPromise = listMaterials()
    let cancelled = false
    materialsPromise.then((m) => {
      if (!cancelled) setMaterials(m)
    })
    return () => {
      cancelled = true
    }
  }, [])
  return materials
}

function formatModulus(E: number): string {
  if (E >= 1e9) return `${(E / 1e9).toFixed(1)} GPa`
  if (E >= 1e6) return `${(E / 1e6).toFixed(1)} MPa`
  return `${(E / 1e3).toFixed(1)} kPa`
}

function MaterialSelect({
  label,
  value,
  materials,
  onChange,
}: {
  label: string
  value: string
  materials: MaterialPreset[]
  onChange: (key: string) => void
}) {
  return (
    <label className="select-row">
      <span>{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {materials.map((m) => (
          <option key={m.key} value={m.key}>
            {m.name} — {formatModulus(m.E)}
          </option>
        ))}
      </select>
    </label>
  )
}

function MaterialAssignParams({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
  const materials = useMaterials()
  const current = (node.params.preset as string) ?? 'ecoflex_00_30'
  return <MaterialSelect label="material" value={current} materials={materials} onChange={(k) => setParam('preset', k, true)} />
}

function MaterialGradientParams({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
  const materials = useMaterials()
  const axis = (node.params.axis as string) ?? 'z'
  return (
    <>
      <MaterialSelect
        label="from"
        value={(node.params.from_preset as string) ?? 'pla'}
        materials={materials}
        onChange={(k) => setParam('from_preset', k, true)}
      />
      <MaterialSelect
        label="to"
        value={(node.params.to_preset as string) ?? 'ecoflex_00_30'}
        materials={materials}
        onChange={(k) => setParam('to_preset', k, true)}
      />
      <label className="select-row">
        <span>axis</span>
        <select value={axis} onChange={(e) => setParam('axis', e.target.value, true)}>
          <option value="x">x</option>
          <option value="y">y</option>
          <option value="z">z</option>
        </select>
      </label>
      <Slider
        label="start"
        value={(node.params.start as number) ?? 0}
        min={-50}
        max={50}
        step={0.5}
        onChange={(v, c) => setParam('start', v, c)}
      />
      <Slider
        label="end"
        value={(node.params.end as number) ?? 40}
        min={-50}
        max={100}
        step={0.5}
        onChange={(v, c) => setParam('end', v, c)}
      />
      <label className="select-row">
        <span>mixing</span>
        <select value={(node.params.mixing as string) ?? 'voigt'} onChange={(e) => setParam('mixing', e.target.value, true)}>
          <option value="voigt">Voigt (stiff-dominated)</option>
          <option value="reuss">Reuss (compliance-dominated)</option>
        </select>
      </label>
      <p className="param-note">
        The volume fraction always grades linearly. Voigt and Reuss are the upper and lower bounds on the resulting
        stiffness — real graded prints fall between them.
      </p>
    </>
  )
}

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
  MaterialAssign: MaterialAssignParams,
  MaterialGradient: MaterialGradientParams,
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
