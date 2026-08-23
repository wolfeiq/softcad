import { useEffect, useState, type ReactElement } from 'react'
import Slider from './Slider'
import ExportPanel from './ExportPanel'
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

interface NumericSpec {
  key: string
  label: string
  min: number
  max: number
  step: number
  fallback: number
  /** integers snap; used for counts like chamber_count */
  integer?: boolean
}

/** Library templates are all plain numeric parameters, so one generic form
 *  covers them — a bespoke component per template would add no information. */
function numericForm(specs: NumericSpec[], note?: string) {
  return function Form({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
    return (
      <>
        {specs.map((spec) => (
          <Slider
            key={spec.key}
            label={spec.label}
            value={(node.params[spec.key] as number) ?? spec.fallback}
            min={spec.min}
            max={spec.max}
            step={spec.step}
            onChange={(v, commit) => setParam(spec.key, spec.integer ? Math.round(v) : v, commit)}
          />
        ))}
        {note && <p className="param-note">{note}</p>}
      </>
    )
  }
}

const FingerActuatorParams = numericForm(
  [
    { key: 'length', label: 'length', min: 20, max: 150, step: 1, fallback: 60 },
    { key: 'width', label: 'width', min: 8, max: 60, step: 1, fallback: 20 },
    { key: 'height', label: 'height', min: 6, max: 40, step: 0.5, fallback: 15 },
    { key: 'wall', label: 'wall', min: 1, max: 8, step: 0.1, fallback: 2.5 },
    { key: 'chamber_count', label: 'chambers', min: 1, max: 16, step: 1, fallback: 5, integer: true },
    { key: 'chamber_gap', label: 'gap', min: 0.5, max: 10, step: 0.5, fallback: 2 },
    { key: 'strain_limiting_layer', label: 'strain layer', min: 0.5, max: 12, step: 0.5, fallback: 3 },
  ],
  'The strain-limiting layer is what turns inflation into curl: chambers expand, the thick base resists, and the mismatch bends the finger.',
)

const GripperParams = numericForm(
  [
    { key: 'finger_count', label: 'fingers', min: 1, max: 8, step: 1, fallback: 3, integer: true },
    { key: 'palm_radius', label: 'palm r', min: 8, max: 60, step: 1, fallback: 25 },
    { key: 'palm_thickness', label: 'palm t', min: 2, max: 25, step: 0.5, fallback: 8 },
    { key: 'finger_length', label: 'finger L', min: 20, max: 120, step: 1, fallback: 60 },
    { key: 'finger_width', label: 'finger W', min: 8, max: 40, step: 1, fallback: 18 },
    { key: 'finger_height', label: 'finger H', min: 6, max: 30, step: 0.5, fallback: 14 },
    { key: 'blend', label: 'joint blend', min: 0, max: 10, step: 0.5, fallback: 3 },
  ],
  'Fingers meet the palm through a blend rather than a step — a sharp rigid-to-compliant corner is where the part tears first, and where a mold traps.',
)

const BellowsParams = numericForm(
  [
    { key: 'length', label: 'length', min: 10, max: 150, step: 1, fallback: 40 },
    { key: 'radius', label: 'radius', min: 3, max: 40, step: 0.5, fallback: 8 },
    { key: 'count', label: 'grooves', min: 1, max: 20, step: 1, fallback: 4, integer: true },
    { key: 'groove_radius', label: 'groove r', min: 0.3, max: 6, step: 0.1, fallback: 1.5 },
    { key: 'blend', label: 'blend', min: 0, max: 3, step: 0.1, fallback: 0.5 },
  ],
  'Grooves remove hoop material, so pressure lengthens the tube instead of bulging it.',
)

const CompliantHingeParams = numericForm(
  [
    { key: 'length', label: 'length', min: 10, max: 120, step: 1, fallback: 40 },
    { key: 'width', label: 'width', min: 5, max: 80, step: 1, fallback: 20 },
    { key: 'thickness', label: 'thickness', min: 2, max: 30, step: 0.5, fallback: 8 },
    { key: 'web_thickness', label: 'web', min: 0.3, max: 10, step: 0.1, fallback: 1.5 },
  ],
  'Hinge stiffness scales with web thickness cubed, so this is the number to tune for a target bending moment.',
)

const PneumaticCavityParams = numericForm([
  { key: 'length', label: 'length', min: 2, max: 100, step: 1, fallback: 20 },
  { key: 'width', label: 'width', min: 2, max: 60, step: 1, fallback: 10 },
  { key: 'height', label: 'height', min: 2, max: 60, step: 1, fallback: 10 },
  { key: 'fillet', label: 'fillet', min: 0, max: 6, step: 0.1, fallback: 1 },
])

/** Half-space selector editor, shared by every boundary-condition node. */
function SelectorFields({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
  const kind = (node.params.selector_kind as string) ?? 'half_space'
  const sel = (node.params.selector_params as Record<string, ParamValue>) ?? {}

  const setSel = (key: string, value: ParamValue, commit: boolean) =>
    setParam('selector_params', { ...sel, [key]: value }, commit)

  if (kind !== 'half_space') {
    return <p className="param-note">region: {kind} (edit via the API)</p>
  }

  return (
    <>
      <div className="param-group-label">region</div>
      <label className="select-row">
        <span>axis</span>
        <select value={(sel.axis as string) ?? 'z'} onChange={(e) => setSel('axis', e.target.value, true)}>
          <option value="x">x</option>
          <option value="y">y</option>
          <option value="z">z</option>
        </select>
      </label>
      <label className="select-row">
        <span>side</span>
        <select value={(sel.side as string) ?? 'below'} onChange={(e) => setSel('side', e.target.value, true)}>
          <option value="below">below</option>
          <option value="above">above</option>
        </select>
      </label>
      <Slider
        label="at"
        value={(sel.value as number) ?? 0}
        min={-50}
        max={100}
        step={0.5}
        onChange={(v, c) => setSel('value', v, c)}
      />
    </>
  )
}

function FixedSupportParams({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
  return (
    <>
      <SelectorFields node={node} setParam={setParam} />
      <p className="param-note">Every vertex in this region is pinned. A solve needs at least one of these.</p>
    </>
  )
}

function AppliedLoadParams({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
  const force = (node.params.force as number[]) ?? [0, 0, -0.05]
  return (
    <>
      <SelectorFields node={node} setParam={setParam} />
      <div className="param-group-label">force (N)</div>
      {['x', 'y', 'z'].map((axis, i) => (
        <Slider
          key={axis}
          label={axis}
          value={force[i]}
          min={-1}
          max={1}
          step={0.005}
          onChange={(v, c) => {
            const next = force.slice()
            next[i] = v
            setParam('force', next, c)
          }}
        />
      ))}
      <p className="param-note">Spread evenly over the selected vertices.</p>
    </>
  )
}

function AppliedPressureParams({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
  return (
    <>
      <SelectorFields node={node} setParam={setParam} />
      <Slider
        label="kPa"
        value={(node.params.kilopascals as number) ?? 10}
        min={0}
        max={200}
        step={1}
        onChange={(v, c) => setParam('kilopascals', v, c)}
      />
      <p className="param-note">Acts along the cavity wall's outward normal — the actuation input for pneumatics.</p>
    </>
  )
}

function GravityParams({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
  const dir = (node.params.direction as number[]) ?? [0, 0, -1]
  return (
    <>
      <Slider
        label="m/s²"
        value={(node.params.magnitude as number) ?? 9.81}
        min={0}
        max={30}
        step={0.01}
        onChange={(v, c) => setParam('magnitude', v, c)}
      />
      <div className="param-group-label">direction</div>
      {['x', 'y', 'z'].map((axis, i) => (
        <Slider
          key={axis}
          label={axis}
          value={dir[i]}
          min={-1}
          max={1}
          step={0.1}
          onChange={(v, c) => {
            const next = dir.slice()
            next[i] = v
            setParam('direction', next, c)
          }}
        />
      ))}
    </>
  )
}

const CylinderParams = numericForm(
  [
    { key: 'radius', label: 'radius', min: 0.5, max: 60, step: 0.5, fallback: 10 },
    { key: 'height', label: 'height', min: 1, max: 200, step: 1, fallback: 30 },
  ],
  'Axis is set on the node; rebuild with a different axis to reorient.',
)

const ConeParams = numericForm(
  [
    { key: 'radius', label: 'base radius', min: 0.5, max: 60, step: 0.5, fallback: 10 },
    { key: 'height', label: 'height', min: 1, max: 200, step: 1, fallback: 25 },
  ],
)

const TorusParams = numericForm(
  [
    { key: 'major_radius', label: 'ring radius', min: 1, max: 80, step: 0.5, fallback: 15 },
    { key: 'minor_radius', label: 'tube radius', min: 0.5, max: 40, step: 0.5, fallback: 5 },
  ],
  'Tube radius above ring radius closes the hole and the part stops being a ring.',
)

function RevolveParams({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
  const sketch = (node.params.sketch ?? {}) as Record<string, number | number[]>
  const centre = (sketch.center as number[]) ?? [12, 0]
  const set = (key: string, value: number | number[], commit: boolean) =>
    setParam('sketch', { ...sketch, [key]: value } as Record<string, unknown>, commit)

  return (
    <>
      <Slider
        label="width"
        value={(sketch.width as number) ?? 6}
        min={0.5}
        max={60}
        step={0.5}
        onChange={(v, c) => set('width', v, c)}
      />
      <Slider
        label="height"
        value={(sketch.height as number) ?? 30}
        min={1}
        max={200}
        step={1}
        onChange={(v, c) => set('height', v, c)}
      />
      <Slider
        label="offset"
        value={centre[0]}
        min={0}
        max={80}
        step={0.5}
        onChange={(v, c) => set('center', [v, centre[1] ?? 0], c)}
      />
      <p className="param-note">
        Offset is the profile's distance from the axis of revolution. At zero the profile
        touches the axis and you get a solid of revolution; above half the width it clears
        the axis and you get a tube — which is what most bladders and bellows are.
      </p>
    </>
  )
}

const LoftParams = numericForm(
  [{ key: 'distance', label: 'distance', min: 1, max: 200, step: 1, fallback: 30 }],
  'Blends the first profile into the second over this distance. Edit the profiles themselves in the document for now.',
)

const SweepParams = numericForm(
  [{ key: 'blend', label: 'corner blend', min: 0, max: 20, step: 0.5, fallback: 2 }],
  'Rounds the joints between path segments. At zero the sweep is a chain of prisms with hard internal corners, which concentrate stress in a cast part.',
)

const FORMS: Record<string, (props: { node: FeatureNodeData; setParam: SetParamFn }) => ReactElement> = {
  Box: BoxParams,
  Sphere: SphereParams,
  Cylinder: CylinderParams,
  Cone: ConeParams,
  Torus: TorusParams,
  Revolve: RevolveParams,
  Loft: LoftParams,
  Sweep: SweepParams,
  SketchExtrude: SketchExtrudeParams,
  SmoothUnion: SmoothUnionParams,
  Boolean: BooleanParams,
  MaterialAssign: MaterialAssignParams,
  MaterialGradient: MaterialGradientParams,
  FixedSupport: FixedSupportParams,
  AppliedLoad: AppliedLoadParams,
  AppliedPressure: AppliedPressureParams,
  Gravity: GravityParams,
  FingerActuator: FingerActuatorParams,
  Gripper: GripperParams,
  Bellows: BellowsParams,
  CompliantHinge: CompliantHingeParams,
  PneumaticCavity: PneumaticCavityParams,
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
        <ExportPanel />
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
      <ExportPanel />
    </div>
  )
}
