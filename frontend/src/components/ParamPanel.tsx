import { useEffect, useState, type ReactElement } from 'react'
import Slider from './Slider'
import ArmBench from './ArmBench'
import SketchCanvas from './SketchCanvas'
import ExportPanel from './ExportPanel'
import { ShellParams } from './ShellAuthoring'
import { PatternParams } from './PatternAuthoring'
import ProvenanceControls from './ProvenanceControls'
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

/** The kinds PRODUCT.md Stage 3 names. Carried and validated server-side;
 *  nothing reads it yet, and the feature does not rest on it — it is where
 *  the interlock rules and per-type attributes will hang. */
const INCLUSION_KINDS = ['endcap', 'pcb', 'barb', 'magnet', 'stiffener', 'ballast']

function RigidInclusionParams({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
  const materials = useMaterials()
  const current = (node.params.preset as string) ?? 'pla'
  const kind = (node.params.kind as string) ?? 'stiffener'
  return (
    <>
      <label className="param-row">
        <span>kind</span>
        <select value={kind} onChange={(e) => setParam('kind', e.target.value, true)}>
          {INCLUSION_KINDS.map((k) => (
            <option key={k} value={k}>{k}</option>
          ))}
        </select>
      </label>
      <MaterialSelect
        label="insert material"
        value={current}
        materials={materials}
        onChange={(k) => setParam('preset', k, true)}
      />
      {/* Says what the declaration buys, where the user makes it. Without
          this the node reads as a MaterialAssign with extra steps, which is
          exactly the objection it has to answer. */}
      <p className="param-note">
        Declared rigid: the solver treats this region as a deliberate insert
        rather than as over-stiff soft material, so Tier 1's stiffness ceiling
        is judged on the soft body alone.
      </p>
    </>
  )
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

/**
 * One sketch profile: kind, its dimensions, and the draw canvas for polygons.
 *
 * Extracted from `SketchExtrudeParams` so `LoftParams` can have two of them.
 * A loft has *two* profiles and the panel could edit neither — its note said
 * "edit the profiles themselves in the document for now", which for anyone
 * not editing JSON by hand meant a Loft placed in the app was stuck with
 * whatever it was created with.
 */
function SketchEditor({
  label,
  sketch,
  onChange,
}: {
  label: string
  sketch: Record<string, ParamValue>
  onChange: (next: Record<string, ParamValue>, commit: boolean) => void
}) {
  const setField = (key: string, value: number, commit: boolean) =>
    onChange({ ...sketch, [key]: value }, commit)
  const points = (sketch.points as number[][]) ?? []

  return (
    <>
      <label className="select-row">
        <span>{label}</span>
        <select
          value={String(sketch.kind)}
          onChange={(e) => {
            const next = e.target.value
            // Seed polygon with a square rather than an empty loop: an empty
            // canvas compiles to an empty solid, and the node is already in
            // the tree by the time this runs.
            const base: Record<string, ParamValue> =
              next === 'rectangle'
                ? { kind: 'rectangle', width: 20, height: 10 }
                : next === 'circle'
                  ? { kind: 'circle', radius: 8 }
                  : {
                      kind: 'polygon',
                      points: [
                        [-10, -5],
                        [10, -5],
                        [10, 5],
                        [-10, 5],
                      ],
                    }
            onChange(base, true)
          }}
        >
          <option value="rectangle">rectangle</option>
          <option value="circle">circle</option>
          <option value="polygon">polygon (draw)</option>
        </select>
      </label>
      {sketch.kind === 'rectangle' && (
        <>
          <Slider label="width" value={(sketch.width as number) ?? 10} min={0.5} max={60} step={0.5} onChange={(v, c) => setField('width', v, c)} />
          <Slider label="height" value={(sketch.height as number) ?? 10} min={0.5} max={60} step={0.5} onChange={(v, c) => setField('height', v, c)} />
        </>
      )}
      {sketch.kind === 'circle' && (
        <Slider label="radius" value={(sketch.radius as number) ?? 5} min={0.5} max={30} step={0.5} onChange={(v, c) => setField('radius', v, c)} />
      )}
      {sketch.kind === 'polygon' && (
        <>
          <SketchCanvas
            points={points}
            onChange={(pts, commit) => onChange({ ...sketch, points: pts }, commit)}
          />
          <Slider
            label="fillet"
            value={(sketch.fillet as number) ?? 0}
            min={0}
            max={10}
            step={0.1}
            onChange={(v, c) => setField('fillet', v, c)}
          />
          <p className="param-note">
            Rounds every corner. Not cosmetic — a sharp internal corner in a cast elastomer is a tear
            initiation site, which is why the feature library radiuses its own chambers. A radius too large
            for its edge is refused rather than clamped, since a folded loop still meshes and encloses the
            wrong area.
          </p>
        </>
      )}
    </>
  )
}


function SketchExtrudeParams({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
  const sketch = (node.params.sketch as Record<string, ParamValue>) ?? { kind: 'rectangle', width: 10, height: 10 }
  const distance = (node.params.distance as number) ?? 10
  const taperAngle = (node.params.taper_angle as number) ?? 0

  const plane = node.params.plane as Record<string, ParamValue> | null | undefined

  return (
    <>
      <SketchEditor
        label="sketch"
        sketch={sketch}
        onChange={(next, commit) => setParam('sketch', next, commit)}
      />
      <Slider label="distance" value={distance} min={0.5} max={100} step={0.5} onChange={(v, c) => setParam('distance', v, c)} />
      <Slider label="taper_angle" value={taperAngle} min={-89} max={89} step={1} onChange={(v, c) => setParam('taper_angle', v, c)} />

      <div className="param-group-label">sketch plane</div>
      <label className="select-row">
        <span>on</span>
        <select
          value={plane ? 'custom' : (node.params.axis as string) ?? 'z'}
          onChange={(e) => {
            const next = e.target.value
            if (next === 'custom') {
              setParam('plane', { origin: [0, 0, 0], normal: [0, 0, 1], reference: [1, 0, 0] }, true)
            } else {
              // Clearing the plane returns the node to the legacy axis path,
              // which is the only thing that reproduces `axis="y"` — its frame
              // is left-handed, so no plane matches it.
              setParam('plane', {}, true)
              setParam('axis', next, true)
            }
          }}
        >
          <option value="x">world YZ (extrude along x)</option>
          <option value="y">world XZ (extrude along y)</option>
          <option value="z">world XY (extrude along z)</option>
          <option value="custom">custom plane…</option>
        </select>
      </label>
      {plane && (
        <>
          {(['normal', 'origin'] as const).map((field) => (
            <div key={field}>
              <div className="param-group-label">{field}</div>
              {['x', 'y', 'z'].map((ax, i) => (
                <Slider
                  key={ax}
                  label={ax}
                  value={((plane[field] as number[]) ?? [0, 0, field === 'normal' ? 1 : 0])[i]}
                  min={field === 'normal' ? -1 : -60}
                  max={field === 'normal' ? 1 : 60}
                  step={field === 'normal' ? 0.05 : 0.5}
                  onChange={(v, c) => {
                    const cur = ((plane[field] as number[]) ?? [0, 0, field === 'normal' ? 1 : 0]).slice()
                    cur[i] = v
                    setParam('plane', { ...plane, [field]: cur }, c)
                  }}
                />
              ))}
            </div>
          ))}
          <p className="param-note">
            The reference direction fixes rotation within the plane; without one a profile would land at an
            arbitrary angle that changes whenever the normal is nudged. A reference parallel to the normal is
            refused rather than producing NaN geometry.
          </p>
        </>
      )}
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
  const nodes = useDocStore((s) => s.nodes)
  const order = useDocStore((s) => s.order)
  const rootId = useDocStore((s) => s.rootId)
  const kind = (node.params.selector_kind as string) ?? 'half_space'
  const sel = (node.params.selector_params as Record<string, ParamValue>) ?? {}

  const setSel = (key: string, value: ParamValue, commit: boolean) =>
    setParam('selector_params', { ...sel, [key]: value }, commit)

  // Every kind the kernel evaluates gets an editor. The panel used to fall
  // back to a line telling the reader to use the API for anything but a
  // half-space, which was the UI admitting it had no editor — and it is how
  // `provenance` stayed unreachable by hand after the tags were built in at
  // M0.
  const kinds = [
    { key: 'half_space', label: 'half-space (a side of a plane)' },
    { key: 'box', label: 'box' },
    { key: 'sphere', label: 'sphere' },
    { key: 'cylinder', label: 'cylinder' },
    { key: 'provenance', label: 'a feature' },
    { key: 'all', label: 'everything' },
    // `indices` is deliberately absent, and it is the one kind this panel can
    // *display* without being able to *create*. Index selections are only
    // meaningful against the mesh they were built from, and a parameter panel
    // has no mesh — choosing it here seeded an empty list with no `n_nodes`
    // and the solve died on a KeyError. The editor below still renders one
    // that arrives from the API, read-only, because a document may hold it.
  ]
  // Match tree.provenance.geometry_nodes: only leaf geometry reachable from
  // the active output. An unrelated overlapping branch must not steal picks.
  const bcTypes = new Set([
    'FixedSupport', 'AppliedLoad', 'AppliedPressure', 'Gravity',
    'ObstacleContact', 'SelfContact', 'ArmSetup',
  ])
  const reachable = new Set<string>()
  const pending = rootId ? [rootId] : []
  while (pending.length) {
    const id = pending.pop()!
    if (reachable.has(id)) continue
    reachable.add(id)
    pending.push(...(nodes[id]?.inputs ?? []))
  }
  const leaves = order
    .map((id) => nodes[id])
    .filter((n) => n && reachable.has(n.id) && !bcTypes.has(n.type) && n.inputs.length === 0)

  const vector = (key: string, fallback: number[]) =>
    ((sel[key] as number[]) ?? fallback)

  const kindSelect = (
    <label className="select-row">
      <span>region</span>
      <select
        value={kind}
        onChange={(e) => {
          const next = e.target.value
          const seed: Record<string, Record<string, ParamValue>> = {
            half_space: { axis: 'z', value: 2.0, side: 'below' },
            box: { lo: [-20, -20, -20], hi: [20, 20, 20] },
            sphere: { center: [0, 0, 0], radius: 10, outside: false },
            cylinder: { center: [0, 0, 0], radius: 10, height: 20, axis: 'z' },
            provenance: { node_id: leaves[0]?.id ?? '' },
            all: {},
          }
          setParam('selector_kind', next, true)
          setParam('selector_params', seed[next] ?? {}, true)
        }}
      >
        {kinds.map((k) => (
          <option key={k.key} value={k.key}>{k.label}</option>
        ))}
      </select>
    </label>
  )

  if (kind === 'all') {
    return (
      <>
        {kindSelect}
        <p className="param-note">Every node in the part — what a body load like gravity wants.</p>
      </>
    )
  }

  if (kind === 'provenance') {
    return (
      <>
        {kindSelect}
        <ProvenanceControls node={node} leaves={leaves} setParam={setParam} />
        {!leaves.length && (
          <p className="param-note warn">
            No active leaf feature to select. Only nodes that contribute geometry qualify — a boolean or blend
            restates the whole shape, so selecting it would select everything.
          </p>
        )}
        <p className="param-note">
          Names a feature rather than a region, so it is re-resolved after every edit. A box or half-space
          selection is coordinates and drifts off the part when the part moves; this follows it.
        </p>
      </>
    )
  }

  if (kind === 'indices') {
    const indices = (sel.indices as number[]) ?? []
    return (
      <>
        {kindSelect}
        <p className="param-note">{indices.length} node indices</p>
        <p className="param-note warn">
          Indices name vertices in one particular tet mesh. The mesh is rebuilt from scratch whenever any
          parameter changes, so these will silently name different parts of the part — or nothing. Prefer a
          feature or a predicate; this kind exists for selections geometry cannot express.
        </p>
      </>
    )
  }

  if (kind === 'box') {
    return (
      <>
        {kindSelect}
        {(['lo', 'hi'] as const).map((field) => (
          <div key={field}>
            <div className="param-group-label">{field}</div>
            {['x', 'y', 'z'].map((ax, i) => (
              <Slider
                key={ax}
                label={ax}
                value={vector(field, field === 'lo' ? [-20, -20, -20] : [20, 20, 20])[i]}
                min={-60}
                max={60}
                step={0.5}
                onChange={(v, c) => {
                  const next = vector(field, field === 'lo' ? [-20, -20, -20] : [20, 20, 20]).slice()
                  next[i] = v
                  setSel(field, next, c)
                }}
              />
            ))}
          </div>
        ))}
      </>
    )
  }

  if (kind === 'cylinder') {
    return <>
      {kindSelect}
      {['x', 'y', 'z'].map((axis, i) => <Slider key={axis} label={`center ${axis} (mm)`}
        value={vector('center', [0, 0, 0])[i]} min={-200} max={200}
        onChange={(v, c) => { const next = vector('center', [0, 0, 0]).slice(); next[i] = v; setSel('center', next, c) }} />)}
      <Slider label="radius (mm)" value={(sel.radius as number) ?? 10} min={0.1} max={100} onChange={(v, c) => setSel('radius', v, c)} />
      <Slider label="height (mm)" value={(sel.height as number) ?? 20} min={0.1} max={200} onChange={(v, c) => setSel('height', v, c)} />
      <label className="select-row"><span>axis</span><select value={(sel.axis as string) ?? 'z'} onChange={e => setSel('axis', e.target.value, true)}>
        {['x', 'y', 'z'].map(axis => <option key={axis} value={axis}>{axis}</option>)}
      </select></label>
    </>
  }

  if (kind === 'sphere') {
    return (
      <>
        {kindSelect}
        <div className="param-group-label">center</div>
        {['x', 'y', 'z'].map((ax, i) => (
          <Slider
            key={ax}
            label={ax}
            value={vector('center', [0, 0, 0])[i]}
            min={-60}
            max={60}
            step={0.5}
            onChange={(v, c) => {
              const next = vector('center', [0, 0, 0]).slice()
              next[i] = v
              setSel('center', next, c)
            }}
          />
        ))}
        <Slider
          label="radius"
          value={(sel.radius as number) ?? 10}
          min={0.5}
          max={80}
          step={0.5}
          onChange={(v, c) => setSel('radius', v, c)}
        />
        <label className="select-row">
          <span>side</span>
          <select
            value={sel.outside ? 'outside' : 'inside'}
            onChange={(e) => setSel('outside', e.target.value === 'outside', true)}
          >
            <option value="inside">inside the sphere</option>
            <option value="outside">outside it</option>
          </select>
        </label>
        <p className="param-note">
          "Outside" is what anchors an outer surface — a hollow part cannot be held anywhere without it.
        </p>
      </>
    )
  }

  return (
    <>
      {kindSelect}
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
  const sketch = (node.params.sketch as Record<string, ParamValue>) ??
    { kind: 'rectangle', width: 6, height: 30, center: [12, 0] }
  const centre = (sketch.center as number[]) ?? [12, 0]
  const plane = node.params.plane as Record<string, ParamValue> | null | undefined
  const axis = node.params.axis as string | undefined

  // `offset` is `center[0]`, and for a revolve that is not a position — it is
  // the profile's distance from the axis, because the sketch's first
  // coordinate *is* a radius. A polygon carries its own coordinates, so the
  // control only applies to the two parametric kinds.
  const positioned = sketch.kind === 'rectangle' || sketch.kind === 'circle'

  return (
    <>
      <SketchEditor
        label="profile"
        sketch={sketch}
        onChange={(next, commit) => {
          // Keep the profile clear of the axis when switching kind. A
          // rectangle seeded at the origin straddles u = 0, and everything at
          // u < 0 is discarded rather than folded — the node warns, but
          // handing someone that by default is a poor first move.
          const seeded =
            next.kind === 'polygon' || next.center
              ? next
              : { ...next, center: centre }
          setParam('sketch', seeded, commit)
        }}
      />
      {positioned && (
        <>
          <Slider
            label="offset from axis"
            value={centre[0]}
            min={0}
            max={80}
            step={0.5}
            onChange={(v, c) => setParam(
              'sketch', { ...sketch, center: [v, centre[1] ?? 0] }, c)}
          />
          <p className="param-note">
            Distance from the axis of revolution to the profile's centre. Above half the profile's
            width it clears the axis and you get a tube — which is what most bladders and bellows are.
            Below that the profile <em>crosses</em> the axis, and the part on the far side is discarded
            rather than folded back: u is a radius and is never negative. The node says so when it
            happens.
          </p>
        </>
      )}
      {!positioned && (
        <p className="param-note">
          A drawn profile carries its own coordinates, so there is no offset control: the first
          coordinate of each point <em>is</em> its radius. Keep every point at u &gt;= 0 — anything on
          the far side of the axis is discarded, and a profile entirely there revolves to nothing,
          which the node refuses rather than meshing as empty.
        </p>
      )}

      <div className="param-group-label">axis of revolution</div>
      <label className="select-row">
        <span>about</span>
        <select
          value={plane ? 'custom' : (axis ?? 'z')}
          onChange={(e) => {
            const next = e.target.value
            if (next === 'custom') {
              setParam('plane', { origin: [0, 0, 0], normal: [0, 0, 1] }, true)
            } else {
              setParam('plane', {}, true)
              setParam('axis', next, true)
            }
          }}
        >
          {/* All three world axes are offered, unlike the extrude panel, which
              cannot offer a custom plane for y. A revolve takes the radius as
              a norm, so it cannot see the left-handed frame that makes y
              inexpressible for an extrusion. */}
          <option value="x">world X</option>
          <option value="y">world Y</option>
          <option value="z">world Z</option>
          <option value="custom">custom axis…</option>
        </select>
      </label>
      {plane && (
        <>
          {(['normal', 'origin'] as const).map((field) => (
            <div key={field}>
              <div className="param-group-label">{field === 'normal' ? 'direction' : 'through point'}</div>
              {['x', 'y', 'z'].map((ax, i) => (
                <Slider
                  key={ax}
                  label={ax}
                  value={((plane[field] as number[]) ?? [0, 0, field === 'normal' ? 1 : 0])[i]}
                  min={field === 'normal' ? -1 : -60}
                  max={field === 'normal' ? 1 : 60}
                  step={field === 'normal' ? 0.05 : 0.5}
                  onChange={(v, c) => {
                    const cur = ((plane[field] as number[]) ?? [0, 0, field === 'normal' ? 1 : 0]).slice()
                    cur[i] = v
                    setParam('plane', { ...plane, [field]: cur }, c)
                  }}
                />
              ))}
            </div>
          ))}
          <p className="param-note">
            The axis is a line, not just a direction, so moving the point moves the solid. There is no
            in-plane reference here and that is not an omission: the radius is a norm, so rotating the
            frame about the axis cannot change the result — measured as an exact zero across five
            reference directions. Flipping the direction <em>does</em> change it, because it sets which
            way the profile's height runs.
          </p>
        </>
      )}
    </>
  )
}

/**
 * Distance, plus the axis the blend runs along.
 *
 * Loft takes the *extrude* constraint, not the revolve one: its (u, v) come
 * from two world axes in ascending order, so `axis="y"` is left-handed and no
 * right-handed plane reproduces it with the profiles in the same order. Hence
 * "world XZ" is offered as a legacy axis and there is no custom plane that
 * can stand in for it — the same reason the extrude panel gives.
 */
function LoftParams({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
  const plane = node.params.plane as Record<string, ParamValue> | null | undefined
  const distance = (node.params.distance as number) ?? 30
  const sketchA = (node.params.sketch_a as Record<string, ParamValue>) ??
    { kind: 'rectangle', width: 20, height: 10 }
  const sketchB = (node.params.sketch_b as Record<string, ParamValue>) ??
    { kind: 'rectangle', width: 10, height: 5 }

  return (
    <>
      <Slider
        label="distance"
        value={distance}
        min={1}
        max={200}
        step={1}
        onChange={(v, c) => setParam('distance', v, c)}
      />
      <p className="param-note">
        Blends the first profile into the second over this distance. The blend interpolates distance
        fields rather than boundaries, so it is exact between similar profiles and approximate between
        dissimilar ones — a round-to-rectangular transition comes out about 7.5% under the solid a
        lofting kernel would build. The node says so when the profiles are far enough apart.
      </p>

      <div className="param-group-label">start profile</div>
      <SketchEditor
        label="shape"
        sketch={sketchA}
        onChange={(next, commit) => setParam('sketch_a', next, commit)}
      />

      <div className="param-group-label">end profile</div>
      <SketchEditor
        label="shape"
        sketch={sketchB}
        onChange={(next, commit) => setParam('sketch_b', next, commit)}
      />

      <div className="param-group-label">blend direction</div>
      <label className="select-row">
        <span>along</span>
        <select
          value={plane ? 'custom' : (node.params.axis as string) ?? 'z'}
          onChange={(e) => {
            const next = e.target.value
            if (next === 'custom') {
              setParam('plane', { origin: [0, 0, 0], normal: [0, 0, 1], reference: [1, 0, 0] }, true)
            } else {
              setParam('plane', {}, true)
              setParam('axis', next, true)
            }
          }}
        >
          <option value="x">world YZ (blend along x)</option>
          <option value="y">world XZ (blend along y)</option>
          <option value="z">world XY (blend along z)</option>
          <option value="custom">custom plane…</option>
        </select>
      </label>
      {plane && (
        <>
          {(['normal', 'origin'] as const).map((field) => (
            <div key={field}>
              <div className="param-group-label">{field}</div>
              {['x', 'y', 'z'].map((ax, i) => (
                <Slider
                  key={ax}
                  label={ax}
                  value={((plane[field] as number[]) ?? [0, 0, field === 'normal' ? 1 : 0])[i]}
                  min={field === 'normal' ? -1 : -60}
                  max={field === 'normal' ? 1 : 60}
                  step={field === 'normal' ? 0.05 : 0.5}
                  onChange={(v, c) => {
                    const cur = ((plane[field] as number[]) ?? [0, 0, field === 'normal' ? 1 : 0]).slice()
                    cur[i] = v
                    setParam('plane', { ...plane, [field]: cur }, c)
                  }}
                />
              ))}
            </div>
          ))}
          <p className="param-note">
            The second profile sits on the parallel plane this distance along the normal; it does not get a
            plane of its own. That is the only reading under which distance still means anything.
          </p>
        </>
      )}
    </>
  )
}

/**
 * Corner blend and the profile's roll about the path.
 *
 * Two things this panel has to say that the old one did not.
 *
 * The blend is not a repair. A swept path is a union of straight prisms, so
 * the *outside* of every corner is left empty rather than mitered, and `k`
 * fills that notch and then keeps going: at about one profile radius the
 * corner carries more material than a miter would. The slider still reaches
 * 20 because clamping it would change stored documents, but the note says
 * where the useful range ends and the node warns when it is passed.
 *
 * And the roll had no control at all. `up` fixes the profile's orientation
 * about the first segment; without it the historical convention applies,
 * which is ill-conditioned when the path starts near vertical — the pole flip
 * measured in session 146.
 */
/**
 * The polyline a sweep follows: one row of x/y/z per point, add and remove.
 *
 * Number inputs rather than the sliders the rest of this panel uses. A path is
 * three numbers per point and a useful one has four or five points — fifteen
 * sliders is not an editor, and a path is usually typed from a drawing rather
 * than dialled in.
 *
 * The kernel refuses a path with fewer than two points, and refuses two
 * consecutive points that coincide (a zero-length segment has no direction, so
 * it would contribute a prism with an undefined frame). Both are enforced here
 * too rather than left to surface as a compile error on the node: removing the
 * second-to-last point is disabled, and a duplicate is reported inline.
 */
function PathEditor({
  path,
  onChange,
}: {
  path: number[][]
  onChange: (next: number[][], commit: boolean) => void
}) {
  const setCoordinate = (row: number, axis: number, value: number, commit: boolean) => {
    const next = path.map((point) => [...point])
    next[row][axis] = value
    onChange(next, commit)
  }

  const duplicate = path.findIndex(
    (point, i) =>
      i > 0 &&
      point[0] === path[i - 1][0] &&
      point[1] === path[i - 1][1] &&
      point[2] === path[i - 1][2],
  )

  return (
    <>
      <div className="param-group-label">path</div>
      {path.map((point, row) => (
        <div className="path-row" key={row}>
          <span className="path-index">{row + 1}</span>
          {[0, 1, 2].map((axis) => (
            <input
              key={axis}
              type="number"
              className="path-coord"
              value={point[axis] ?? 0}
              step={1}
              onChange={(e) => setCoordinate(row, axis, Number(e.target.value), false)}
              onBlur={(e) => setCoordinate(row, axis, Number(e.target.value), true)}
            />
          ))}
          <button
            className="path-remove"
            disabled={path.length <= 2}
            title={path.length <= 2 ? 'a sweep needs at least two points' : 'remove this point'}
            onClick={() => onChange(path.filter((_, i) => i !== row), true)}
          >
            ×
          </button>
        </div>
      ))}
      <button
        className="export-button"
        onClick={() => {
          // Extend along the last segment's direction, so a new point lands
          // somewhere the sweep can actually use. Appending a copy of the last
          // point would make a zero-length segment, which the kernel refuses.
          const last = path[path.length - 1]
          const prev = path[path.length - 2] ?? [0, 0, 0]
          const step = [last[0] - prev[0], last[1] - prev[1], last[2] - prev[2]]
          const zero = step.every((d) => d === 0)
          const delta = zero ? [10, 0, 0] : step
          onChange([...path, [last[0] + delta[0], last[1] + delta[1], last[2] + delta[2]]], true)
        }}
      >
        Add point
      </button>
      {duplicate > 0 && (
        <p className="param-note warn">
          Points {duplicate} and {duplicate + 1} are the same. That segment has no direction, so the
          sweep would place a prism with an undefined frame — the kernel refuses it rather than
          guessing.
        </p>
      )}
    </>
  )
}


function SweepParams({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
  const blend = (node.params.blend as number) ?? 2
  const up = node.params.up as number[] | null | undefined
  const sketch = (node.params.sketch as Record<string, ParamValue>) ??
    { kind: 'circle', radius: 3 }
  const path = (node.params.path as number[][]) ?? [[0, 0, 0], [30, 0, 0]]

  return (
    <>
      <SketchEditor
        label="profile"
        sketch={sketch}
        onChange={(next, commit) => setParam('sketch', next, commit)}
      />

      <PathEditor
        path={path}
        onChange={(next, commit) => setParam('path', next, commit)}
      />

      <Slider
        label="corner blend"
        value={blend}
        min={0}
        max={20}
        step={0.5}
        onChange={(v, c) => setParam('blend', v, c)}
      />
      <p className="param-note">
        Rounds the joints between path segments. At zero the sweep is a chain of prisms with hard internal
        corners, which concentrate stress in a cast part — and the outside of each corner is left empty
        rather than mitered, costing about 0.47 profile radii of channel length at a right-angle bend.
        Blend fills that, then overfills: past roughly one profile radius the corner is bulged instead,
        larger than the path describes. The node says so when it happens.
      </p>

      <div className="param-group-label">profile roll</div>
      <label className="select-row">
        <span>up</span>
        <select
          value={up ? 'custom' : 'default'}
          onChange={(e) => setParam('up', e.target.value === 'custom' ? [0, 0, 1] : [], true)}
        >
          <option value="default">default (from world Z)</option>
          <option value="custom">fixed direction…</option>
        </select>
      </label>
      {up && (
        <>
          {['x', 'y', 'z'].map((ax, i) => (
            <Slider
              key={ax}
              label={ax}
              value={up[i] ?? 0}
              min={-1}
              max={1}
              step={0.05}
              onChange={(v, c) => {
                const next = [up[0] ?? 0, up[1] ?? 0, up[2] ?? 0]
                next[i] = v
                setParam('up', next, c)
              }}
            />
          ))}
          <p className="param-note">
            Fixes which way the profile faces along the path, projected perpendicular to the first segment.
            It only matters for a profile that is not rotationally symmetric. Without it the roll comes from
            the world Z axis, which is an arbitrary convention when the path starts vertical — a path a
            millionth of a degree off vertical was measured rolling 180° against one exactly vertical.
            A direction parallel to the first segment is refused rather than producing empty geometry.
          </p>
        </>
      )}
    </>
  )
}

/**
 * Median edge length of the display surface, as a stand-in for solve-mesh
 * node spacing.
 *
 * It is a proxy and is labelled as one: the tet mesh the solver builds is a
 * separate mesh from the surface drawn here, so this is the right order of
 * magnitude rather than the exact number `SelfContact` compares against. It
 * is what the frontend has — the store carries the display mesh only — and a
 * proxy that is honest about being one beats no guard, because a `thickness`
 * set below node spacing fails silently by letting surfaces pass between
 * samples.
 */
function useSurfaceSpacing(): number | null {
  const mesh = useDocStore((s) => s.mesh)
  if (!mesh || mesh.faces.length < 3) return null
  const v = mesh.vertices
  const lengths: number[] = []
  // Sample rather than measure every edge: this runs on every render and the
  // median of a few hundred edges is stable enough to size a warning.
  const step = Math.max(3, Math.floor(mesh.faces.length / 900) * 3)
  for (let i = 0; i + 2 < mesh.faces.length; i += step) {
    const a = mesh.faces[i] * 3
    const b = mesh.faces[i + 1] * 3
    const dx = v[a] - v[b]
    const dy = v[a + 1] - v[b + 1]
    const dz = v[a + 2] - v[b + 2]
    lengths.push(Math.sqrt(dx * dx + dy * dy + dz * dz))
  }
  if (!lengths.length) return null
  lengths.sort((p, q) => p - q)
  return lengths[Math.floor(lengths.length / 2)]
}

function ObstacleContactParams({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
  const obstacle = (node.params.obstacle as Record<string, ParamValue>) ?? { kind: 'plane' }
  const kind = (obstacle.kind as string) ?? 'plane'
  const setObs = (key: string, value: ParamValue, commit: boolean) =>
    setParam('obstacle', { ...obstacle, [key]: value }, commit)

  // A plane is exposed as a height and an up/down direction. Nobody places a
  // floor by typing a normal vector, and the kernel only ever needs point and
  // normal back, so the translation lives here.
  const normal = (obstacle.normal as number[]) ?? [0, 0, 1]
  const point = (obstacle.point as number[]) ?? [0, 0, 0]
  const solidBelow = normal[2] >= 0
  const center = (obstacle.center as number[]) ?? [0, 0, 0]

  return (
    <>
      <label className="select-row">
        <span>shape</span>
        <select
          value={kind}
          onChange={(e) => {
            const next = e.target.value
            const base: Record<string, ParamValue> =
              next === 'plane'
                ? { kind: 'plane', point: [0, 0, 0], normal: [0, 0, 1] }
                : next === 'sphere'
                  ? { kind: 'sphere', radius: 10, center: [0, 0, -20] }
                  : { kind: 'box', size: [40, 40, 10], center: [0, 0, -15] }
            setParam('obstacle', base, true)
          }}
        >
          <option value="plane">floor / plane</option>
          <option value="sphere">sphere</option>
          <option value="box">box</option>
        </select>
      </label>

      {kind === 'plane' && (
        <>
          <Slider
            label="height"
            value={point[2]}
            min={-100}
            max={100}
            step={0.5}
            onChange={(v, c) => setObs('point', [point[0], point[1], v], c)}
          />
          <label className="select-row">
            <span>solid side</span>
            <select
              value={solidBelow ? 'below' : 'above'}
              onChange={(e) => setObs('normal', e.target.value === 'below' ? [0, 0, 1] : [0, 0, -1], true)}
            >
              <option value="below">below (a floor)</option>
              <option value="above">above (a ceiling)</option>
            </select>
          </label>
        </>
      )}

      {kind === 'sphere' && (
        <Slider
          label="radius"
          value={(obstacle.radius as number) ?? 10}
          min={1}
          max={100}
          step={0.5}
          onChange={(v, c) => setObs('radius', v, c)}
        />
      )}

      {kind === 'box' && (
        <>
          <div className="param-group-label">size</div>
          {['x', 'y', 'z'].map((axis, i) => {
            const size = (obstacle.size as number[]) ?? [40, 40, 10]
            return (
              <Slider
                key={axis}
                label={axis}
                value={size[i]}
                min={1}
                max={200}
                step={1}
                onChange={(v, c) => {
                  const next = size.slice()
                  next[i] = v
                  setObs('size', next, c)
                }}
              />
            )
          })}
        </>
      )}

      {kind !== 'plane' && (
        <>
          <div className="param-group-label">center</div>
          {['x', 'y', 'z'].map((axis, i) => (
            <Slider
              key={axis}
              label={axis}
              value={center[i]}
              min={-100}
              max={100}
              step={0.5}
              onChange={(v, c) => {
                const next = center.slice()
                next[i] = v
                setObs('center', next, c)
              }}
            />
          ))}
        </>
      )}

      <Slider
        label="friction"
        value={(node.params.friction as number) ?? 0.5}
        min={0}
        max={1.5}
        step={0.05}
        onChange={(v, c) => setParam('friction', v, c)}
      />
      {((node.params.friction as number) ?? 0.5) === 0 && (
        <p className="param-note warn">
          A frictionless gripper cannot hold anything, so its payload comes out zero however well the fingers
          wrap. Zero is not the conservative choice here — it is the useless one.
        </p>
      )}
      <p className="param-note">
        Contact runs on the reference backend: the fast kernel has no contact term, so adding this makes the
        solve slower.
      </p>
    </>
  )
}

function SelfContactParams({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
  const spacing = useSurfaceSpacing()
  const thickness = (node.params.thickness as number) ?? 1.0
  const rings = (node.params.exclude_rings as number) ?? 2
  const [allowLowRings, setAllowLowRings] = useState(rings < 2)

  return (
    <>
      <Slider
        label="thickness"
        value={thickness}
        min={0.1}
        max={10}
        step={0.1}
        onChange={(v, c) => setParam('thickness', v, c)}
      />
      <p className="param-note">
        {spacing === null
          ? 'Separation held between surface nodes, in mm. Keep it at or above the solve mesh node spacing.'
          : `Display mesh edge ≈ ${spacing.toFixed(2)} mm (a proxy for solve node spacing — the solver builds its own mesh).`}
      </p>
      {spacing !== null && thickness < spacing && (
        <p className="param-note warn">
          Below the mesh spacing. A node-based check only sees contact at node resolution, so surfaces pass
          between each other's samples — silently, with a converged solve and a plausible grip force.
        </p>
      )}

      <Slider
        label="exclude rings"
        value={rings}
        min={allowLowRings ? 0 : 2}
        max={6}
        step={1}
        onChange={(v, c) => setParam('exclude_rings', v, c)}
      />
      {rings < 2 ? (
        <p className="param-note warn">
          Below 2, a surface pushes against itself everywhere at once — every node has neighbours nearer than
          any plausible thickness — and the part inflates instead of resisting contact.
        </p>
      ) : (
        <label className="select-row">
          <span>allow &lt; 2</span>
          <input
            type="checkbox"
            checked={allowLowRings}
            onChange={(e) => setAllowLowRings(e.target.checked)}
            title="Two rings is the smallest that reliably clears a node's own patch. Unlock only deliberately."
          />
        </label>
      )}
    </>
  )
}

function ArmCrossSection({ arm }: { arm: FeatureNodeData }) {
  const radius = Number(arm.params.radius ?? 15)
  const scale = 55 / radius
  return <figure className="arm-section"><svg viewBox="0 0 130 130" role="img" aria-label="Nominal cross section viewed from the tip. Chamber one is on the right, two upper left and three lower left.">
    <circle cx="65" cy="65" r="55" fill="var(--accent)" stroke="var(--emerald-border)" />
    {[0, 1, 2].map(i => {
      const theta = i * 2 * Math.PI / 3, offset = Number(arm.params.chamber_offset ?? 8) * scale
      const x = 65 + offset * Math.cos(theta), y = 65 - offset * Math.sin(theta)
      return <g key={i}><circle cx={x} cy={y} r={Number(arm.params.chamber_radius ?? 3.5) * scale} fill="var(--surface)" stroke="var(--emerald-border)" />
        <text x={x} y={y} fill="var(--text)" dominantBaseline="central" textAnchor="middle" fontSize="11">{i + 1}</text></g>
    })}
  </svg><figcaption>View from tip · +X right, +Y up<br />Body Ø {2 * radius} mm · chamber Ø {2 * Number(arm.params.chamber_radius ?? 3.5)} mm</figcaption></figure>
}

export function PneumaticArmParams({ node, setParam }: { node: FeatureNodeData; setParam: SetParamFn }) {
  const fields: [string, string, number, number][] = [
    ['length', 'length (mm)', 90, 200], ['radius', 'body radius (mm)', 15, 40],
    ['chamber_radius', 'chamber radius (mm)', 3.5, 20],
    ['chamber_offset', 'chamber offset (mm)', 8, 30], ['end_cap', 'end cap (mm)', 5, 20],
  ]
  return <>
    <ArmCrossSection arm={node} />
    <p className="param-note">Three sealed chambers around +Z, spaced 120° apart. The base is at Z = 0.</p>
    {fields.map(([key, label, fallback, max]) => <Slider key={key} label={label} value={(node.params[key] as number) ?? fallback}
      min={0.1} max={max} onChange={(v, c) => setParam(key, v, c)} />)}
    <p className="param-note warn">Uncalibrated starter geometry. No ports, fiber reinforcement or manufacturing allowance are included. A coarse preview can hide small chambers; resolve all walls before interpreting simulation.</p>
  </>
}

export function ArmSetupParams({ node, setParam, guided=false }: { node: FeatureNodeData; setParam: SetParamFn; guided?: boolean }) {
  const arm = useDocStore(s => {
    let current = s.nodes[node.inputs[0]]
    while (current && ['MaterialAssign', 'MaterialGradient'].includes(current.type)) current = s.nodes[current.inputs[0]]
    return current?.type === 'PneumaticArm' ? current : null
  })
  return <>
    {arm && <><ArmCrossSection arm={arm} />{!guided && <button onClick={() => useDocStore.getState().selectNode(arm.id)}>Edit arm dimensions</button>}</>}
    <p className="param-note">The base clamp, tip payload and three pressure regions follow the upstream arm dimensions. Chamber 1 points toward +X; chambers 2 and 3 are at 120° and 240° viewed from +Z.</p>
    {[1, 2, 3].map(i => <Slider key={i} label={`chamber ${i} (kPa)`} value={(node.params[`pressure_${i}`] as number) ?? 0}
      min={0} max={50} onChange={(v, c) => setParam(`pressure_${i}`, v, c)} />)}
    <Slider label="tip payload (g)" value={(node.params.payload_g as number) ?? 0} min={0} max={100}
      onChange={(v, c) => setParam('payload_g', v, c)} />
    <Slider label="gravity (m/s²)" value={(node.params.gravity as number) ?? 9.81} min={0} max={20} step={0.01}
      onChange={(v, c) => setParam('gravity', v, c)} />
    <p className="param-note warn">Gravity and payload act along −Z. Pressure ranges are editor controls, not safe operating limits. Physical calibration and a validated pressure envelope are still required. Fast models and positioning schedules are experimental.</p>
    <p className="param-note">Start at zero pressure, then change one chamber at a time. {guided ? 'Open Simulate for the structural solver.' : 'Open Solve & compare for the structural solver.'} A rejected chamber mesh or an unconverged solve cannot support a positioning prediction.</p>
    {!guided && <ArmBench />}
  </>
}

const FORMS: Record<string, (props: { node: FeatureNodeData; setParam: SetParamFn }) => ReactElement> = {
  PneumaticArm: PneumaticArmParams,
  ArmSetup: ArmSetupParams,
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
  Shell: ShellParams,
  LinearPattern: PatternParams,
  CircularPattern: PatternParams,
  Boolean: BooleanParams,
  MaterialAssign: MaterialAssignParams,
  MaterialGradient: MaterialGradientParams,
  RigidInclusion: RigidInclusionParams,
  FixedSupport: FixedSupportParams,
  AppliedLoad: AppliedLoadParams,
  AppliedPressure: AppliedPressureParams,
  Gravity: GravityParams,
  ObstacleContact: ObstacleContactParams,
  SelfContact: SelfContactParams,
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
  // Read before the early return: hooks cannot run conditionally.
  const allNotes = useDocStore((s) => s.nodeNotes)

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
  const notes = allNotes[node.id] ?? []

  return (
    <div className="panel param-panel">
      <h2>Parameters</h2>
      <div className="param-panel-title">
        {node.type} — {node.name}
      </div>
      {/* A library node that states its own design limit — a gripper whose
          fingers will not close, 7.4x short — used to write that to the
          server log only. It belongs where the person who placed the node is
          looking. */}
      {notes.map((note, i) => (
        <p className="param-note warn" key={i}>
          {note}
        </p>
      ))}
      {Form ? <Form node={node} setParam={setParam} /> : <p className="empty">no editable params for {node.type}</p>}
      <ExportPanel />
    </div>
  )
}
