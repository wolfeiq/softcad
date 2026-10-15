import { useEffect, useMemo, useState } from 'react'
import Slider from './Slider'
import { listMaterials } from '../api'
import { projectBusy, useDocStore } from '../store'
import type { AnalysisQuantity, MaterialPreset } from '../types'
import { STRUCTURAL_ANALYSES } from '../meshScope'
import MeshScopeNotice from './MeshScopeNotice'

/**
 * Sweep a design parameter and read how the response scales.
 *
 * This is the question the tool can actually answer. "What dimensions should
 * this be?" needs an absolute deflection, which Tier 1 is 0.36-0.56 of and
 * Tier 2 is 0.58-0.73 of. "How does the response scale with thickness?" is an
 * exponent, and an exponent is falsifiable against beam theory *independently
 * of how far off the absolute numbers are* — a systematic factor cancels out
 * of a log-log slope.
 *
 * Two things this panel must not do, both of which would undo that:
 *
 * 1. **Never present an uncertifiable exponent as an answer.** `certifiable`
 *    can be false because of the sweep's discretisation noise or the scope of
 *    the simulated meshes. Keep the server's reason with its returned values.
 * 2. **Never let the client decide what is trustworthy.** Every number here
 *    comes from a server-built `Quantity` carrying its own basis and mark.
 */

//: Responses offered, matching `sim.harness.RESPONSES`. A name not in that
//: registry is refused server-side; `tests/test_sweep_ui.py` keeps the two
//: lists in step so the UI cannot offer one that does not exist.
const RESPONSES = [
  { key: 'peak_displacement', label: 'peak displacement' },
  { key: 'mean_displacement', label: 'mean displacement' },
  { key: 'peak_displacement_x', label: 'peak displacement (x)' },
  { key: 'peak_displacement_y', label: 'peak displacement (y)' },
  { key: 'peak_displacement_z', label: 'peak displacement (z)' },
]

//: Matches the inset the trace paths use, so the mode label lines up with
//: the plotted data rather than with the SVG edge.
const W_PAD = 8

/** Server `ANALYSIS_KINDS` in the words the panel already uses for them. An
 *  unknown kind falls back to its raw name rather than being hidden, so a new
 *  analysis is merely unpolished here instead of silently unexportable. */
const ANALYSIS_LABELS: Record<string, string> = {
  parameter_sweep: 'Parameter sweep',
  material_table: 'Material comparison',
  strain_margin: 'Strain margin',
  chamber_fill: 'Chamber fill',
  convergence: 'Convergence study',
  curl_curve: 'Curl curve',
  inverse_design: 'Inverse design',
  interface_strain: 'Interface strain',
  material_fit: 'Material fit',
  rod: 'Rod deflection',
  load_sensitivity: 'Load sensitivity',
  fraction_sensitivity: 'Fraction sensitivity',
  buoyancy: 'Buoyancy',
  ballast_trim: 'Ballast and trim',
  depth_envelope: 'Depth envelope',
  waterline: 'Waterline',
  level_trim: 'Level trim',
  cavity_load: 'Cavity load at depth',
  mass_properties: 'Mass properties',
}

/**
 * Both resolutions, on one scale, in log-log.
 *
 * Two properties, and getting either wrong turns this into a picture that
 * flatters:
 *
 * 1. **One shared range across both series.** Scaling each to its own range
 *    maps them onto each other whatever their disagreement, so the noise
 *    floor renders as perfect agreement precisely when there is none.
 * 2. **Log-log, because a sweep reports a log-log slope.** On linear axes the
 *    two resolutions' constant *relative* disagreement is drawn proportional
 *    to the response: on an `x**-2.5` sweep a flat 2% offset renders as 0.30px
 *    at the small end and 3.70px at the large one, so the gap appears to grow
 *    with the value when it is flat. The exported report draws it the same
 *    way; screen and document must not disagree about one measurement.
 *
 * Falls back to linear when any value is non-positive — a log axis cannot
 * show a zero, and losing the picture is worse than an imperfect one.
 */
function Trace({ series }: { series: { name: string; xs: number[]; ys: number[] }[] }) {
  const { paths, box } = useMemo(() => {
    const rawY = series.flatMap((s) => s.ys)
    const rawX = series[0]?.xs ?? []
    if (!rawY.length || rawX.length < 2) return { paths: [], box: null }

    const logged = rawY.every((v) => v > 0) && rawX.every((v) => v > 0)
    const t = (v: number) => (logged ? Math.log10(v) : v)
    const all = rawY.map(t)
    const xs = rawX.map(t)

    const lo = Math.min(...all)
    const hi = Math.max(...all)
    const x0 = Math.min(...xs)
    const x1 = Math.max(...xs)
    const W = 260
    const H = 120
    const px = (x: number) => 8 + ((t(x) - x0) / (x1 - x0 || 1)) * (W - 16)
    const py = (y: number) => H - 8 - ((t(y) - lo) / (hi - lo || 1)) * (H - 16)
    return {
      paths: series.map((s) => s.xs.map((x, i) => `${px(x)},${py(s.ys[i])}`).join(' ')),
      box: { W, H, lo, hi, logged },
    }
  }, [series])

  if (!box) return null
  return (
    <svg width={box.W} height={box.H} style={{ background: '#181b21', borderRadius: 4 }}>
      {paths.map((p, i) => (
        <polyline
          key={i}
          points={p}
          fill="none"
          // The second trace is the alternate resolution. The gap between the
          // two IS the noise floor, so it is drawn rather than reduced to a
          // flag — a trend that hugs its own noise should look like one.
          stroke={i === 0 ? '#7fa8c9' : '#c98f5a'}
          strokeWidth={i === 0 ? 2 : 1.5}
          strokeDasharray={i === 0 ? undefined : '4 3'}
        />
      ))}
      {box.logged && (
        <text x={W_PAD} y={12} fontSize={9} fill="#6c7581">
          log-log
        </text>
      )}
    </svg>
  )
}

function QuantityTable({ quantities }: { quantities: AnalysisQuantity[] }) {
  if (!quantities.length) return null
  return (
    <table className="quantity-table">
      <tbody>
        {quantities.map((q, i) => (
          <tr key={i} className={q.qualified ? undefined : 'unqualified'}>
            <td>{q.name}</td>
            {/* the server's own rendering, including its uncertainty:
                reformatting here would drop what it already attached */}
            <td className="quantity-value">
              {q.mark}
              {q.rendered}
            </td>
            <td className="quantity-unit">
              {q.location
                ? `(${q.location.map((v) => v.toFixed(1)).join(', ')}) mm`
                : q.unit}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

export default function SweepPanel() {
  const nodes = useDocStore((s) => s.nodes)
  const order = useDocStore((s) => s.order)
  const selectedNodeId = useDocStore((s) => s.selectedNodeId)
  const analysis = useDocStore((s) => s.analysis)
  const running = useDocStore((s) => s.analysisRunning)
  const busy = useDocStore(projectBusy)
  const progress = useDocStore((s) => s.analysisProgress)
  const runSweep = useDocStore((s) => s.runSweep)
  const cancelAnalysis = useDocStore((s) => s.cancelAnalysis)
  const runMaterialTable = useDocStore((s) => s.runMaterialTable)
  const runStrainMargin = useDocStore((s) => s.runStrainMargin)
  const runChamberFill = useDocStore((s) => s.runChamberFill)
  const runConvergence = useDocStore((s) => s.runConvergence)
  const runCurlCurve = useDocStore((s) => s.runCurlCurve)
  const runInverseDesign = useDocStore((s) => s.runInverseDesign)
  const runInterfaceStrain = useDocStore((s) => s.runInterfaceStrain)
  const runLoadSensitivity = useDocStore((s) => s.runLoadSensitivity)
  const runFractionSensitivity = useDocStore((s) => s.runFractionSensitivity)
  const runBuoyancy = useDocStore((s) => s.runBuoyancy)
  const runDepthEnvelope = useDocStore((s) => s.runDepthEnvelope)
  const projectId = useDocStore((s) => s.projectId)
  const identityRequired = useDocStore((s) => !!s.revisionId || !!s.activeVariantId)

  const [parameter, setParameter] = useState('')
  const [component, setComponent] = useState(0)
  const [response, setResponse] = useState(RESPONSES[0].key)
  const [from, setFrom] = useState(8)
  const [to, setTo] = useState(22)
  const [steps, setSteps] = useState(4)
  // Break strain is a deliberate choice, not a default. It starts empty, and
  // the offered figures are only the ones this project can cite.
  const [breakStrain, setBreakStrain] = useState('')
  // Plumbing defaults are the ones this project measured against: 2 m of 2 mm
  // bore, a 2 L/min pump. Source fields start blank rather than at 0 — a blank
  // is omitted from the request, and the server then says the binding term is
  // unknown instead of asserting a pump that delivers nothing.
  const [targetPressure, setTargetPressure] = useState('20')
  const [tubeLength, setTubeLength] = useState('2000')
  const [tubeDiameter, setTubeDiameter] = useState('2')
  const [sourcePressure, setSourcePressure] = useState('')
  const [sourceFlow, setSourceFlow] = useState('')
  // Blank, and it stays blank. How deep the part runs is a fact about the
  // design rather than about the tool, so the server refuses to invent one and
  // the field does not pretend to know either. Zero is a legal answer and means
  // the surface.
  const [depth, setDepth] = useState('')
  // Geometric, ratio 2 -- what the observed order and the Richardson
  // extrapolation both assume.
  const [convResolutions, setConvResolutions] = useState('5, 10, 20')
  const [convResponse, setConvResponse] = useState(RESPONSES[0].key)
  const [curlPressures, setCurlPressures] = useState('5, 10, 15')
  const [curlAxis, setCurlAxis] = useState('x')
  const [invTarget, setInvTarget] = useState('')
  const [invLow, setInvLow] = useState('8')
  const [invHigh, setInvHigh] = useState('22')
  const [materials, setMaterials] = useState<MaterialPreset[]>([])
  useEffect(() => {
    listMaterials().then(setMaterials).catch(() => setMaterials([]))
  }, [])
  const citable = materials.filter((m) => m.elongation_at_break != null)

  // A fill time needs a cavity to fill. Checked here so the control is absent
  // with a reason rather than present and erroring on click.
  const hasPressure = order.some((id) => nodes[id]?.type === 'AppliedPressure')

  const node = selectedNodeId ? nodes[selectedNodeId] : null
  // Scalars, plus numeric vectors swept one component at a time. The
  // component index is what makes a Box `size` sweepable — section thickness
  // is `size[0]`, which is the sweep this project checks against beam theory
  // and which was reachable only from Python until it existed.
  const isNumericVector = (v: unknown): v is number[] =>
    Array.isArray(v) && v.length > 0 && v.every((x) => typeof x === 'number')
  const numericParams = node
    ? Object.entries(node.params)
        .filter(([, v]) => typeof v === 'number' || isNumericVector(v))
        .map(([k]) => k)
    : []
  const chosen = parameter && numericParams.includes(parameter) ? parameter : numericParams[0]
  const chosenValue = node && chosen ? node.params[chosen] : undefined
  const chosenIsVector = isNumericVector(chosenValue)
  const componentIndex = chosenIsVector
    ? Math.min(component, (chosenValue as number[]).length - 1)
    : undefined

  const values = useMemo(() => {
    const n = Math.max(2, Math.round(steps))
    return Array.from({ length: n }, (_, i) => from + ((to - from) * i) / (n - 1))
  }, [from, to, steps])

  const exponent = analysis?.quantities?.[0]

  // Retained analyses other than the one on screen. `retained` may be absent
  // on a message from an older server, so default it rather than crashing the
  // panel — an export list is not worth taking the results down for.
  const others = (analysis?.retained ?? []).filter((k) => k !== analysis?.kind)
  // Every retained kind in this message belongs to its displayed input revision.
  const reportUrl = (format: 'html' | 'md', kind: string) => {
    const query = new URLSearchParams({ kind })
    if (analysis?.revision_id) query.set('expected_revision_id', analysis.revision_id)
    return `/export/${encodeURIComponent(projectId!)}/report.${format}?${query}`
  }
  const canExportReport = !!analysis?.revision_id || !identityRequired

  return (
    <div className="panel sweep-panel">
      <h2>Parameter sweep</h2>

      {!order.length && <p className="empty">add a feature first</p>}

      {!!order.length && (
        <>
          {!node && <p className="empty">select a feature to sweep</p>}
          {node && !numericParams.length && (
            <p className="param-note">{node.type} has no numeric parameter to sweep.</p>
          )}
          {node && !!numericParams.length && (
            <>
              <label className="select-row">
                <span>parameter</span>
                <select value={chosen} onChange={(e) => setParameter(e.target.value)}>
                  {numericParams.map((p) => (
                    <option key={p} value={p}>{p}</option>
                  ))}
                </select>
              </label>
              {chosenIsVector && (
                <label className="select-row">
                  <span>component</span>
                  <select value={componentIndex} onChange={(e) => setComponent(Number(e.target.value))}>
                    {(chosenValue as number[]).map((_, i) => (
                      <option key={i} value={i}>
                        {['x', 'y', 'z'][i] ?? `[${i}]`}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              <label className="select-row">
                <span>response</span>
                <select value={response} onChange={(e) => setResponse(e.target.value)}>
                  {RESPONSES.map((r) => (
                    <option key={r.key} value={r.key}>{r.label}</option>
                  ))}
                </select>
              </label>
              <Slider label="from" value={from} min={0.5} max={100} step={0.5} onChange={(v) => setFrom(v)} />
              <Slider label="to" value={to} min={0.5} max={100} step={0.5} onChange={(v) => setTo(v)} />
              <Slider label="points" value={steps} min={2} max={8} step={1} onChange={(v) => setSteps(v)} />

              <button
                disabled={busy || !chosen || from === to}
                onClick={() =>
                  selectedNodeId &&
                  runSweep({
                    node_id: selectedNodeId,
                    parameter: chosen,
                    values,
                    response,
                    ...(componentIndex !== undefined ? { component: componentIndex } : {}),
                  })
                }
                title="Solves at each value, twice, at two mesh resolutions"
              >
                {running ? 'Sweeping…' : `Sweep (${2 * values.length} solves)`}
              </button>
              {running && (
                <button onClick={cancelAnalysis} title="Stop the sweep">
                  Cancel
                </button>
              )}
              {progress && (
                <p className="param-note">
                  {progress.done} / {progress.total} solves
                  {progress.done === 0 && ' — starting'}
                </p>
              )}
            </>
          )}
        </>
      )}

      <div className="param-group-label">materials</div>
      <button
        disabled={busy || !order.length}
        onClick={() => runMaterialTable()}
        title="The same part in three silicones on one shared mesh, so the tier's systematic error cancels in the ratio"
      >
        {running ? 'Comparing…' : 'Compare materials (table)'}
      </button>
      <p className="param-note">
        Quantitative because it is a ratio on a fixed mesh: one mesh and one Poisson ratio across every
        material, so the tier's systematic error is common to all of them and divides out. Runs at
        `accurate` only — preview reaches self-inconsistent fractions of closed form and an error that
        varies with stiffness is exactly what a ranking cannot have.
      </p>

      <div className="param-group-label">load sensitivity</div>
      <button
        disabled={busy || !order.length}
        onClick={() => runLoadSensitivity()}
        title="How much more it deflects per kPa, per newton, per m/s² — from the last Tier 2 solve, without solving again"
      >
        {running ? 'Working…' : 'Load sensitivity'}
      </button>
      <p className="param-note">
        The only analysis here that runs <em>no</em> solve. Loads enter the energy linearly, so one
        adjoint solve against the stiffness the last solve already built gives every load's
        derivative at once — where a finite-difference sweep would be 2N full solves. Measured
        against a central difference at h=2%: 0.086% apart.
      </p>
      <p className="param-note">
        It is the derivative of <em>this mesh's</em> answer, and a derivative carries more
        discretisation error than the quantity it differentiates: measured across three
        resolutions, peak deflection moved 1.7% between the two finest while its derivative moved
        4.9%. Read the ratio between loads before the absolute magnitude, and run a convergence
        study before trusting the magnitude itself.
      </p>
      <p className="param-note">
        Needs a <strong>Tier 2</strong> solve specifically — the adjoint is assembled at P1 and a
        `tier2_p2` result has a different node count, so it is refused by name rather than answered
        wrongly. Exact for the model that was solved, which treats pressure as a dead load: a part
        that deforms far enough to turn its own loaded face is outside what this number covers.
      </p>

      <div className="param-group-label">buoyancy</div>
      <button
        disabled={busy}
        onClick={() => runBuoyancy(false)}
        title="Held fully submerged: does it sink, and which way up does it hang"
      >
        {running ? 'Working…' : 'Buoyancy (sealed cavities)'}
      </button>
      <button
        disabled={busy}
        onClick={() => runBuoyancy(true)}
        title="The other bound: every enclosed cavity taken as flooded"
      >
        {running ? 'Working…' : 'Buoyancy (flooded)'}
      </button>
      <p className="param-note">
        Displaced volume is the <em>watertight envelope</em>, not the solid: a submerged part
        pushes aside everything inside its outer surface, sealed gas-filled cavities included.
        The solid is what the mass readout measures, and using its centroid as the centre of
        buoyancy puts that centre exactly on the centre of mass for any single-material part
        &mdash; reporting every such part as neutrally stable.
      </p>
      <p className="param-note">
        <strong>Positive separation is stable.</strong> A <em>submerged</em> body rights itself
        when its centre of buoyancy sits above its centre of mass. That is the opposite of the
        boat rule: there is no waterplane, so the metacentre sits at the centre of buoyancy and
        a hull's trick of being stable with B below G is not available.
      </p>
      <p className="param-note">
        Two buttons because the tool cannot tell a flooded chamber from a sealed one &mdash; that
        is a design fact, and sealed-cavity flagging is not built. On a part with no enclosed
        void the two give the same number. This is hydrostatics and changes no solve: a
        submerged part is still solved as a part in air, with no added mass and no drag, so a
        part this calls stable may still be unswimmable.
      </p>

      <div className="param-group-label">depth envelope</div>
      {!hasPressure ? (
        <p className="param-note">
          No pressure boundary condition on this part. A depth envelope is what a chamber has left
          to push with once the water has taken its share, so there has to be a chamber pressure
          for it to take from.
        </p>
      ) : (
        <>
          <label className="select-row">
            <span>depth m</span>
            <input type="number" min={0} step={0.5} value={depth}
                   onChange={(e) => setDepth(e.target.value)} />
          </label>
          <button
            disabled={busy || depth === ''}
            onClick={() => runDepthEnvelope(Number(depth), 'fresh')}
            title="Ambient, effective gauge and cancellation depth in fresh water"
          >
            {running ? 'Working…' : 'Depth envelope (fresh)'}
          </button>
          <button
            disabled={busy || depth === ''}
            onClick={() => runDepthEnvelope(Number(depth), 'sea')}
            title="The same, in sea water — 2.7% denser, so it cancels 2.6% shallower"
          >
            {running ? 'Working…' : 'Depth envelope (sea)'}
          </button>
          <p className="param-note">
            Every pressure in this app is <strong>gauge, referenced to atmosphere</strong>. Submerged,
            the surroundings sit at atmosphere + &rho;gh, and what inflates a chamber is the
            difference across its wall &mdash; so a chamber specified at 20 kPa, the condition the
            actuator library quotes its headline figures at, has nothing left at 2.04 m in fresh
            water.
          </p>
          <p className="param-note">
            A chamber driven <em>below</em> its surroundings is the opposite case and gets its own
            reading. The water does not cancel a suction, it adds to it &mdash; so instead of a
            cancellation depth there is a <strong>load-doubling depth</strong>, where the column
            alone matches the design suction and the wall carries twice what it carried on the
            bench. A &minus;20 kPa chamber reaches that at the same 2.04 m.
          </p>
          <p className="param-note">
            The depth field starts blank on purpose. It is the one input here the tool cannot guess:
            a default depth would be a number this program made up about your design, sitting at the
            top of a report about your part.
          </p>
          <p className="param-note">
            This says what pressure the surroundings apply and <em>never</em> whether the part
            survives it &mdash; that is a shell-buckling question needing a measured modulus, and
            this project has none. It also does not correct the chamber-fill figures, which are
            still dry-air numbers; that is a separate defect against chamber fill.
          </p>
        </>
      )}

      <div className="param-group-label">fraction sensitivity</div>
      <button
        disabled={busy || !order.length}
        onClick={() => runFractionSensitivity()}
        title="Where material should go — per element, from the last Tier 2 solve, without solving again"
      >
        {running ? 'Working…' : 'Fraction sensitivity'}
      </button>
      <p className="param-note">
        Which <em>elements</em> of the mesh most want more material. One adjoint solve covers all of
        them — the adjoint does not care how many parameters there are, only how many degrees of
        freedom — where a finite-difference sweep would be 2N full solves. Checked against
        re-solved central differences on the three strongest elements: 0.169%, 0.683% and 0.079%.
      </p>
      <p className="param-note">
        This is <strong>not</strong> d(deflection)/d(wall&nbsp;thickness), and the difference is the
        point. A feature-tree parameter has no gradient here: the mesh is regenerated from the SDF
        rather than morphed, so nothing relates the parameter to where the nodes went. Measured on a
        shelled box, a 0.1% and a 1% wall change left the mesh counts untouched while a 10% change
        moved the element count &mdash; the discretisation moves in steps, so there is nothing for the
        identity to attach to. The retained tet mesh is a fixed grid for one solve, and this answers
        <em>where material should be</em> on it.
      </p>
      <p className="param-note">
        Read the <em>concentration</em> first. If the strongest tenth of elements carry little more
        than a tenth of the total, the field is flat and there is no layout to find; the reference
        beam reads 3.29x. Then read the ranking, and the element centroids before the values — a
        derivative at this tier carries several times the discretisation error of the deflection
        it comes from — measured on a beam, 1.7% against 4.9% between its two finest meshes. A
        per-element colour field in the viewport is the next slice.
      </p>

      <div className="param-group-label">interface strain</div>
      <button
        disabled={busy || !order.length}
        onClick={() => runInterfaceStrain()}
        title="Strain at the elements spanning a stiffness change, from the last solve plus one more"
      >
        {running ? 'Working…' : 'Interface strain'}
      </button>
      <p className="param-note">
        Needs a solve and a second material. A whole-part peak finds the sharpest <em>geometry</em>;
        this finds the stiffest <em>gradient</em>, which is where a soft robot actually tears — a
        rigid palm meeting a compliant finger.
      </p>
      <p className="param-note">
        Read the <strong>share of the part&apos;s own peak</strong> rather than the magnitude. A linear
        tet cannot represent a strain discontinuity, so a spanning element reports a smear of both
        sides and under-states the soft one; and the interface&apos;s width comes from the material
        blend rather than from the design. The ranking and the location survive both.
      </p>

      <div className="param-group-label">inverse design</div>
      {!node || !numericParams.length ? (
        <p className="param-note">
          Select a feature with a numeric parameter. Inverse design searches one parameter for
          the value that hits a target, so it needs to know which one.
        </p>
      ) : (
        <>
          <label className="select-row">
            <span>target</span>
            <input type="number" step={0.5} value={invTarget}
                   onChange={(e) => setInvTarget(e.target.value)} />
          </label>
          <label className="select-row">
            <span>search from</span>
            <input type="number" step={1} value={invLow}
                   onChange={(e) => setInvLow(e.target.value)} />
          </label>
          <label className="select-row">
            <span>to</span>
            <input type="number" step={1} value={invHigh}
                   onChange={(e) => setInvHigh(e.target.value)} />
          </label>
          <button
            disabled={busy || !chosen || !invTarget}
            onClick={() => runInverseDesign({
              node_id: selectedNodeId as string,
              parameter: chosen,
              ...(componentIndex !== undefined ? { component: componentIndex } : {}),
              response,
              target: Number(invTarget),
              bounds: [Number(invLow), Number(invHigh)],
            })}
            title="Bisects the parameter for the value whose response equals the target"
          >
            {running ? 'Searching…' : `Solve for ${chosen || 'parameter'}`}
          </button>
          <p className="param-note">
            Both ends of the bracket are solved first. A target they do not straddle is refused,
            and the message says what range the design <em>can</em> reach — which is the useful
            half of that answer.
          </p>
          <p className="param-note">
            <strong>Marked unverified unless a noise floor is supplied.</strong> A root quoted
            without a tolerance implies one it has not earned. Run a parameter sweep over the same
            parameter first; its noise floor is measured in exactly the terms this needs. An
            unmeasured uncertainty is not a small one.
          </p>
        </>
      )}

      <div className="param-group-label">curl curve</div>
      {!hasPressure ? (
        <p className="param-note">
          No pressure boundary condition. A curl curve sweeps the pressure driving a bending
          actuator, so there has to be one.
        </p>
      ) : (
        <>
          <label className="select-row">
            <span>kPa sweep</span>
            <input type="text" value={curlPressures}
                   onChange={(e) => setCurlPressures(e.target.value)} />
          </label>
          <label className="select-row">
            <span>long axis</span>
            <select value={curlAxis} onChange={(e) => setCurlAxis(e.target.value)}>
              <option value="x">x</option>
              <option value="y">y</option>
              <option value="z">z</option>
            </select>
          </label>
          <button
            disabled={busy || !order.length}
            onClick={() => runCurlCurve(
              curlPressures.split(',').map((p) => Number(p.trim())).filter((p) => p > 0),
              curlAxis,
            )}
            title="Sweeps pressure and fits an arc to the centreline at each, twice per pressure"
          >
            {running ? 'Sweeping…' : 'Curl curve'}
          </button>
          <p className="param-note">
            <strong>Two solves per pressure.</strong> Curl is signed and small compared with the
            deformation carrying it, which is exactly where the mesh's own handedness wins — on the
            finger this machinery was built for, the raw answer was 10.5x artifact. Both cell splits
            are solved and averaged, and the leftover ratio is reported.
          </p>
          <p className="param-note">
            <strong>Never certifiable, and not for a fixable reason.</strong> A trustworthy curl
            needs a symmetric control — the same part with the asymmetry removed, whose true
            curvature is exactly zero — and that is a different document, so this cannot make one.
            An unmeasured noise floor is not a small one: on the reference finger the signal came in
            at 0.86 of its own floor, and that took five sessions to spot.
          </p>
        </>
      )}

      <div className="param-group-label">convergence</div>
      <label className="select-row">
        <span>watch</span>
        <select value={convResponse} onChange={(e) => setConvResponse(e.target.value)}>
          {RESPONSES.map((r) => (
            <option key={r.key} value={r.key}>{r.label}</option>
          ))}
        </select>
      </label>
      <label className="select-row">
        <span>resolutions</span>
        <input type="text" value={convResolutions}
               onChange={(e) => setConvResolutions(e.target.value)} />
      </label>
      <button
        disabled={busy || !order.length}
        onClick={() => runConvergence(
          convResolutions.split(',').map((r) => Number(r.trim())).filter((r) => r > 0),
          convResponse,
        )}
        title="Solves the same part at each resolution and reports whether the answer settles"
      >
        {running ? 'Refining…' : 'Convergence study'}
      </button>
      <p className="param-note">
        One solve per resolution, and the last one is the expensive one. Geometric by default
        (ratio 2) because the observed order and the Richardson extrapolation both assume each
        refinement halves the cell size; an uneven sequence still produces both numbers and they
        quietly mean less, so the result says so.
      </p>
      <p className="param-note">
        A converged answer is not a correct one — a systematically wrong formulation converges
        beautifully to the wrong number. This rules out discretisation error, which is one of the
        two things that can be wrong. Three resolutions minimum, because the guard that catches a
        sequence reversing and cancelling needs an observed order, and two points do not have one.
      </p>

      <div className="param-group-label">chamber fill</div>
      {!hasPressure ? (
        <p className="param-note">
          No pressure boundary condition on this part. A fill time is the time to pressurise a
          cavity, so there has to be one — add an AppliedPressure and this becomes available.
        </p>
      ) : (
        <>
          <label className="select-row">
            <span>target kPa</span>
            <input type="number" min={0.1} step={1} value={targetPressure}
                   onChange={(e) => setTargetPressure(e.target.value)} />
          </label>
          <label className="select-row">
            <span>tube mm</span>
            <input type="number" min={1} step={100} value={tubeLength}
                   onChange={(e) => setTubeLength(e.target.value)} />
          </label>
          <label className="select-row">
            <span>bore mm</span>
            <input type="number" min={0.1} step={0.5} value={tubeDiameter}
                   onChange={(e) => setTubeDiameter(e.target.value)} />
          </label>
          <label className="select-row">
            <span>source kPa</span>
            <input type="number" min={0} step={10} value={sourcePressure}
                   onChange={(e) => setSourcePressure(e.target.value)} />
          </label>
          <label className="select-row">
            <span>pump L/min</span>
            <input type="number" min={0} step={0.5} value={sourceFlow}
                   onChange={(e) => setSourceFlow(e.target.value)} />
          </label>
          <button
            disabled={busy || !order.length}
            onClick={() =>
              runChamberFill({
                target_pressure: Number(targetPressure),
                tube_length: Number(tubeLength),
                tube_diameter: Number(tubeDiameter),
                // Omitted rather than zeroed when blank. Without a source
                // pressure there is no choking check, and `choked: false` then
                // means "not checked" rather than "not choked"; without a flow
                // capacity only the tube term exists and the server says the
                // binding term is unknown. A 0 would assert a pump that cannot
                // deliver anything and report an infinite fill.
                ...(sourcePressure ? { source_pressure: Number(sourcePressure) } : {}),
                ...(sourceFlow ? { source_flow: Number(sourceFlow) } : {}),
              })
            }
            title="Solves the chamber at two low pressures to measure dV/dP, then fills it through the tube"
          >
            {running ? 'Working…' : 'Chamber fill + vent'}
          </button>
          <p className="param-note">
            Three solves: the chamber at two low pressures plus a zero reference, differenced to get
            dV/dP. Sampled low on purpose — compliance is flat to 1.5% from 1 to 5 kPa on a hollow
            sphere and 2.7x larger at 20 kPa, where the chamber has nearly doubled. Treating it as
            rigid instead under-predicts the fill of anything soft by the same 2.7x.
          </p>
          <p className="param-note">
            Read as a comparison between two chambers, never as a pump-sizing figure: Tier 1's
            pressure response is measured at 0.09–0.13 of closed form, so the compliance underneath
            these times carries an 8–11x under-prediction. The result is never marked certifiable
            for that reason alone.
          </p>
        </>
      )}

      <div className="param-group-label">strain</div>
      <label className="select-row">
        <span>break strain</span>
        <select value={breakStrain} onChange={(e) => setBreakStrain(e.target.value)}>
          <option value="">none — report peak only</option>
          {citable.map((m) => (
            <option key={m.key} value={String(m.elongation_at_break)}>
              {m.name} — {((m.elongation_at_break as number) * 100).toFixed(0)}%
            </option>
          ))}
        </select>
      </label>
      {materials.length > 0 && citable.length < materials.length && (
        <p className="param-note">
          {materials.length - citable.length} of {materials.length} presets have no citable elongation at
          break, so they are not offered. A margin against a guessed figure would be confident and made up.
        </p>
      )}
      <button
        disabled={busy || !order.length}
        onClick={() => runStrainMargin(breakStrain ? Number(breakStrain) : undefined)}
        title="Peak strain and where it is, from the last solve plus one more at a second resolution"
      >
        {running ? 'Working…' : 'Strain margin'}
      </button>
      <p className="param-note">
        Needs a solve first. Peak location and peak magnitude are reported separately: the location holds
        across mesh resolutions (measured moving 1.7 mm, a sixth of a cell) where the magnitude moves 10.8%
        over the same refinement.
      </p>

      {analysis && (
        <div className="sweep-result">
          {(analysis.meshDiagnostics !== undefined || STRUCTURAL_ANALYSES.has(analysis.kind)) &&
            <MeshScopeNotice diagnostics={analysis.meshDiagnostics} label="Analysis meshes" />}
          {analysis.kind !== 'parameter_sweep' ? (
            <QuantityTable quantities={analysis.quantities} />
          ) : analysis.certifiable ? (
            <>
              <div className="param-group-label">{exponent?.name}</div>
              <div className="sweep-exponent">{exponent?.rendered}</div>
              <p className="param-note">{exponent?.basis}</p>
            </>
          ) : (
            /* Deliberately not a headline number with a warning beside it. An
               uncertifiable sweep is a rejected measurement: the value is
               shown small, marked, and described as what it is. */
            <>
              <div className="param-group-label warn">unqualified estimate</div>
              <p className="param-note warn">
                This exponent does not meet the analysis qualification checks. Review the mesh scope,
                basis and result notes before using the estimate; numerical completion alone does not establish a valid design trend.
              </p>
              <p className="param-note">
                measured {exponent?.mark} {exponent?.rendered} {exponent?.unit}
              </p>
            </>
          )}

          <Trace series={analysis.series} />
          <p className="param-note">
            Solid: primary resolution. Dashed: a second, coarser one. The gap between them is this sweep's
            noise floor. Drawn log-log on one shared scale — the same space the exponent is fitted in, so a
            constant relative disagreement shows as a constant gap rather than one that grows with the
            response.
          </p>

          <details>
            <summary>{analysis.envelope.summary}</summary>
            <ul>
              {analysis.envelope.caveats.map((c, i) => (
                <li key={i}>{c}</li>
              ))}
            </ul>
          </details>

          {analysis.notes.map((n, i) => (
            <p className="param-note" key={i}>{n}</p>
          ))}

          {/* The export existed as a route with nothing pointing at it, which
              is the same as not existing for anyone who does not read the
              server. Rendered as a link rather than a fetch-and-blob on
              purpose: the browser saves the report's own HTML, marks and
              envelope included, instead of this panel re-rendering the numbers
              and getting a second chance to drop a caveat.

              These two export the analysis ON SCREEN. The server keeps one
              report per kind, so anything else still retained is listed
              separately below rather than folded in here — a single button
              that sometimes meant a different run than the one displayed is
              the confusion this panel used to have. */}
          {projectId && !canExportReport && <p className="param-note">Run the analysis again to export reports with their input revision.</p>}
          {projectId && canExportReport && (
            <p className="param-note">
              <a
                className="export-link"
                href={reportUrl('html', analysis.kind)}
                target="_blank"
                rel="noreferrer"
                title="The report above as a standalone page, with its marks, envelope and traces"
              >
                Export this report (HTML)
              </a>
              {' · '}
              <a
                className="export-link"
                href={reportUrl('md', analysis.kind)}
                target="_blank"
                rel="noreferrer"
                title="Markdown carries the numbers and marks but not the chart"
              >
                Markdown
              </a>
            </p>
          )}

          {/* Everything else the server still holds. A sweep followed by a
              strain margin used to leave the sweep unexportable — the second
              overwrote the first, and the only symptom was a downloaded file
              describing a different analysis than the one meant. `retained`
              comes from the server rather than from what this component
              remembers running. Geometry-dependent reports are dropped after
              edits; independent material-fit reports may remain. */}
          {projectId && canExportReport && others.length > 0 && (
            <>
              <div className="param-group-label">also still exportable</div>
              <p className="param-note">
                Kept from earlier this session. Geometry-dependent reports describe the current
                design and are cleared when it changes. Material-fit reports depend on their supplied
                data and can remain available after geometry edits.
              </p>
              <ul className="retained-list">
                {others.map((kind) => (
                  <li key={kind}>
                    {ANALYSIS_LABELS[kind] ?? kind}
                    {': '}
                    <a
                      className="export-link"
                      href={reportUrl('html', kind)}
                      target="_blank"
                      rel="noreferrer"
                    >
                      HTML
                    </a>
                    {' · '}
                    <a
                      className="export-link"
                      href={reportUrl('md', kind)}
                      target="_blank"
                      rel="noreferrer"
                    >
                      Markdown
                    </a>
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
      )}
    </div>
  )
}
