import { useEffect, useMemo, useState } from 'react'
import { listEnvelopes, type TierEnvelope } from '../api'
import { projectBusy, solveDelta, tierLabel, useDocStore, type AnimateMode, type Quality } from '../store'
import type { ParamValue, ProjectSummary } from '../types'
import { ShellCreate } from './ShellAuthoring'
import { PatternCreate } from './PatternAuthoring'
import MeshScopeNotice from './MeshScopeNotice'
import SimulationPreflightNotice from './SimulationPreflightNotice'
import './advancedToolbar.css'

interface ToolbarProps {
  projects: ProjectSummary[]
  onNewProject: () => void
  onSwitchProject: (id: string) => void
  embedded?: boolean
}

/**
 * Everything you can start a part with.
 *
 * Two groups, because they are different ways of thinking. Primitives are
 * blocks you rough a shape out of. Profile operations take a 2D sketch into
 * 3D, which is how parts are actually drawn — and for pneumatic soft robots
 * especially, since bladders, bellows, diaphragms and channels are surfaces
 * of revolution or constant-section runs rather than assemblies of boxes.
 *
 * Defaults are sized to be visible in the default view and immediately
 * editable, not to be right. A shape that lands off screen or invisibly
 * small reads as a broken button.
 */
const SHAPES: { label: string; type: string; params: Record<string, ParamValue> }[] = [
  { label: 'Box', type: 'Box', params: { size: [20, 20, 20] } },
  { label: 'Sphere', type: 'Sphere', params: { radius: 10 } },
  { label: 'Cylinder', type: 'Cylinder', params: { radius: 10, height: 30, axis: 'z' } },
  { label: 'Cone', type: 'Cone', params: { radius: 10, height: 25, axis: 'z' } },
  { label: 'Torus', type: 'Torus', params: { major_radius: 15, minor_radius: 5, axis: 'z' } },
  {
    label: 'Extrude profile',
    type: 'SketchExtrude',
    params: { sketch: { kind: 'rectangle', width: 20, height: 10 }, distance: 30, axis: 'z' },
  },
  {
    label: 'Revolve profile',
    type: 'Revolve',
    // offset from the axis, so it revolves into a tube rather than a solid
    params: { sketch: { kind: 'rectangle', width: 6, height: 30, center: [12, 0] }, axis: 'z' },
  },
  {
    label: 'Loft profiles',
    type: 'Loft',
    params: {
      sketch_a: { kind: 'circle', radius: 12 },
      sketch_b: { kind: 'rectangle', width: 10, height: 10 },
      distance: 30,
      axis: 'z',
    },
  },
  {
    label: 'Sweep along path',
    type: 'Sweep',
    params: {
      sketch: { kind: 'circle', radius: 4 },
      path: [[-20, 0, 0], [0, 0, 0], [0, 20, 0]],
      blend: 2,
    },
  },
]

export default function Toolbar({ projects, onNewProject, onSwitchProject, embedded = false }: ToolbarProps) {
  const projectId = useDocStore((s) => s.projectId)
  const projectName = useDocStore((s) => s.projectName)
  const status = useDocStore((s) => s.status)
  const errorMessage = useDocStore((s) => s.errorMessage)
  const undo = useDocStore((s) => s.undo)
  const redo = useDocStore((s) => s.redo)
  const addNode = useDocStore((s) => s.addNode)
  const nodes = useDocStore((s) => s.nodes)
  const order = useDocStore((s) => s.order)
  const viewMode = useDocStore((s) => s.viewMode)
  const setViewMode = useDocStore((s) => s.setViewMode)
  const fitView = useDocStore((s) => s.fitView)
  const requestSolve = useDocStore((s) => s.requestSolve)
  const solving = useDocStore((s) => s.solving)
  const solve = useDocStore((s) => s.solve)
  const baselineSolve = useDocStore((s) => s.baselineSolve)
  // Selected as two slices and combined here rather than with a
  // `useDocStore(solveDelta)` selector: `solveDelta` builds a fresh object
  // every call, and zustand v5 reads the selector as the store snapshot, so
  // an unstable identity re-renders on every store touch.
  const delta = useMemo(() => solveDelta(solve, baselineSolve), [solve, baselineSolve])
  const showSolved = useDocStore((s) => s.showSolved)
  const setShowSolved = useDocStore((s) => s.setShowSolved)
  const requestAnimation = useDocStore((s) => s.requestAnimation)
  const requestComparison = useDocStore((s) => s.requestComparison)
  const animating = useDocStore((s) => s.animating)
  const animationProgress = useDocStore((s) => s.animationProgress)
  // Both of these used to default to the least trustworthy option.
  // `preview` cannot rank materials at all — `compare_materials` raises on it —
  // and its measured error on a pressurised part is ~45%, so it is a preview
  // in the literal sense. `dynamic` frames are not equilibria and their
  // settling time is set by the damping constant rather than the material,
  // so it is the mode to read for character and not for numbers.
  const [quality, setQuality] = useState<Quality>('accurate')
  const [animateMode, setAnimateMode] = useState<AnimateMode>('ramp')
  const [shape, setShape] = useState<string>('Box')

  const lastId = order[order.length - 1]
  const canEdit = status === 'connected' && projectId !== null
  const canUseModel = canEdit && order.length > 0
  const computing = useDocStore(projectBusy)

  // Fetched once per session; the envelope is a property of the build, not of
  // the document. Keyed to the selected tier so the strip describes what the
  // Solve button will actually run.
  const [envelopes, setEnvelopes] = useState<TierEnvelope[]>([])
  useEffect(() => {
    listEnvelopes()
      .then(setEnvelopes)
      .catch(() => setEnvelopes([]))
  }, [])
  const envelope = envelopes.find(
    (e) => e.key === (quality === 'accurate' || quality === 'preview' ? 'tier1' : quality),
  )

  // Contact forces the solver onto the numpy backend, because the XLA kernel
  // has no contact term. That is a real slowdown with no visible cause, so it
  // is reported rather than left for the user to attribute to the tool.
  const hasContact = order.some(
    (id) => nodes[id]?.type === 'ObstacleContact' || nodes[id]?.type === 'SelfContact',
  )

  return (
    <div className={`toolbar advanced-toolbar${embedded ? ' advanced-toolbar-embedded' : ''}`}>
      {!embedded && (
        <div className="advanced-project-controls">
          <span className="brand">softcad</span>

          <select aria-label="Project" title="Choose a project to open or reconnect" value={projectId ?? ''} onChange={(e) => onSwitchProject(e.target.value)}>
            <option value="" disabled>Select project…</option>
            {projects.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>
          <button onClick={onNewProject}>New</button>

          <span className="divider" />

          <button onClick={undo} disabled={!canEdit} title="Undo">
            ↶ Undo
          </button>
          <button onClick={redo} disabled={!canEdit} title="Redo">
            ↷ Redo
          </button>

        </div>
      )}

      <p className="advanced-toolbar-hint">
        {canEdit
          ? 'Open a group to add features, set loads, or run a deformation solve.'
          : 'Open a project and connect to use the advanced tools.'}
      </p>
      <div className="advanced-command-groups">
        <details className="advanced-command-group" name="advanced-cad-commands">
          <summary>Shape tools <span>Add & combine</span></summary>
          <fieldset className="advanced-command-content" disabled={!canEdit}>
            <legend className="advanced-visually-hidden">Shape tools</legend>
            <div className="advanced-command-row">
              <label className="advanced-control-label">
                Shape
                <select
                  value={shape}
                  onChange={(e) => setShape(e.target.value)}
                  title="What to start the part with"
                >
                  <optgroup label="primitives">
                    {SHAPES.slice(0, 5).map((s) => (
                      <option key={s.type} value={s.type}>
                        {s.label}
                      </option>
                    ))}
                  </optgroup>
                  <optgroup label="from a profile">
                    {SHAPES.slice(5).map((s) => (
                      <option key={s.type} value={s.type}>
                        {s.label}
                      </option>
                    ))}
                  </optgroup>
                </select>
              </label>
              <button
                onClick={() => {
                  const chosen = SHAPES.find((s) => s.type === shape)
                  if (chosen) addNode(chosen.type, { ...chosen.params }, [])
                }}
                title="Add this shape to the feature tree"
              >
                + Add
              </button>
              <button
                disabled={!lastId || order.length < 2}
                onClick={() => {
                  const ids = order.slice(-2)
                  if (ids.length === 2) addNode('SmoothUnion', { k: 2.0 }, ids)
                }}
                title="Smooth-union the last two features in the tree"
              >
                + Smooth Union (last 2)
              </button>
              {/* Body first, insert second — the order the node compiles in, and the
          order the tree lists them. Placing it needs two features for the
          same reason Smooth Union does: an inclusion is a relationship
          between a body and something put inside it, not a shape. */}
              <button
                disabled={!lastId || order.length < 2}
                onClick={() => {
                  const ids = order.slice(-2)
                  if (ids.length === 2) {
                    addNode('RigidInclusion', { preset: 'pla', kind: 'stiffener' }, ids)
                  }
                }}
                title="Declare the last feature as a rigid insert inside the one before it"
              >
                + Rigid Insert (last 2)
              </button>

            </div>
            <ShellCreate />
            <PatternCreate />
            <div className="advanced-command-row">
              <span className="advanced-row-label">Soft robot shapes</span>
              <button
                onClick={() =>
                  addNode('FingerActuator', {
                    length: 60, width: 20, height: 15, wall: 2.5,
                    chamber_count: 5, chamber_gap: 2, strain_limiting_layer: 3,
                  }, [])
                }
                title="PneuNet-style bending finger"
              >
                + Finger
              </button>
              <button
                onClick={() =>
                  addNode('Gripper', {
                    finger_count: 3, palm_radius: 25, palm_thickness: 8,
                    finger_length: 60, finger_width: 18, finger_height: 14, blend: 3,
                  }, [])
                }
                title="Radial gripper: fingers around a palm"
              >
                + Gripper
              </button>
              <button
                onClick={() => addNode('Bellows', { length: 40, radius: 8, count: 4, groove_radius: 1.5, blend: 0.5 }, [])}
                title="Grooved extending tube"
              >
                + Bellows
              </button>
              <button
                onClick={() => addNode('CompliantHinge', { length: 40, width: 20, thickness: 8, web_thickness: 1.5 }, [])}
                title="Living hinge — a block thinned across a line"
              >
                + Hinge
              </button>

            </div>
          </fieldset>
        </details>

        <details className="advanced-command-group" name="advanced-cad-commands">
          <summary>Materials & loads <span>Assign & constrain</span></summary>
          <fieldset className="advanced-command-content" disabled={!canUseModel}>
            <legend className="advanced-visually-hidden">Materials and loads</legend>
            {!order.length && <p className="advanced-group-help">Add a shape before assigning materials or loads.</p>}
            <div className="advanced-command-row">
              <button
                disabled={!lastId}
                onClick={() => lastId && addNode('MaterialAssign', { preset: 'ecoflex_00_30' }, [lastId])}
                title="Assign a material to the last feature"
              >
                + Material
              </button>
              <button
                disabled={!lastId}
                onClick={() =>
                  lastId &&
                  addNode(
                    'MaterialGradient',
                    { from_preset: 'pla', to_preset: 'ecoflex_00_30', start: 0, end: 40, axis: 'z', mixing: 'voigt' },
                    [lastId],
                  )
                }
                title="Grade one material into another across the last feature"
              >
                + Gradient
              </button>

            </div>
            <div className="advanced-command-row">
              <button
                disabled={!lastId}
                onClick={() =>
                  lastId &&
                  addNode(
                    'FixedSupport',
                    { selector_kind: 'half_space', selector_params: { axis: 'z', value: 2.0, side: 'below' } },
                    [lastId],
                  )
                }
                title="Anchor a region — required before solving"
              >
                + Fix
              </button>
              <button
                disabled={!lastId}
                onClick={() =>
                  lastId &&
                  addNode(
                    'AppliedLoad',
                    {
                      selector_kind: 'half_space',
                      selector_params: { axis: 'z', value: 32.0, side: 'above' },
                      force: [0.05, 0, 0],
                    },
                    [lastId],
                  )
                }
                title="Apply a force to a region"
              >
                + Load
              </button>
              <button
                disabled={!lastId}
                onClick={() =>
                  lastId &&
                  addNode(
                    'ObstacleContact',
                    { obstacle: { kind: 'plane', point: [0, 0, 0], normal: [0, 0, 1] }, friction: 0.5 },
                    [lastId],
                  )
                }
                title="A rigid obstacle the part presses against — a floor, a sphere, a box"
              >
                + Obstacle
              </button>
              <button
                disabled={!lastId}
                onClick={() => lastId && addNode('SelfContact', { thickness: 1.0, exclude_rings: 2 }, [lastId])}
                title="Stop the part passing through itself — required for a closing gripper"
              >
                + Self-contact
              </button>

            </div>
          </fieldset>
        </details>

        <details className="advanced-command-group" name="advanced-cad-commands">
          <summary>Solve & compare <span>Deformation</span></summary>
          <fieldset className="advanced-command-content" disabled={!canUseModel}>
            <legend className="advanced-visually-hidden">Solve and compare</legend>
            {!order.length && <p className="advanced-group-help">Add a shape and define its material, supports and loads before solving.</p>}
            <SimulationPreflightNotice quality={quality} />
            <div className="advanced-command-row">
              <label className="advanced-control-label advanced-solve-tier">
                Solve tier
                <select value={quality} onChange={(e) => setQuality(e.target.value as Quality)} title="Solve tier">
                  <option value="preview">Tier 1 preview — ranking only</option>
                  <option value="accurate">Tier 1 refined</option>
                  <option value="tier2">Tier 2 hyperelastic</option>
                  {/* Last, and labelled with its cost. Its own envelope records a seed
            part at 175 CPU-minutes, and the interactive path caps it at
            TIER2_MAX_ITERATIONS = 40 — so the likely outcome of picking the
            most-accurate-sounding option is a long wait ending in
            `converged: false`. Demoted rather than removed: uncapped, called
            directly, it is the most accurate thing here. */}
                  <option value="tier2_p2">Tier 2 quadratic — very slow, usually hits the iteration cap</option>
                </select>
              </label>
              <button
                onClick={() => requestSolve(quality)}
                disabled={computing}
                title={
                  quality === 'tier2_p2'
                    ? 'Tier 2 on quadratic elements: 0.87 of closed form against 0.51 for linear, on the same mesh. Slowest — ten nodes per element, so it meshes coarser.'
                    : quality === 'tier2'
                      ? 'Tier 2: conforming mesh + hyperelastic static solve (slow, accurate)'
                      : 'Tier 1: coarse tets + XPBD (fast estimate)'
                }
              >
                {solving ? '… Solving' : '▶ Solve'}
              </button>
              {solve && (
                <button
                  className={showSolved ? 'active' : ''}
                  onClick={() => setShowSolved(!showSolved)}
                  title="Toggle between the solved and undeformed shape"
                >
                  {showSolved ? '● Deformed' : '○ Deformed'}
                </button>
              )}

            </div>
            <div className="advanced-command-row">
              <label className="advanced-control-label">
                Animation mode
                <select
                  value={animateMode}
                  onChange={(e) => setAnimateMode(e.target.value as AnimateMode)}
                  title="Dynamic shows the wobble; quasi-static shows the deformation path"
                >
                  <option value="dynamic">dynamic</option>
                  <option value="ramp">load ramp</option>
                </select>
              </label>
              <button
                onClick={() => requestAnimation(animateMode, animateMode === 'ramp' ? 10 : 32)}
                disabled={computing}
                title="Compute and play the deformation"
              >
                {animating
                  ? animationProgress
                    ? `… ${animationProgress.done}/${animationProgress.total}`
                    : '… Animating'
                  : '⏵ Animate'}
              </button>
              <button
                onClick={() => requestComparison()}
                disabled={computing}
                title="Deform the same part in three silicones side by side, on one shared deflection scale"
              >
                ⧉ Compare materials
              </button>

            </div>
          </fieldset>
        </details>

        <details className="advanced-command-group" name="advanced-cad-commands">
          <summary>View <span>Frame & color</span></summary>
          <fieldset className="advanced-command-content" disabled={!canUseModel}>
            <legend className="advanced-visually-hidden">View controls</legend>
            <div className="advanced-command-row">
              <button onClick={fitView} title="Frame the model in the viewport">
                ⤢ Fit
              </button>
              <button
                className={viewMode === 'stiffness' ? 'active' : ''}
                onClick={() => setViewMode(viewMode === 'stiffness' ? 'solid' : 'stiffness')}
                title="Color the model by stiffness (log-scaled Young's modulus)"
              >
                {viewMode === 'stiffness' ? '● Stiffness' : '○ Stiffness'}
              </button>

            </div>
          </fieldset>
        </details>
      </div>

      <div className="advanced-solve-context" aria-label="Solve accuracy and results">
        {/* The envelope of whatever tier is selected, stated permanently rather
          than buried in the README. A number's envelope is part of the
          number, and this one is already measured — `TierEnvelope.summary()`
          formats it; the only thing missing was a way for the browser to ask. */}
        {envelope && (
          <details className="envelope-strip" title={envelope.basis}>
            <summary>{envelope.summary}</summary>
            {envelope.caveats.length > 0 && (
              <ul>
                {envelope.caveats.map((c, i) => (
                  <li key={i}>{c}</li>
                ))}
              </ul>
            )}
          </details>
        )}
        {hasContact && (
          <span
            className="solve-readout"
            title="The XLA kernel has no contact term, so a document containing contact solves on the numpy reference backend instead. Expect it to be slower — the tool has not got worse, it is running a different path."
          >
            contact present — reference backend
          </span>
        )}
        {solve && (
          <span className="solve-readout" title={`${solve.steps} steps, ${solve.quality} quality`}>
            max {solve.maxDisplacement.toFixed(2)} mm
            {!solve.converged && <span className="warn"> (not converged)</span>}
          </span>
        )}
        {/* The tier that was on screen before this one, and by how much this one
          disagrees with it. Running the accurate tier used to overwrite the
          approximate result outright, so the fast tier the user had been
          reading vanished at exactly the moment there was something to check
          it against — which is what lets a preview be quietly authoritative.

          Both figures are the same part under the same load, so this ratio is
          the tier gap on THIS design, not the published envelope's gap on a
          reference beam. That matters because the envelopes disagree with each
          other by mode: Tier 1 reaches 0.36–0.56 of closed form in bending but
          0.09–0.13 under pressure, and where a mixed-mode part falls between
          them is unresolved. A measured ratio does not resolve it either — but
          it is this part's number rather than a band borrowed from another. */}
        {delta && (
          <span
            className="solve-readout tier-delta"
            title={
              `${tierLabel(delta.current.quality)} ${delta.current.maxDisplacement.toFixed(3)} mm ` +
              `vs ${tierLabel(delta.baseline.quality)} ${delta.baseline.maxDisplacement.toFixed(3)} mm ` +
              `= ${delta.ratio.toFixed(2)}x. Same authored inputs; simulated mesh scope can differ — see each scope below. The baseline is dropped ` +
              `on any edit. Absolute values from either tier are under-predictions; ` +
              `the comparison between them is the point.`
            }
          >
            vs {tierLabel(delta.baseline.quality)} {delta.baseline.maxDisplacement.toFixed(2)} mm (
            {delta.fraction >= 0 ? '+' : '−'}
            {Math.abs(delta.fraction * 100).toFixed(0)}%)
            {!delta.baseline.converged && <span className="warn"> baseline not converged</span>}
          </span>
        )}
        {solve && <MeshScopeNotice diagnostics={solve.meshDiagnostics} label={`${tierLabel(solve.quality)} mesh`} />}
        {baselineSolve && <MeshScopeNotice diagnostics={baselineSolve.meshDiagnostics} label={`${tierLabel(baselineSolve.quality)} baseline mesh`} />}
        {/* What the mesher and solver said while producing that number.
          `_node_notes` in the server states the rule these follow: a warning
          that reaches no user is not a warning. These went to the server log
          only, including the one that fires on the application's OWN default
          Tier 2 settings — a mesh measured at 0.52 of closed form, below the
          floor of the band the report attaches to it. Collapsed by default
          because the common case is that nothing is flagged. */}
        {solve && solve.notes.length > 0 && (
          <details className="solve-notes">
            <summary className="warn">
              {solve.notes.length} note{solve.notes.length > 1 ? 's' : ''} about this solve
            </summary>
            <ul>
              {solve.notes.map((note, i) => (
                <li key={i}>{note}</li>
              ))}
            </ul>
          </details>
        )}
      </div>

      {!embedded && (
        <div className="advanced-project-status">
          <span className="project-name">{projectName}</span>
          <span className={`status status-${status}`}>{status}</span>
          {errorMessage && <span className="error">{errorMessage}</span>}
          <span className="node-count">{Object.keys(nodes).length} features</span>
        </div>
      )}
    </div>
  )
}
