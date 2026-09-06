import { useState } from 'react'
import { useDocStore, type AnimateMode, type Quality } from '../store'
import type { ParamValue, ProjectSummary } from '../types'

interface ToolbarProps {
  projects: ProjectSummary[]
  onNewProject: () => void
  onSwitchProject: (id: string) => void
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

export default function Toolbar({ projects, onNewProject, onSwitchProject }: ToolbarProps) {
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
  const showSolved = useDocStore((s) => s.showSolved)
  const setShowSolved = useDocStore((s) => s.setShowSolved)
  const requestAnimation = useDocStore((s) => s.requestAnimation)
  const requestComparison = useDocStore((s) => s.requestComparison)
  const animating = useDocStore((s) => s.animating)
  const animationProgress = useDocStore((s) => s.animationProgress)
  const [quality, setQuality] = useState<Quality>('preview')
  const [animateMode, setAnimateMode] = useState<AnimateMode>('dynamic')
  const [shape, setShape] = useState<string>('Box')

  const lastId = order[order.length - 1]

  // Contact forces the solver onto the numpy backend, because the XLA kernel
  // has no contact term. That is a real slowdown with no visible cause, so it
  // is reported rather than left for the user to attribute to the tool.
  const hasContact = order.some(
    (id) => nodes[id]?.type === 'ObstacleContact' || nodes[id]?.type === 'SelfContact',
  )

  return (
    <div className="toolbar">
      <span className="brand">softcad</span>

      <select value={projectId ?? ''} onChange={(e) => onSwitchProject(e.target.value)}>
        {projects.map((p) => (
          <option key={p.id} value={p.id}>
            {p.name}
          </option>
        ))}
      </select>
      <button onClick={onNewProject}>New</button>

      <span className="divider" />

      <button onClick={undo} title="Undo">
        ↶ Undo
      </button>
      <button onClick={redo} title="Redo">
        ↷ Redo
      </button>

      <span className="divider" />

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

      <span className="divider" />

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

      <span className="divider" />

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

      <span className="divider" />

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

      <span className="divider" />

      <select value={quality} onChange={(e) => setQuality(e.target.value as Quality)} title="Solve tier">
        <option value="preview">Tier 1 preview</option>
        <option value="accurate">Tier 1 refined</option>
        <option value="tier2">Tier 2 hyperelastic</option>
        <option value="tier2_p2">Tier 2 quadratic</option>
      </select>
      <button
        onClick={() => requestSolve(quality)}
        disabled={solving}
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

      <span className="divider" />

      <select
        value={animateMode}
        onChange={(e) => setAnimateMode(e.target.value as AnimateMode)}
        title="Dynamic shows the wobble; quasi-static shows the deformation path"
      >
        <option value="dynamic">dynamic</option>
        <option value="ramp">load ramp</option>
      </select>
      <button
        onClick={() => requestAnimation(animateMode, animateMode === 'ramp' ? 10 : 32)}
        disabled={animating}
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
        disabled={animating}
        title="Deform the same part in three silicones side by side, on one shared deflection scale"
      >
        ⧉ Compare materials
      </button>

      <span className="divider" />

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

      <span className="spacer" />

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

      <span className="project-name">{projectName}</span>
      <span className={`status status-${status}`}>{status}</span>
      {errorMessage && <span className="error">{errorMessage}</span>}
      <span className="node-count">{Object.keys(nodes).length} features</span>
    </div>
  )
}
