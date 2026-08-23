import { useState } from 'react'
import { useDocStore, type AnimateMode, type Quality } from '../store'
import type { ProjectSummary } from '../types'

interface ToolbarProps {
  projects: ProjectSummary[]
  onNewProject: () => void
  onSwitchProject: (id: string) => void
}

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

  const lastId = order[order.length - 1]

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

      <button onClick={() => addNode('Box', { size: [10, 10, 10] }, [])}>+ Box</button>
      <button onClick={() => addNode('Sphere', { radius: 5 }, [])}>+ Sphere</button>
      <button
        onClick={() =>
          addNode('SketchExtrude', { sketch: { kind: 'rectangle', width: 10, height: 10 }, distance: 20, taper_angle: 0 }, [])
        }
      >
        + Extrude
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

      <span className="divider" />

      <select value={quality} onChange={(e) => setQuality(e.target.value as Quality)} title="Solve tier">
        <option value="preview">Tier 1 preview</option>
        <option value="accurate">Tier 1 refined</option>
        <option value="tier2">Tier 2 hyperelastic</option>
      </select>
      <button
        onClick={() => requestSolve(quality)}
        disabled={solving}
        title={
          quality === 'tier2'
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
