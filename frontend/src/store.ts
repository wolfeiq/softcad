import { create } from 'zustand'
import { pickFeature, wsUrl } from './api'
import type {
  AnalysisMessage, FeatureNodeData, ParamValue, ServerMessage } from './types'
import { retainBaseline, type SolveData } from './tierDelta'

// Re-exported so components keep importing their store-adjacent helpers from
// one place; the logic lives in `tierDelta.ts` so a check can call it without
// standing up this store. This comment used to explain WHY node can run
// that file and could not run this one, and was wrong about it twice.
// `tierDiff.ts`'s header has the rule and the measurements behind it.
export { solveDelta, tierLabel, type SolveDelta } from './tierDelta'
export type { SolveData } from './tierDelta'

interface MeshData {
  vertices: Float32Array
  faces: Uint32Array
  stiffness: Float32Array | null
}

interface AnimationData {
  mode: string
  faces: Uint32Array
  frames: Float32Array[]
  displacement: Float32Array[]
  labels: string[]
  /** What this animation cannot be read for — see `DYNAMIC_CAVEAT` in
   *  `sim/animate.py`. Empty for `ramp`, whose frames are true equilibria. */
  notes: string[]
  peakDisplacement: number
}

interface ComparedMaterialData {
  name: string
  youngsModulus: number
  peak: number
  frames: Float32Array[]
  displacement: Float32Array[]
}

interface ComparisonData {
  /** shared across every material: one mesh, one surface, one ramp */
  faces: Uint32Array
  labels: string[]
  /** peak over ALL materials — the common scale every viewport draws against */
  peakDisplacement: number
  materials: ComparedMaterialData[]
  /** fitted-material caveats and solver warnings, for the transport chip */
  notes: string[]
  /** false when an untrusted fitted law is in the set */
  certifiable: boolean
}

type Status = 'disconnected' | 'connecting' | 'connected' | 'error'
export type ViewMode = 'solid' | 'stiffness'
export type Quality = 'preview' | 'accurate' | 'tier2' | 'tier2_p2'
export type AnimateMode = 'dynamic' | 'ramp'

interface DocState {
  projectId: string | null
  projectName: string
  nodes: Record<string, FeatureNodeData>
  /** node id -> compile warnings raised by that node. */
  nodeNotes: Record<string, string[]>
  order: string[]
  rootId: string | null
  selectedNodeId: string | null
  mesh: MeshData | null
  status: Status
  errorMessage: string | null
  viewMode: ViewMode
  solve: SolveData | null
  /** The last solve of a *different* QUALITY on this same geometry, kept so
   *  the accurate one can be read against the approximate one it replaced.
   *  QUALITY, not tier: `preview` and `accurate` are two qualities of Tier 1
   *  and retaining across them is exactly what this is for (#57).
   *
   *  Running the accurate tier used to overwrite `solve` outright, which threw
   *  away the only thing that says how wrong the fast tier was — and the fast
   *  tier is the one the user has been looking at. Both figures describe the
   *  same part, so the difference between them is the tier's error on THIS
   *  design rather than the published envelope's error on a reference beam.
   *
   *  Cleared by every edit that invalidates `solve`. A baseline that outlived
   *  its geometry would be worse than none: it would render as a confident
   *  percentage comparing two different parts. */
  baselineSolve: SolveData | null
  solving: boolean
  showSolved: boolean
  /** bumped to ask the viewport to reframe the model */
  fitToken: number
  fitView: () => void

  animation: AnimationData | null
  animating: boolean
  /** frames computed so far, and how many are expected */
  animationProgress: { done: number; total: number } | null
  frameIndex: number
  playing: boolean
  requestAnimation: (mode: AnimateMode, frames: number) => void
  setFrame: (index: number) => void
  setPlaying: (playing: boolean) => void
  clearAnimation: () => void

  comparison: ComparisonData | null
  /** Last completed analysis, and whether one is in flight. */
  analysis: AnalysisMessage | null
  analysisRunning: boolean
  analysisProgress: { done: number; total: number } | null
  runSweep: (params: {
    node_id: string
    parameter: string
    values: number[]
    response: string
    /** Index into a vector parameter, e.g. 0 for a Box `size` thickness. */
    component?: number
  }) => void
  runMaterialTable: (materials?: string[]) => void
  runStrainMargin: (elongationAtBreak?: number) => void
  runConvergence: (resolutions: number[], response: string) => void
  runCurlCurve: (pressures: number[], axis: string) => void
  runInterfaceStrain: () => void
  runLoadSensitivity: () => void
  runFractionSensitivity: () => void
  runBuoyancy: (cavitiesFlooded?: boolean) => void
  /** `water` names the fluid rather than sending a density: the numbers
   *  live in `buoyancy.py` and a copy here would be a datasheet constant
   *  duplicated across a language boundary no test crosses. */
  runDepthEnvelope: (depthM: number, water?: 'fresh' | 'sea') => void
  runInverseDesign: (params: {
    node_id: string
    parameter: string
    component?: number
    response: string
    target: number
    /** [low, high]. Both ends are solved first; a target they do not straddle
     *  is refused rather than answered with an endpoint. */
    bounds: [number, number]
  }) => void
  runChamberFill: (params: {
    /** gauge, kPa. Defaults server-side to what the part is already driven at. */
    target_pressure?: number
    /** millimetres — converted to SI at the API boundary, not here. */
    tube_length?: number
    tube_diameter?: number
    source_pressure?: number
    /** litres per minute of free air, the unit pumps are actually rated in. */
    source_flow?: number
  }) => void
  /** Set a provenance selector from a viewport click. */
  pickFeatureInto: (bcNodeId: string, point: [number, number, number]) => void
  cancelAnalysis: () => void
  clearAnalysis: () => void
  requestComparison: (materials?: string[]) => void
  clearComparison: () => void

  connect: (projectId: string) => void
  disconnect: () => void
  setViewMode: (mode: ViewMode) => void
  requestSolve: (quality: Quality) => void
  setShowSolved: (show: boolean) => void
  selectNode: (id: string | null) => void
  setParam: (nodeId: string, key: string, value: ParamValue, commit: boolean) => void
  addNode: (nodeType: string, params: Record<string, ParamValue>, inputIds: string[], name?: string) => void
  setRootNode: (nodeId: string) => void
  undo: () => void
  redo: () => void
}

let socket: WebSocket | null = null

function send(msg: Record<string, unknown>) {
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify(msg))
  }
}

export const useDocStore = create<DocState>((set, get) => ({
  projectId: null,
  projectName: '',
  nodes: {},
  order: [],
  nodeNotes: {},
  analysis: null,
  analysisRunning: false,
  analysisProgress: null,
  rootId: null,
  selectedNodeId: null,
  mesh: null,
  status: 'disconnected',
  errorMessage: null,
  viewMode: 'solid',
  solve: null,
  baselineSolve: null,
  solving: false,
  showSolved: true,
  fitToken: 0,
  animation: null,
  animating: false,
  animationProgress: null,
  frameIndex: 0,
  playing: false,
  comparison: null,

  connect: (projectId: string) => {
    get().disconnect()
    set({ projectId, status: 'connecting', errorMessage: null, mesh: null, solve: null, baselineSolve: null })

    const ws = new WebSocket(wsUrl(projectId))
    socket = ws

    ws.onopen = () => set({ status: 'connected' })
    ws.onclose = () => set({ status: 'disconnected' })
    ws.onerror = () => set({ status: 'error' })

    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data) as ServerMessage
      if (msg.type === 'document') {
        const nodes: Record<string, FeatureNodeData> = {}
        for (const n of msg.nodes) nodes[n.id] = n
        set((state) => ({
          projectName: msg.name,
          nodes,
          order: msg.order,
          rootId: msg.root,
          nodeNotes: msg.notes ?? {},
          selectedNodeId: state.selectedNodeId && nodes[state.selectedNodeId] ? state.selectedNodeId : msg.root,
        }))
      } else if (msg.type === 'mesh') {
        set({
          mesh: {
            vertices: Float32Array.from(msg.vertices),
            faces: Uint32Array.from(msg.faces),
            stiffness: msg.stiffness?.length ? Float32Array.from(msg.stiffness) : null,
          },
        })
      } else if (msg.type === 'solve_started') {
        set({ solving: true, errorMessage: null })
      } else if (msg.type === 'solve') {
        const next: SolveData = {
          vertices: Float32Array.from(msg.vertices),
          faces: Uint32Array.from(msg.faces),
          displacementNormalized: Float32Array.from(msg.displacementNormalized),
          maxDisplacement: msg.maxDisplacement,
          converged: msg.converged,
          steps: msg.steps,
          quality: msg.quality,
          notes: msg.notes ?? [],
        }
        set((state) => ({
          solving: false,
          showSolved: true,
          solve: next,
          // Demote the outgoing result to the baseline when it came from a
          // different QUALITY. Re-running the SAME quality is a repeat rather
          // than a comparison, so it keeps whichever other quality is already
          // held — otherwise a second click of Solve would quietly erase the
          // contrast by making both slots the same quality.
          baselineSolve: retainBaseline(state.solve, state.baselineSolve, next),
        }))
      } else if (msg.type === 'animation_started') {
        set({ animating: true, errorMessage: null, animationProgress: { done: 0, total: msg.frames } })
      } else if (msg.type === 'animation_progress') {
        set({ animationProgress: { done: msg.done, total: msg.total } })
      } else if (msg.type === 'animation') {
        set({
          animating: false,
          animationProgress: null,
          playing: true,
          frameIndex: 0,
          // a played animation supersedes a static solve; showing both would
          // put two overlapping surfaces in the viewport
          solve: null,
          animation: {
            mode: msg.mode,
            faces: Uint32Array.from(msg.faces),
            frames: msg.frames.map((f) => Float32Array.from(f)),
            displacement: msg.displacement.map((d) => Float32Array.from(d)),
            labels: msg.labels,
            notes: msg.notes ?? [],
            peakDisplacement: msg.peakDisplacement,
          },
        })
      } else if (msg.type === 'comparison_started') {
        set({
          animating: true,
          errorMessage: null,
          animationProgress: { done: 0, total: msg.materials.length * msg.frames },
        })
      } else if (msg.type === 'material_comparison') {
        set({
          animating: false,
          animationProgress: null,
          playing: true,
          frameIndex: 0,
          // a comparison replaces both — three deforming parts plus a solve
          // would be four overlapping surfaces in one viewport
          solve: null,
          animation: null,
          comparison: {
            faces: Uint32Array.from(msg.faces),
            labels: msg.labels,
            peakDisplacement: msg.peakDisplacement,
            notes: msg.notes ?? [],
            // `?? true` would be the wrong default here, unlike `notes ?? []`:
            // a payload that omits the flag would be presented as certified.
            certifiable: msg.certifiable ?? false,
            materials: msg.materials.map((m) => ({
              name: m.name,
              youngsModulus: m.youngsModulus,
              peak: m.peak,
              frames: m.frames.map((f) => Float32Array.from(f)),
              displacement: m.displacement.map((d) => Float32Array.from(d)),
            })),
          },
        })
      } else if (msg.type === 'analysis_progress') {
        set({ analysisProgress: { done: msg.done, total: msg.total } })
      } else if (msg.type === 'analysis') {
        set({ analysis: msg, analysisRunning: false, analysisProgress: null })
      } else if (msg.type === 'cancelled') {
        set({ analysisRunning: false, analysisProgress: null })
      } else if (msg.type === 'error') {
        set({ errorMessage: msg.message, solving: false, animating: false, animationProgress: null })
      }
    }
  },

  disconnect: () => {
    socket?.close()
    socket = null
  },

  setViewMode: (mode) => set({ viewMode: mode }),

  fitView: () => set((state) => ({ fitToken: state.fitToken + 1 })),

  requestAnimation: (mode, frames) => {
    set({ animating: true, errorMessage: null, animationProgress: { done: 0, total: frames } })
    send({ type: 'animate', mode, frames })
  },

  setFrame: (index) => set({ frameIndex: index }),
  setPlaying: (playing) => set({ playing }),
  clearAnimation: () => set({ animation: null, playing: false, frameIndex: 0 }),

  requestComparison: (materials) => {
    set({ animating: true, errorMessage: null, animationProgress: null })
    send(materials ? { type: 'compare_materials', materials } : { type: 'compare_materials' })
  },
  clearComparison: () => set({ comparison: null, playing: false, frameIndex: 0 }),

  runSweep: (params) => {
    // A sweep is 2N solves. It clears the previous result rather than
    // leaving it on screen under a spinner, because a stale exponent beside
    // a running job reads as the answer to the job that is running.
    set({ analysis: null, analysisRunning: true, errorMessage: null,
          analysisProgress: { done: 0, total: 2 * params.values.length } })
    send({ type: 'run_analysis', kind: 'parameter_sweep', request_id: 'sweep', params })
  },
  runMaterialTable: (materials) => {
    // Solves once per material, so the total is N rather than a sweep's 2N.
    const count = materials?.length ?? 3
    set({ analysis: null, analysisRunning: true, errorMessage: null,
          analysisProgress: { done: 0, total: count } })
    send({ type: 'run_analysis', kind: 'material_table', request_id: 'materials',
           params: materials ? { materials } : {} })
  },
  runChamberFill: (params) => {
    // Two compliance samples plus the zero reference — the server's
    // COMPLIANCE_SAMPLE_FRACTIONS, mirrored so the bar is right from the first
    // frame rather than snapping when the first progress message lands.
    set({ analysis: null, analysisRunning: true, errorMessage: null,
          analysisProgress: { done: 0, total: 3 } })
    send({ type: 'run_analysis', kind: 'chamber_fill', request_id: 'fill', params })
  },
  runInverseDesign: (params) => {
    // Bisection halves the bracket each step and stops early once it is
    // tighter than the noise supports, so the server's cap is an upper bound
    // rather than a plan. The bar therefore usually finishes short.
    set({ analysis: null, analysisRunning: true, errorMessage: null,
          analysisProgress: { done: 0, total: 24 } })
    send({ type: 'run_analysis', kind: 'inverse_design', request_id: 'inverse', params })
  },
  runInterfaceStrain: () => {
    // Reuses the retained solve and adds one at a second resolution, the same
    // shape as strain margin.
    set({ analysis: null, analysisRunning: true, errorMessage: null,
          analysisProgress: { done: 0, total: 1 } })
    send({ type: 'run_analysis', kind: 'interface_strain', request_id: 'interface',
           params: {} })
  },
  runLoadSensitivity: () => {
    // total 1 and it means it: this analysis runs NO solve (nor does
    // runFractionSensitivity below, which is built the same way).
    // The adjoint reuses the stiffness the retained solve already built, so
    // the progress bar exists to say "working", not to count solves.
    set({ analysis: null, analysisRunning: true, errorMessage: null,
          analysisProgress: { done: 0, total: 1 } })
    send({ type: 'run_analysis', kind: 'load_sensitivity', request_id: 'loads',
           params: {} })
  },
  runFractionSensitivity: () => {
    // Like runLoadSensitivity, total 1 and no solve: one adjoint against the
    // stiffness the retained solve already built, covering every element at
    // once. The bar says "working", it does not count solves.
    set({ analysis: null, analysisRunning: true, errorMessage: null,
          analysisProgress: { done: 0, total: 1 } })
    send({ type: 'run_analysis', kind: 'fraction_sensitivity', request_id: 'fractions',
           params: {} })
  },
  runBuoyancy: (cavitiesFlooded = false) => {
    // Two grids, like mass properties: the gap between them IS the reported
    // uncertainty, so the bar counts two integrations rather than saying
    // "working".
    set({ analysis: null, analysisRunning: true, errorMessage: null,
          analysisProgress: { done: 0, total: 2 } })
    send({ type: 'run_analysis', kind: 'buoyancy', request_id: 'buoyancy',
           params: { cavities_flooded: cavitiesFlooded } })
  },
  runDepthEnvelope: (depthM, water) => {
    // No solve and no grid -- rho*g*h in three stated numbers -- so the bar is
    // one step and is finished before it renders. It goes through the same
    // progress path as every other kind anyway, because the panel's running
    // state clears on the analysis message and not on a timer.
    set({ analysis: null, analysisRunning: true, errorMessage: null,
          analysisProgress: { done: 0, total: 1 } })
    send({ type: 'run_analysis', kind: 'depth_envelope', request_id: 'depth',
           params: { depth_m: depthM, ...(water ? { water } : {}) } })
  },
  runCurlCurve: (pressures, axis) => {
    // Two solves per pressure — mirror.solve_debiased runs both cell-split
    // handednesses. Counting one would leave the bar at half and looking stuck.
    set({ analysis: null, analysisRunning: true, errorMessage: null,
          analysisProgress: { done: 0, total: 2 * pressures.length } })
    send({ type: 'run_analysis', kind: 'curl_curve', request_id: 'curl',
           params: { pressures, axis } })
  },
  runConvergence: (resolutions, response) => {
    // One solve per resolution, so the bar is exact from the first frame.
    set({ analysis: null, analysisRunning: true, errorMessage: null,
          analysisProgress: { done: 0, total: resolutions.length } })
    send({ type: 'run_analysis', kind: 'convergence', request_id: 'convergence',
           params: { resolutions, response } })
  },
  runStrainMargin: (elongationAtBreak) => {
    // One extra solve, at a second resolution: the peak magnitude cannot be
    // quoted from a single mesh, and the server refuses to mark it otherwise.
    set({ analysis: null, analysisRunning: true, errorMessage: null,
          analysisProgress: { done: 0, total: 1 } })
    send({ type: 'run_analysis', kind: 'strain_margin', request_id: 'strain',
           params: elongationAtBreak ? { elongation_at_break: elongationAtBreak } : {} })
  },
  pickFeatureInto: (bcNodeId, point) => {
    const pid = get().projectId
    if (!pid) return
    pickFeature(pid, point)
      .then((hit) => {
        // A miss still resolves to the nearest feature, so ignoring it here
        // is what stops a click on empty space silently re-anchoring a
        // boundary condition to whichever feature happened to be closest.
        if (!hit.inside) return
        get().setParam(bcNodeId, 'selector_params', { node_id: hit.node_id }, true)
      })
      .catch((err) => set({ errorMessage: String(err) }))
  },
  cancelAnalysis: () => {
    send({ type: 'cancel' })
    set({ analysisRunning: false, analysisProgress: null })
  },
  clearAnalysis: () => set({ analysis: null, analysisProgress: null }),

  requestSolve: (quality) => {
    set({ solving: true, errorMessage: null })
    send({ type: 'solve', quality })
  },

  setShowSolved: (show) => set({ showSolved: show }),

  selectNode: (id) => set({ selectedNodeId: id }),

  setParam: (nodeId, key, value, commit) => {
    // optimistic local update so the param panel feels responsive even
    // before the recompiled mesh streams back. The solve result is dropped
    // because it describes the pre-edit geometry — keeping it on screen
    // would show a deflection that belongs to a shape no longer displayed.
    set((state) => ({
      solve: null,
      baselineSolve: null,
      animation: null,
      comparison: null,
      playing: false,
      nodes: {
        ...state.nodes,
        [nodeId]: { ...state.nodes[nodeId], params: { ...state.nodes[nodeId].params, [key]: value } },
      },
    }))
    send({ type: 'set_param', node_id: nodeId, key, value, commit })
  },

  addNode: (nodeType, params, inputIds, name) => {
    set({ solve: null, baselineSolve: null, animation: null, comparison: null, playing: false })
    send({ type: 'add_node', node_type: nodeType, params, input_ids: inputIds, name, set_root: true })
  },

  setRootNode: (nodeId) => {
    set({ rootId: nodeId, solve: null, baselineSolve: null, animation: null, comparison: null, playing: false })
    send({ type: 'set_root', node_id: nodeId })
  },

  undo: () => {
    set({ solve: null, baselineSolve: null, animation: null, comparison: null, playing: false })
    send({ type: 'undo' })
  },
  redo: () => {
    set({ solve: null, baselineSolve: null, animation: null, comparison: null, playing: false })
    send({ type: 'redo' })
  },
}))
