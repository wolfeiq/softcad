import { create } from 'zustand'
import { pickFeature, wsUrl } from './api.ts'
import type {
  AnalysisMessage, DesignBrief, FabricationSettings, FeatureNodeData, FrameSolve, MeshDiagnostics, ParamValue, ProjectJob, ServerMessage, SimulationPreflight } from './types'
import { retainBaseline, type SolveData } from './tierDelta.ts'
import { occurrencePathIssue } from './patternInputs.ts'
import { componentsRemoved, readMeshDiagnostics } from './meshScope.ts'
import { readSimulationPreflight } from './simulationPreflight.ts'

// Keep component imports stable while the numerical comparison helpers also
// remain independently testable. Explicit .ts imports let the real store run
// under Node's type stripping in store.check.mjs as well as through Vite.
export { solveDelta, tierLabel, type SolveDelta } from './tierDelta.ts'
export type { SolveData } from './tierDelta.ts'

interface MeshData {
  vertices: Float32Array
  faces: Uint32Array
  stiffness: Float32Array | null
}

interface AnimationData {
  meshDiagnostics: MeshDiagnostics | null
  revisionId?: string
  mode: string
  faces: Uint32Array
  frames: Float32Array[]
  displacement: Float32Array[]
  labels: string[]
  /** Mode limitations and ramp numerical-rest qualification. */
  notes: string[]
  peakDisplacement: number
  converged: boolean | null
  frameSolves: FrameSolve[] | null
}

interface ComparedMaterialData {
  name: string
  youngsModulus: number
  peak: number
  frames: Float32Array[]
  displacement: Float32Array[]
  converged: boolean | null
  frameSolves: FrameSolve[] | null
}

interface ComparisonData {
  meshDiagnostics: MeshDiagnostics | null
  revisionId?: string
  /** shared across every material: one mesh, one surface, one ramp */
  faces: Uint32Array
  labels: string[]
  /** peak over ALL materials — the common scale every viewport draws against */
  peakDisplacement: number
  materials: ComparedMaterialData[]
  /** fitted-material caveats and solver warnings, for the transport chip */
  notes: string[]
  /** Requires checked rest at every frame and no untrusted fitted law. */
  certifiable: boolean
}

type Status = 'disconnected' | 'connecting' | 'connected' | 'error'
export type ViewMode = 'solid' | 'stiffness'
export type Quality = 'preview' | 'accurate' | 'tier2' | 'tier2_p2'
export type AnimateMode = 'dynamic' | 'ramp'

interface PendingJob {
  requestId: string
  kind: string
  state: 'running' | 'cancelling'
}

export interface HttpJob {
  projectId: string
  requestId: string
  revision: number
  revisionId: string | null
  signal: AbortSignal
  headers: Record<string, string>
  isCurrent: () => boolean
  accept: (response: Response) => void
  finish: () => void
  cancel: () => void
}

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
  documentEpoch: number
  documentRevision: number | null
  revisionId: string | null
  activeVariantId: string | null
  variantActivationId: string | null
  brief: DesignBrief | null
  setBrief: (brief: DesignBrief) => void
  fabricationSettings: FabricationSettings | null
  simulationPreflight: SimulationPreflight | null
  /** Independently versioned material data; never a geometry edit. */
  materialCatalogRevisionId: string | null
  setFabricationSettings: (settings: FabricationSettings, expectedRevisionId: string) => boolean
  restoreRevision: (savedRevisionId: string, expectedRevisionId: string) => boolean
  createVariant: (name: string, source: string, expectedRevisionId: string) => boolean
  switchVariant: (variantId: string, expectedRevisionId: string, expectedTargetRevisionId: string) => boolean
  pendingEdits: number
  projectJob: ProjectJob | null
  jobGeneration: number
  pendingJob: PendingJob | null
  beginHttpJob: (kind: string) => HttpJob
  cancelProjectJob: () => void
  errorMessage: string | null
  viewMode: ViewMode
  showMoldGuides: boolean
  setShowMoldGuides: (show: boolean) => void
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
  runAnalysis: (kind: string, params: Record<string, unknown>) => void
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
  provenancePickMode: { nodeId: string; mode: 'source' | 'occurrence' } | null
  setProvenancePickMode: (nodeId: string, mode: 'source' | 'occurrence') => void
  cancelAnalysis: () => void
  clearAnalysis: () => void
  requestComparison: (materials?: string[]) => void
  clearComparison: () => void

  connect: (projectId: string) => void
  disconnect: () => void
  setViewMode: (mode: ViewMode) => void
  requestSolve: (quality: Quality, armRefinement?: 1 | 2) => void
  setShowSolved: (show: boolean) => void
  selectNode: (id: string | null) => void
  setParam: (nodeId: string, key: string, value: ParamValue, commit: boolean) => void
  addNode: (nodeType: string, params: Record<string, ParamValue>, inputIds: string[], name?: string) => void
  setRootNode: (nodeId: string) => void
  undo: () => void
  redo: () => void
}

let socket: WebSocket | null = null
let pickIntent = 0
let revision: number | null = null
let documentSignature: string | null = null
let documentEpoch = 0
let mutationSequence = 0
const pendingMutations = new Map<string, number>()
let pendingReplacement: string | null = null
type JobKind = 'solve' | 'animate' | 'compare_materials' | 'run_analysis'
let activeJob: { id: string; kind: JobKind } | null = null
let activeHttp: { context: HttpJob; controller: AbortController;
  serverId: string | null; cancelled: boolean } | null = null

/** Includes local admission before the server's broadcast reaches this viewer. */
export const projectBusy = (state: Pick<DocState, 'projectJob' | 'pendingJob' | 'solving' | 'animating' | 'analysisRunning'>) =>
  !!(state.projectJob || state.pendingJob || state.solving || state.animating || state.analysisRunning)

// A fresh id for every invocation, including repeated runs of the same kind.
// Client-wide uniqueness also distinguishes our edit acknowledgements from
// another connection's edits broadcast by the server.
// getRandomValues also works on a development server reached over plain HTTP;
// randomUUID is only available in a secure context.
const clientId = Array.from(crypto.getRandomValues(new Uint32Array(4)),
  (value) => value.toString(16).padStart(8, '0')).join('')
let requestSequence = 0
const requestId = () => clientId + ':' + ++requestSequence
export const isOwnRequest = (id: string | null) => id?.startsWith(clientId + ':') === true

function send(msg: Record<string, unknown>): boolean {
  if (!socket || socket.readyState !== WebSocket.OPEN) return false
  socket.send(JSON.stringify(msg))
  return true
}

const idleJobs = () => ({
  solving: false,
  animating: false,
  animationProgress: null,
  analysisRunning: false,
  analysisProgress: null,
})

const derivedState = () => ({
  ...idleJobs(),
  simulationPreflight: null,
  solve: null,
  baselineSolve: null,
  animation: null,
  comparison: null,
  analysis: null,
  playing: false,
  frameIndex: 0,
  provenancePickMode: null,
})

const projectState = () => ({
  ...derivedState(),
  documentEpoch,
  documentRevision: null,
  revisionId: null,
  activeVariantId: null,
  variantActivationId: null,
  brief: null,
  fabricationSettings: null,
  materialCatalogRevisionId: null,
  pendingEdits: 0,
  projectJob: null,
  jobGeneration: -1,
  pendingJob: null,
  projectId: null,
  projectName: '',
  nodes: {},
  order: [],
  nodeNotes: {},
  rootId: null,
  selectedNodeId: null,
  mesh: null,
  errorMessage: null,
  viewMode: 'solid' as ViewMode,
  showMoldGuides: false,
  showSolved: true,
})

/** Initial progress estimates; the server replaces these with actual totals. */
function analysisTotal(kind: string, params: Record<string, unknown>): number | null {
  const count = (key: string) => Array.isArray(params[key]) ? params[key].length : 0
  switch (kind) {
    case 'parameter_sweep': return 2 * count('values')
    case 'curl_curve': return 2 * count('pressures')
    case 'convergence': return count('resolutions')
    case 'material_table': return params.materials ? count('materials') : 3
    case 'chamber_fill': return 3
    case 'inverse_design': return 24
    case 'buoyancy':
    case 'mass_properties': return 2
    case 'strain_margin':
    case 'interface_strain':
    case 'load_sensitivity':
    case 'fraction_sensitivity':
    case 'depth_envelope': return 1
    default: return null
  }
}

export const useDocStore = create<DocState>((set, get) => {
  const cancelOwnRequest = (id: string) => {
    const { projectJob, pendingJob, jobGeneration } = get()
    send({ type: 'cancel', request_id: id })
    const ownActive = activeJob?.id === id
    if (ownActive) activeJob = null
    if (activeHttp?.context.requestId === id) {
      activeHttp.cancelled = true
      activeHttp.controller.abort()
    }
    set({
      ...(ownActive ? idleJobs() : {}),
      ...(projectJob?.request_id === id ? { projectJob: { ...projectJob, state: 'cancelling' as const } } : {}),
      ...(pendingJob?.requestId === id ? { pendingJob: jobGeneration >= 0
        ? { ...pendingJob, state: 'cancelling' as const } : null } : {}),
    })
  }

  const cancelProjectJob = () => {
    const { projectJob, pendingJob, jobGeneration } = get()
    if (projectJob) send({ type: 'cancel', job_id: projectJob.id })
    if (projectJob && pendingJob && projectJob.request_id !== pendingJob.requestId) send({ type: 'cancel', request_id: pendingJob.requestId })
    else if (pendingJob) send({ type: 'cancel', request_id: pendingJob.requestId })
    else if (activeJob) send({ type: 'cancel', request_id: activeJob.id })
    if (activeHttp) {
      activeHttp.cancelled = true
      activeHttp.controller.abort()
    }
    activeJob = null
    set({ ...idleJobs(),
      projectJob: projectJob ? { ...projectJob, state: 'cancelling' } : null,
      pendingJob: pendingJob && jobGeneration >= 0 ? { ...pendingJob, state: 'cancelling' } : null,
    })
  }

  const receiveJobState = (job: ProjectJob | null, generation: number) => {
    if (!Number.isInteger(generation) || generation <= get().jobGeneration) return
    if (activeHttp && job?.request_id === activeHttp.context.requestId) activeHttp.serverId = job.id
    let pending = get().pendingJob
    if (job?.state === 'cancelling' && job.request_id === pending?.requestId) {
      pending = { ...pending, state: 'cancelling' }
      activeJob = null
      if (activeHttp?.context.requestId === job.request_id) {
        activeHttp.cancelled = true
        activeHttp.controller.abort()
      }
      set({ ...idleJobs(), pendingJob: pending })
    }
    const completedCancellation = !job && pending?.state === 'cancelling'
    set({ projectJob: job, jobGeneration: generation,
      ...(completedCancellation ? { pendingJob: null } : {}),
    })
    if (completedCancellation && activeHttp?.cancelled) activeHttp = null
  }

  const invalidate = (cancel = true) => {
    // Receiving a changed document invalidates our old work, but must not
    // cancel another viewer's job already admitted for that new revision.
    if (cancel) {
      const ownIds = new Set([activeJob?.id, activeHttp?.context.requestId, get().pendingJob?.requestId])
      for (const id of ownIds) if (id) cancelOwnRequest(id)
    }
    activeJob = null
    documentEpoch++
    set({ ...derivedState(), documentEpoch })
  }

  const mutate = (msg: Record<string, unknown>) => {
    const id = requestId()
    pendingMutations.set(id, ++mutationSequence)
    if (['restore_revision', 'create_variant', 'switch_variant', 'set_fabrication_settings'].includes(String(msg.type))) pendingReplacement = id
    if (!send({ ...msg, request_id: id,
      ...(get().variantActivationId ? { expected_variant_activation_id: get().variantActivationId } : {}) })) {
      pendingMutations.delete(id)
      if (pendingReplacement === id) pendingReplacement = null
      set({ errorMessage: 'Connect to a project before editing.' })
    }
    set({ pendingEdits: pendingMutations.size })
  }

  const forgetMutation = (id: string, accepted = false) => {
    if (pendingReplacement === id) {
      pendingReplacement = null
      if (accepted) set({ errorMessage: null })
    }
    return pendingMutations.delete(id)
  }

  const replacementBlocksEdit = () => {
    if (!pendingReplacement) return false
    set({ errorMessage: 'Wait for the design replacement to finish before editing.' })
    return true
  }

  const canReplaceVariant = (state: DocState, expectedRevisionId: string): boolean => {
    if (!socket || socket.readyState !== WebSocket.OPEN || state.status !== 'connected' ||
      !state.variantActivationId || !state.activeVariantId || state.revisionId !== expectedRevisionId) {
      set({ errorMessage: 'The design changed or disconnected. Refresh variants before switching or creating.' })
      return false
    }
    if (pendingMutations.size || projectBusy(state)) {
      set({ errorMessage: 'Wait for the current edit or calculation before changing variants.' })
      return false
    }
    return true
  }

  const beginJob = (kind: JobKind, params: Record<string, unknown>): boolean => {
    if (!socket || socket.readyState !== WebSocket.OPEN) {
      set({ errorMessage: 'Connect to a project before running a calculation.' })
      return false
    }
    if (projectBusy(get())) {
      set({ errorMessage: 'A calculation is already running. Wait for it to finish or cancel it first.' })
      return false
    }
    if (pendingMutations.size && get().revisionId !== null) {
      set({ errorMessage: 'Wait for the design update to finish before running a calculation.' })
      return false
    }
    const id = requestId()
    activeJob = { id, kind }
    set({ pendingJob: { requestId: id, kind, state: 'running' } })
    send({ ...params, type: kind, request_id: id,
      ...(get().revisionId ? { expected_revision_id: get().revisionId } : {}) })
    set({ errorMessage: null })
    return true
  }

  return {
    ...projectState(),
    status: 'disconnected',
    fitToken: 0,
    cancelProjectJob,

    setBrief: (brief) => {
      if (get().status !== 'connected' || !get().revisionId) {
        set({ errorMessage: 'Reconnect to a current server before saving a design brief.' })
        return
      }
      if (pendingMutations.size) {
        set({ errorMessage: 'Wait for the current design update before saving the brief.' })
        return
      }
      invalidate()
      mutate({ type: 'set_brief', brief, expected_revision_id: get().revisionId })
    },

    setFabricationSettings: (settings, expectedRevisionId) => {
      const state = get()
      if (!socket || socket.readyState !== WebSocket.OPEN || state.status !== 'connected' || !state.revisionId || state.revisionId !== expectedRevisionId) {
        set({ errorMessage: 'The design changed or disconnected. Reload saved fabrication settings before applying.' })
        return false
      }
      if (pendingMutations.size || projectBusy(state)) {
        set({ errorMessage: 'Wait for the current edit or calculation before saving fabrication settings.' })
        return false
      }
      // Keep the accepted design and its results until persistence succeeds.
      // The pending replacement barrier prevents edits overtaking this save;
      // its accepted document acknowledgement performs the invalidation.
      set({ errorMessage: null })
      mutate({ type: 'set_fabrication_settings', settings, expected_revision_id: expectedRevisionId })
      return true
    },

    restoreRevision: (savedRevisionId, expectedRevisionId) => {
      const state = get()
      if (!socket || socket.readyState !== WebSocket.OPEN || state.status !== 'connected' ||
        !state.revisionId || state.revisionId !== expectedRevisionId) {
        set({ errorMessage: 'The design changed or disconnected. Refresh the comparison before restoring.' })
        return false
      }
      if (pendingMutations.size || projectBusy(state)) {
        set({ errorMessage: 'Wait for the current edit or calculation before restoring a revision.' })
        return false
      }
      set({ errorMessage: null })
      // Keep valid current results if persistence is refused. A successful
      // document acknowledgement invalidates them before applying new inputs.
      mutate({ type: 'restore_revision', revision_id: savedRevisionId, expected_revision_id: expectedRevisionId })
      return true
    },

    createVariant: (name, source, expectedRevisionId) => {
      const state = get()
      if (!canReplaceVariant(state, expectedRevisionId)) return false
      set({ errorMessage: null })
      mutate({ type: 'create_variant', name, source, expected_revision_id: expectedRevisionId })
      return true
    },

    switchVariant: (variantId, expectedRevisionId, expectedTargetRevisionId) => {
      const state = get()
      if (!canReplaceVariant(state, expectedRevisionId)) return false
      if (variantId === state.activeVariantId || !expectedTargetRevisionId) {
        set({ errorMessage: 'Choose another variant and compare its current inputs before switching.' })
        return false
      }
      set({ errorMessage: null })
      mutate({ type: 'switch_variant', variant_id: variantId, expected_revision_id: expectedRevisionId,
        expected_target_revision_id: expectedTargetRevisionId })
      return true
    },

    beginHttpJob: (kind) => {
      const state = get()
      if (!socket || socket.readyState !== WebSocket.OPEN || state.status !== 'connected' || !state.projectId) {
        throw new Error('Connect to a project before running a check or export.')
      }
      if (projectBusy(state)) throw new Error('A project calculation is already running. Wait for it to finish or cancel it first.')
      if (pendingMutations.size || revision === null) throw new Error('Wait for the model update to finish before running a check or export.')
      const pid = state.projectId
      const ws = socket
      const epoch = documentEpoch
      const expectedRevision = revision
      const expectedRevisionId = state.revisionId
      const id = requestId()
      const controller = new AbortController()
      const context: HttpJob = {
        projectId: pid, requestId: id, revision: expectedRevision, revisionId: expectedRevisionId, signal: controller.signal,
        headers: { 'X-Request-ID': id, 'X-Project-Revision': String(expectedRevision),
          ...(expectedRevisionId ? { 'X-Design-Revision': expectedRevisionId } : {}) },
        isCurrent: () => activeHttp?.context === context && !controller.signal.aborted
          && socket === ws && documentEpoch === epoch && revision === expectedRevision
          && get().projectId === pid && get().status === 'connected' && get().revisionId === expectedRevisionId,
        accept: (response) => {
          if (!context.isCurrent()) throw new DOMException('The design changed or the request was cancelled.', 'AbortError')
          const receivedRevision = response.headers.get('X-Project-Revision')
          const serverId = response.headers.get('X-Job-ID')
          if (receivedRevision !== String(expectedRevision) || !serverId
            || (expectedRevisionId !== null && response.headers.get('X-Design-Revision') !== expectedRevisionId)
            || (activeHttp?.serverId && activeHttp.serverId !== serverId)) {
            throw new Error('The response does not match this design and request. No result or file was accepted.')
          }
        },
        finish: () => {
          if (activeHttp?.context !== context) return
          if (activeHttp.cancelled && get().pendingJob?.state === 'cancelling') return
          activeHttp = null
          if (get().pendingJob?.requestId === id) set({ pendingJob: null })
        },
        cancel: () => { if (activeHttp?.context === context) cancelOwnRequest(id) },
      }
      activeHttp = { context, controller, serverId: null, cancelled: false }
      set({ pendingJob: { requestId: id, kind, state: 'running' }, errorMessage: null })
      return context
    },

    connect: (projectId) => {
      get().disconnect()
      set({ projectId, status: 'connecting' })
      const ws = new WebSocket(wsUrl(projectId))
      socket = ws

      ws.onopen = () => {
        if (socket === ws) set({ status: 'connected' })
      }
      ws.onclose = () => {
        if (socket !== ws) return
        const errorMessage = get().errorMessage ?? 'Connection closed. Reopen the project to reconnect.'
        get().disconnect()
        set({ errorMessage })
      }
      ws.onerror = () => {
        if (socket !== ws) return
        get().disconnect()
        set({ status: 'error', errorMessage: 'Connection failed. Reopen the project to reconnect.' })
      }

      ws.onmessage = (event) => {
        if (socket !== ws) return
        let msg: ServerMessage
        try {
          msg = JSON.parse(event.data) as ServerMessage
        } catch {
          activeJob = null
          set({ ...idleJobs(), ...(activeHttp ? {} : { pendingJob: null }), errorMessage: 'The server sent an unreadable response. Please retry.' })
          return
        }

        if (msg.type === 'material_catalog') {
          set({ materialCatalogRevisionId: msg.catalog_revision_id })
          return
        }

        if (msg.type === 'job_state') {
          receiveJobState(msg.job, msg.generation)
          return
        }

        if (msg.type === 'document' || msg.type === 'mesh') {
          if (msg.type === 'document' && msg.generation !== undefined && msg.job !== undefined) receiveJobState(msg.job, msg.generation)
          const ownSequence = pendingMutations.get(msg.request_id ?? '')
          const ownMutation = ownSequence !== undefined
          // Old broadcasts must not roll a newer document backwards.
          if (msg.revision !== undefined && revision !== null && msg.revision < revision) {
            if (msg.type === 'mesh') forgetMutation(msg.request_id ?? '', true)
            set({ pendingEdits: pendingMutations.size })
            return
          }
          if (msg.type === 'mesh' && get().revisionId !== null && msg.revision_id !== get().revisionId) return
          const nextSignature = msg.type === 'document'
            ? JSON.stringify([msg.name, msg.root, msg.order, msg.nodes, msg.brief, msg.fabrication_settings]) : null
          const identityChanged = msg.type === 'document' && msg.revision_id !== undefined
            && get().revisionId !== null && msg.revision_id !== get().revisionId
          const changed = identityChanged || (msg.revision !== undefined
            ? revision !== null && msg.revision !== revision
            : nextSignature !== null && documentSignature !== null && nextSignature !== documentSignature)
          if (changed && (!ownMutation || pendingReplacement === msg.request_id)) {
            invalidate()
            set({ mesh: null })
          }
          if (msg.revision !== undefined) revision = msg.revision
          if (msg.type === 'document') set({ revisionId: msg.revision_id ?? null })
          if (msg.type === 'mesh') forgetMutation(msg.request_id ?? '', true)
          set({ documentRevision: revision, pendingEdits: pendingMutations.size })
          // A slider can have several acknowledgements in flight. Do not
          // replace its newest optimistic edit with an older acknowledgement.
          if (ownSequence !== undefined && ownSequence < mutationSequence) return

          if (msg.type === 'document') {
            documentSignature = nextSignature
            const nodes: Record<string, FeatureNodeData> = {}
            for (const n of msg.nodes) nodes[n.id] = n
            set((state) => ({
              projectName: msg.name,
              activeVariantId: msg.active_variant_id ?? null,
              variantActivationId: msg.variant_activation_id ?? null,
              brief: msg.brief ?? null,
              fabricationSettings: msg.fabrication_settings ?? null,
              simulationPreflight: readSimulationPreflight(msg.simulation_preflight, msg.revision_id),
              materialCatalogRevisionId: msg.material_catalog_revision_id ?? state.materialCatalogRevisionId,
              nodes,
              order: msg.order,
              rootId: msg.root,
              nodeNotes: msg.notes ?? {},
              selectedNodeId: state.selectedNodeId && nodes[state.selectedNodeId] ? state.selectedNodeId : msg.root,
            }))
          } else {
            set({
              mesh: {
                vertices: Float32Array.from(msg.vertices),
                faces: Uint32Array.from(msg.faces),
                stiffness: msg.stiffness?.length ? Float32Array.from(msg.stiffness) : null,
              },
            })
          }
          return
        }

        if (msg.type === 'error') {
          // An old failure must not stop a newer request's spinner.
          if (msg.request_id && msg.request_id !== activeJob?.id) {
            if (!forgetMutation(msg.request_id)) return
            set({ errorMessage: msg.message, pendingEdits: pendingMutations.size })
            return
          }
          activeJob = null
          set({ ...idleJobs(), ...(activeHttp ? {} : { pendingJob: null }), errorMessage: msg.message })
          return
        }

        if (msg.type === 'cancelled') {
          if (msg.generation !== undefined && msg.job !== undefined) receiveJobState(msg.job, msg.generation)
          const pending = get().pendingJob
          if (pending && msg.request_id === pending.requestId) {
            // An idle broadcast can overtake cancellation while another viewer
            // is being notified. The acknowledgement carries current state;
            // only the still-active execution needs to keep admission locked.
            const stillRunning = msg.was_running && get().jobGeneration >= 0 &&
              (msg.generation === undefined || (get().projectJob !== null &&
                (msg.job_id ? get().projectJob?.id === msg.job_id : get().projectJob?.request_id === pending.requestId)))
            if (activeJob?.id === pending.requestId) activeJob = null
            if (activeHttp?.context.requestId === pending.requestId) {
              activeHttp.cancelled = true
              activeHttp.controller.abort()
              if (!stillRunning) activeHttp = null
            }
            set({ ...idleJobs(), pendingJob: stillRunning
              ? { ...pending, state: 'cancelling' } : null })
          }
          return
        }

        // Every job response is matched to its invocation, not just its kind.
        // That also excludes results delivered after cancel/edit/reconnect.
        if (!activeJob || msg.request_id !== activeJob.id) return
        if (msg.revision !== undefined && revision !== null && msg.revision !== revision) return
        if (get().revisionId !== null && msg.revision_id !== get().revisionId) return
        if (['solve', 'animation', 'material_comparison', 'analysis'].includes(msg.type)) set({ pendingJob: null })

        if (msg.type === 'solve_started') {
          set({ solving: true, errorMessage: null })
        } else if (msg.type === 'solve') {
          activeJob = null
          const next: SolveData = {
            revisionId: msg.revision_id,
            vertices: Float32Array.from(msg.vertices),
            faces: Uint32Array.from(msg.faces),
            displacementNormalized: Float32Array.from(msg.displacementNormalized),
            maxDisplacement: msg.maxDisplacement,
            armPrediction: msg.armPrediction,
            converged: msg.converged,
            steps: msg.steps,
            quality: msg.quality,
            notes: msg.notes ?? [],
            meshDiagnostics: readMeshDiagnostics(msg.meshDiagnostics),
          }
          set((state) => ({
            solving: false,
            showSolved: true,
            solve: next,
            baselineSolve: retainBaseline(state.solve, state.baselineSolve, next),
            animation: null,
            comparison: null,
            playing: false,
            frameIndex: 0,
          }))
        } else if (msg.type === 'animation_started') {
          set({ animating: true, errorMessage: null, animationProgress: { done: 0, total: msg.frames } })
        } else if (msg.type === 'animation_progress') {
          set({ animationProgress: { done: msg.done, total: msg.total } })
        } else if (msg.type === 'animation') {
          activeJob = null
          set({
            animating: false,
            animationProgress: null,
            playing: true,
            frameIndex: 0,
            solve: null,
            baselineSolve: null,
            comparison: null,
            animation: {
              meshDiagnostics: readMeshDiagnostics(msg.meshDiagnostics),
              revisionId: msg.revision_id,
              mode: msg.mode,
              faces: Uint32Array.from(msg.faces),
              frames: msg.frames.map((f) => Float32Array.from(f)),
              displacement: msg.displacement.map((d) => Float32Array.from(d)),
              labels: msg.labels,
              notes: msg.notes ?? [],
              peakDisplacement: msg.peakDisplacement,
              converged: msg.mode !== 'ramp' || !msg.frames.length ||
                msg.frameSolves?.length !== msg.frames.length ? null :
                msg.frameSolves.some(frame => frame.converged !== true) ? false :
                  msg.converged === true ? true : msg.converged === false ? false : null,
              frameSolves: msg.frameSolves ?? null,
            },
          })
        } else if (msg.type === 'comparison_started') {
          set({
            animating: true,
            errorMessage: null,
            animationProgress: { done: 0, total: msg.materials.length * msg.frames },
          })
        } else if (msg.type === 'material_comparison') {
          activeJob = null
          set({
            animating: false,
            animationProgress: null,
            playing: true,
            frameIndex: 0,
            solve: null,
            baselineSolve: null,
            animation: null,
            comparison: {
              meshDiagnostics: readMeshDiagnostics(msg.meshDiagnostics),
              revisionId: msg.revision_id,
              faces: Uint32Array.from(msg.faces),
              labels: msg.labels,
              peakDisplacement: msg.peakDisplacement,
              notes: msg.notes ?? [],
              certifiable: msg.certifiable === true && !componentsRemoved(msg.meshDiagnostics) && msg.materials.length > 0 &&
                msg.materials.every(m => m.converged === true && m.frames.length > 0 &&
                  m.frameSolves?.length === m.frames.length &&
                  m.frameSolves.every(frame => frame.converged === true)),
              materials: msg.materials.map((m) => ({
                name: m.name,
                youngsModulus: m.youngsModulus,
                peak: m.peak,
                converged: m.converged ?? null,
                frameSolves: m.frameSolves ?? null,
                frames: m.frames.map((f) => Float32Array.from(f)),
                displacement: m.displacement.map((d) => Float32Array.from(d)),
              })),
            },
          })
        } else if (msg.type === 'analysis_progress') {
          set({ analysisProgress: { done: msg.done, total: msg.total } })
        } else if (msg.type === 'analysis') {
          activeJob = null
          set({ analysis: { ...msg, ...(msg.meshDiagnostics !== undefined
            ? { meshDiagnostics: readMeshDiagnostics(msg.meshDiagnostics) } : {}) }, analysisRunning: false, analysisProgress: null })
        }
      }
    },

    disconnect: () => {
      const previous = socket
      if (activeHttp) {
        send({ type: 'cancel', request_id: activeHttp.context.requestId })
        activeHttp.controller.abort()
        activeHttp = null
      }
      socket = null
      previous?.close()
      activeJob = null
      revision = null
      documentSignature = null
      pendingMutations.clear()
      pendingReplacement = null
      documentEpoch++
      set((state) => ({ ...projectState(), status: 'disconnected', fitToken: state.fitToken + 1 }))
    },

    setViewMode: (mode) => set({ viewMode: mode }),
    setShowMoldGuides: (show) => set({ showMoldGuides: show }),
    fitView: () => set((state) => ({ fitToken: state.fitToken + 1 })),

    requestAnimation: (mode, frames) => {
      if (beginJob('animate', { mode, frames })) {
        set({ animating: true, animationProgress: { done: 0, total: frames } })
      }
    },
    setFrame: (index) => set({ frameIndex: index }),
    setPlaying: (playing) => set({ playing }),
    clearAnimation: () => set({ animation: null, playing: false, frameIndex: 0 }),

    requestComparison: (materials) => {
      if (beginJob('compare_materials', materials ? { materials } : {})) {
        set({ animating: true, animationProgress: null })
      }
    },
    clearComparison: () => set({ comparison: null, playing: false, frameIndex: 0 }),

    runAnalysis: (kind, params) => {
      if (!beginJob('run_analysis', { kind, params })) return
      const total = analysisTotal(kind, params)
      set({ analysis: null, analysisRunning: true,
            analysisProgress: total === null ? null : { done: 0, total } })
    },
    runSweep: (params) => get().runAnalysis('parameter_sweep', params),
    runMaterialTable: (materials) => get().runAnalysis('material_table', materials ? { materials } : {}),
    runChamberFill: (params) => get().runAnalysis('chamber_fill', params),
    runInverseDesign: (params) => get().runAnalysis('inverse_design', params),
    runInterfaceStrain: () => get().runAnalysis('interface_strain', {}),
    runLoadSensitivity: () => get().runAnalysis('load_sensitivity', {}),
    runFractionSensitivity: () => get().runAnalysis('fraction_sensitivity', {}),
    runBuoyancy: (cavitiesFlooded = false) => get().runAnalysis('buoyancy', { cavities_flooded: cavitiesFlooded }),
    runDepthEnvelope: (depthM, water) => get().runAnalysis('depth_envelope', {
      depth_m: depthM, ...(water ? { water } : {}),
    }),
    runCurlCurve: (pressures, axis) => get().runAnalysis('curl_curve', { pressures, axis }),
    runConvergence: (resolutions, response) => get().runAnalysis('convergence', { resolutions, response }),
    runStrainMargin: (elongationAtBreak) => get().runAnalysis('strain_margin',
      elongationAtBreak !== undefined ? { elongation_at_break: elongationAtBreak } : {}),

    pickFeatureInto: (bcNodeId, point) => {
      const current = get()
      const pid = current.projectId
      const epoch = documentEpoch
      const ws = socket
      const revisionId = current.revisionId
      const modeState = current.provenancePickMode
      const intent = pickIntent
      const selector = current.nodes[bcNodeId]?.params.selector_params as Record<string, unknown> | undefined
      const mode = modeState?.nodeId === bcNodeId ? modeState.mode : selector && Object.hasOwn(selector, 'occurrence_path') ? 'occurrence' : 'source'
      if (!pid || current.status !== 'connected' || current.pendingEdits > 0 || projectBusy(current) || current.selectedNodeId !== bcNodeId) return
      const stillCurrent = () => socket === ws && documentEpoch === epoch && pickIntent === intent && get().projectId === pid && get().revisionId === revisionId &&
        get().selectedNodeId === bcNodeId && get().provenancePickMode === modeState && get().pendingEdits === 0 && !projectBusy(get())
      pickFeature(pid, point, revisionId)
        .then((hit) => {
          if (!stillCurrent() || !hit.inside) return
          if (revisionId && hit.revision_id !== revisionId) {
            set({ errorMessage: 'The picked surface belongs to a different or unknown design revision. Pick again after the current design finishes loading.' })
            return
          }
          if (!get().nodes[bcNodeId]) return
          if (mode === 'occurrence') {
            const issue = occurrencePathIssue(get().nodes, get().rootId, hit.node_id, hit.occurrence_path)
            if (issue) { set({ errorMessage: `${issue} Pick an individual copy again; the saved selector has not changed.` }); return }
          }
          get().setParam(bcNodeId, 'selector_params', { node_id: hit.node_id, ...(mode === 'occurrence' ? { occurrence_path: hit.occurrence_path } : {}) }, true)
        })
        .catch((err) => {
          if (stillCurrent()) set({ errorMessage: String(err) })
        })
    },
    setProvenancePickMode: (nodeId, mode) => { pickIntent++; set({ provenancePickMode: { nodeId, mode } }) },
    cancelAnalysis: () => {
      cancelProjectJob()
    },
    clearAnalysis: () => set({ analysis: null, analysisProgress: null }),

    requestSolve: (quality, armRefinement) => {
      if (beginJob('solve', { quality, ...(armRefinement ? {arm_mesh_refinement:armRefinement} : {}) })) set({ solving: true })
    },
    setShowSolved: (show) => set({ showSolved: show }),
    selectNode: (id) => { pickIntent++; set({ selectedNodeId: id, provenancePickMode: null }) },

    setParam: (nodeId, key, value, commit) => {
      if (replacementBlocksEdit()) return
      if (!get().nodes[nodeId]) return
      invalidate()
      set((state) => ({
        nodes: {
          ...state.nodes,
          [nodeId]: { ...state.nodes[nodeId], params: { ...state.nodes[nodeId].params, [key]: value } },
        },
      }))
      mutate({ type: 'set_param', node_id: nodeId, key, value, commit })
    },
    addNode: (nodeType, params, inputIds, name) => {
      if (replacementBlocksEdit()) return
      invalidate()
      mutate({ type: 'add_node', node_type: nodeType, params, input_ids: inputIds, name, set_root: true })
    },
    setRootNode: (nodeId) => {
      if (replacementBlocksEdit()) return
      invalidate()
      set({ rootId: nodeId })
      mutate({ type: 'set_root', node_id: nodeId })
    },
    undo: () => {
      if (replacementBlocksEdit()) return
      invalidate()
      mutate({ type: 'undo' })
    },
    redo: () => {
      if (replacementBlocksEdit()) return
      invalidate()
      mutate({ type: 'redo' })
    },
  }
})
