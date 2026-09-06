export type ParamValue =
  | number
  | string
  | boolean
  | number[]
  /** a path or a polygon: a list of points, which Sweep and polygon sketches take */
  | number[][]
  | string[]
  | Record<string, unknown>

export interface FeatureNodeData {
  id: string
  type: string
  name: string
  params: Record<string, ParamValue>
  inputs: string[]
}

export interface DocumentMessage {
  type: 'document'
  name: string
  root: string | null
  order: string[]
  nodes: FeatureNodeData[]
  /** node id -> warnings that node raised while compiling. A library node
   *  that states its own design limit (a gripper whose fingers will not
   *  close) used to write that only to the server log. */
  notes?: Record<string, string[]>
}

export interface MeshMessage {
  type: 'mesh'
  vertices: number[]
  faces: number[]
  /** Per-vertex log-normalized stiffness in [0,1]; empty when no material is authored. */
  stiffness: number[]
}

export interface UndercutReport {
  fraction: number
  worstDepth: number
  isMoldable: boolean
  summary: string
  pointCount: number
}

export interface MaterialPreset {
  key: string
  name: string
  E: number
  nu: number
  rho: number
  model: string
}

export interface ErrorMessage {
  type: 'error'
  message: string
}

export interface SolveMessage {
  type: 'solve'
  vertices: number[]
  faces: number[]
  displacement: number[]
  displacementNormalized: number[]
  maxDisplacement: number
  converged: boolean
  steps: number
  quality: string
}

export interface AnimationMessage {
  type: 'animation'
  mode: string
  faces: number[]
  restVertices: number[]
  frames: number[][]
  displacement: number[][]
  labels: string[]
  peakDisplacement: number
}

export interface ComparedMaterial {
  name: string
  youngsModulus: number
  /** Peak deflection for this material alone, in mm. */
  peak: number
  frames: number[][]
  /**
   * Normalized against the peak across ALL materials, not this one's own.
   * Per-material normalization would paint the stiffest part in the same
   * colours as the softest and erase the very difference being shown.
   */
  displacement: number[][]
}

export interface MaterialComparisonMessage {
  type: 'material_comparison'
  peakDisplacement: number
  /** Shared: one mesh, one display surface, one load ramp. */
  faces: number[]
  restVertices: number[]
  labels: string[]
  materials: ComparedMaterial[]
}

export interface ComparisonStartedMessage {
  type: 'comparison_started'
  materials: string[]
  frames: number
}

export interface AnimationStartedMessage {
  type: 'animation_started'
  mode: string
  frames: number
}

export interface AnimationProgressMessage {
  type: 'animation_progress'
  done: number
  total: number
}

export interface SolveStartedMessage {
  type: 'solve_started'
  quality: string
  resolution: number
}

export type ServerMessage =
  | DocumentMessage
  | MeshMessage
  | ErrorMessage
  | SolveMessage
  | SolveStartedMessage
  | AnimationMessage
  | AnimationStartedMessage
  | AnimationProgressMessage
  | MaterialComparisonMessage
  | ComparisonStartedMessage

export interface ProjectSummary {
  id: string
  name: string
}
