export interface OccurrenceStep { pattern_id: string; index: number }

export interface DraftSettings {
  axis: 'x' | 'y' | 'z'
  position_mm: number
  required_degrees: number
  resolution: number
  bounds_mm: [[number, number, number], [number, number, number]] | null
}

/** User-supplied nominal mold inputs; no measured fit or release qualification. */
export interface MoldChannel {
  id: string
  label: string
  role: 'sprue' | 'vent'
  axis: 'x' | 'y' | 'z'
  center_xyz_mm: [number, number, number]
  radius_mm: number
  total_length_mm: number
}

export interface MoldCompensation {
  kind: 'linear' | 'volumetric'
  /** Fraction, not percentage; an explicit user input, not calibrated material data. */
  shrinkage: number
  about_xyz_mm: [number, number, number]
}

export interface MoldRecipe {
  axis: 'x' | 'y' | 'z'
  position_mm: number
  wall_mm: number
  cavity_offset_mm: number
  resolution: number
  seat_clearance_mm: number
  pins: {
    centres_uv_mm: [number, number][]
    radius_mm: number
    height_mm: number
    clearance_mm: number
  }
  /** Absent in the preserved version-2 recipe. */
  channels?: MoldChannel[]
  /** Absent before version 4; null explicitly leaves compensation off. */
  compensation?: MoldCompensation | null
}
export type ChannelMoldRecipe = MoldRecipe & { channels: MoldChannel[] }
export type CompensatedMoldRecipe = ChannelMoldRecipe & { compensation: MoldCompensation | null }

export interface DlpRecipe {
  printer: string
  resin: string
  process: string
  source: string
  modulus_unit: 'Pa' | 'kPa' | 'MPa'
  csv: string
  provenance: 'measured_user_declared'
  spacing_mm: number
}

/** Legacy absence stays absent; version 2 requires at least one explicit subsection. */
export type FabricationSettings =
  | { schema_version: 1; draft: DraftSettings; mold?: never }
  | ({ schema_version: 2 } & ({ draft: DraftSettings; mold?: MoldRecipe } | { draft?: DraftSettings; mold: MoldRecipe }))
  | ({ schema_version: 3 } & ({ draft: DraftSettings; mold?: ChannelMoldRecipe } | { draft?: DraftSettings; mold: ChannelMoldRecipe }))
  | ({ schema_version: 4 } & ({ draft: DraftSettings; mold?: CompensatedMoldRecipe } | { draft?: DraftSettings; mold: CompensatedMoldRecipe }))
  | { schema_version: 5; draft?: DraftSettings; mold?: CompensatedMoldRecipe; dlp?: DlpRecipe }
export type FabricationSettingsWithDraft = FabricationSettings & { draft: DraftSettings }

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

/** The document revision and originating command identify which design a
 * response belongs to. Initial connection messages have no request id. */
export interface ResponseContext {
  revision?: number
  revision_id?: string
  request_id?: string | null
  job_id?: string | null
}

/** Authored requirements, not measured or achieved properties. Null is unknown. */
export interface DesignBrief {
  schema_version: 1
  morphology: string | null
  environment: string | null
  fabrication: string | null
  targets: Record<string, { value: number; unit: string }>
  tether: boolean | null
  tether_length_m: number | null
  water: 'fresh' | 'sea' | null
  depth_m: number | null
  current_m_s: [number, number, number] | null
  mission_duration_s: number | null
  notes: string
}

/** A saved document checkpoint, distinct from its source input identity. */
export interface NamedRevision {
  id: string
  name: string
  created_at: string
  source_revision_id: string
  automatic: boolean
}

export interface RevisionList {
  revision_id: string
  revisions: NamedRevision[]
}

export interface RevisionComparison {
  revision_id: string
  base: NamedRevision
  target: NamedRevision | { id: 'current'; name: string; source_revision_id: string }
  changes: { path: string; before_present: boolean; after_present: boolean; before: unknown; after: unknown }[]
}

/** An editable variant head; source identities describe its creation. */
export interface NamedVariant {
  id: string
  name: string
  created_at: string
  source_revision_id: string
  source_variant_id: string | null
  source_checkpoint_id: string | null
  head_revision_id: string
}

export interface VariantList {
  revision_id: string
  active_variant_id: string
  variants: NamedVariant[]
}

export interface VariantComparison {
  revision_id: string
  active_variant_id: string
  base: NamedVariant
  target: NamedVariant
  changes: RevisionComparison['changes']
}

export interface ProjectJob {
  id: string
  request_id: string | null
  kind: string
  state: 'running' | 'cancelling'
  revision: number
  revision_id?: string
}

export interface JobStateMessage extends ResponseContext {
  type: 'job_state'
  job: ProjectJob | null
  generation: number
  revision: number
}

/** Authored constituent candidates; no sampled maximum or accuracy qualification. */
export interface SimulationPreflight {
  schema_version: 1
  revision_id: string
  status: 'available' | 'unknown'
  tier1_ceiling_pa: number
  high_stiffness_materials: { name: string; youngs_modulus_pa: number }[]
  declared_insert_count: number | null
  basis: string
  reason: string | null
}

export interface DocumentMessage extends ResponseContext {
  type: 'document'
  active_variant_id?: string
  variant_activation_id?: string
  schema_version?: number
  brief?: DesignBrief
  fabrication_settings?: FabricationSettings
  simulation_preflight?: SimulationPreflight
  material_catalog_revision_id?: string
  name: string
  root: string | null
  order: string[]
  nodes: FeatureNodeData[]
  /** node id -> warnings that node raised while compiling. A library node
   *  that states its own design limit (a gripper whose fingers will not
   *  close) used to write that only to the server log. */
  notes?: Record<string, string[]>
  job?: ProjectJob | null
  generation?: number
}

export interface MeshMessage extends ResponseContext {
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
  /** Datasheet elongation at break as a FRACTION (9.0 = 900%), or null where
   *  this project has no figure it can cite — which is most presets. Null
   *  must render as "unknown", never as a substituted value: a margin
   *  against a guessed break strain is confident, plausible and made up. */
  elongation_at_break: number | null
}

export interface ErrorMessage extends ResponseContext {
  type: 'error'
  message: string
}

export interface ArmPrediction {
  tip: { status: 'computed'; rest_mm: number[]; predicted_mm: number[]; displacement_mm: number[]; basis: string; cap_area_fraction: number }
    | { status: 'unavailable'; reason: string; basis: string; cap_area_fraction: number }
  quality: string; converged: boolean; iterations: number; tet_count: number; solver_notes: string[]; qualification: string
}

export interface SolveMessage extends ResponseContext {
  armPrediction?: ArmPrediction
  type: 'solve'
  vertices: number[]
  faces: number[]
  displacement: number[]
  displacementNormalized: number[]
  maxDisplacement: number
  converged: boolean
  steps: number
  quality: string
  /** Warnings raised by the mesher and solver during this solve, de-duplicated
   *  and in the order they were raised. Optional so an older server, which
   *  sends no such field, is distinguishable from a solve that flagged
   *  nothing. */
  notes?: string[]
  meshDiagnostics?: MeshDiagnostics | null
}

/** Observations of the sampled solver mesh, not a count of authored bodies. */
export interface ComponentSelection {
  schema_version: 1
  policy: 'largest_face_connected_by_tet_count'
  component_count: number
  candidate_tet_count: number
  retained_tet_count: number
  discarded_tet_count: number
  candidate_volume_mm3: number
  retained_volume_mm3: number
  discarded_volume_mm3: number
  scope: 'all_observed_tetrahedra' | 'retained_component'
  basis: string
}

export interface MeshDiagnostics {
  schema_version: 1
  /** Each entry describes one distinct observed mesh; never sum across entries. */
  meshes: (ComponentSelection | null)[]
  any_components_removed: boolean
  unknown_mesh_count: number
}

export interface FrameSolve {
  converged: boolean
  steps: number
  maxSteps: number
}

export interface AnimationMessage extends ResponseContext {
  type: 'animation'
  mode: string
  faces: number[]
  restVertices: number[]
  frames: number[][]
  displacement: number[][]
  labels: string[]
  /** Mode limitations, numerical-rest qualification, and solver warnings. */
  notes?: string[]
  meshDiagnostics?: MeshDiagnostics | null
  peakDisplacement: number
  /** Unknown on older servers and not applicable to dynamic frames. */
  converged?: boolean | null
  frameSolves?: FrameSolve[] | null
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
  converged?: boolean | null
  frameSolves?: FrameSolve[] | null
}

export interface MaterialComparisonMessage extends ResponseContext {
  type: 'material_comparison'
  peakDisplacement: number
  /** Shared: one mesh, one display surface, one load ramp. */
  faces: number[]
  restVertices: number[]
  labels: string[]
  materials: ComparedMaterial[]
  /**
   * Requires checked convergence for every frame and no failed fitted law.
   * Numerical rest is not independent physical/accuracy validation.
   */
  certifiable: boolean
  /**
   * Fitted-material caveats, per-material ramp notes and solver warnings. They arrive
   * here and not on `comparison_started` because the solver's have not been
   * raised yet when that message is sent.
   */
  notes: string[]
  meshDiagnostics?: MeshDiagnostics | null
}

export interface ComparisonStartedMessage extends ResponseContext {
  type: 'comparison_started'
  materials: string[]
  frames: number
}

export interface AnimationStartedMessage extends ResponseContext {
  type: 'animation_started'
  mode: string
  frames: number
}

export interface AnimationProgressMessage extends ResponseContext {
  type: 'animation_progress'
  done: number
  total: number
}

export interface SolveStartedMessage extends ResponseContext {
  type: 'solve_started'
  quality: string
  resolution: number
}

export type ServerMessage =
  | DocumentMessage
  | { type: 'material_catalog'; catalog_revision_id: string }
  | JobStateMessage
  | AnalysisMessage
  | CancelledMessage
  | AnalysisProgressMessage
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
  load_error?: string
  recovery_url?: string
}


/** One reported number and the thing that makes it reportable.
 *
 *  Built server-side by `Quantity.to_dict()`; the frontend must never
 *  construct one. Constructing it is what enforces "no number without a
 *  basis", and a client free to build its own could pick the flattering
 *  `trustworthy` flag. */
export interface AnalysisQuantity {
  name: string
  value: number
  unit: string
  basis: string
  trustworthy: boolean | null
  uncertainty: number | null
  location: number[] | null
  qualified: boolean
  mark: string
  rendered: string
}

export interface AnalysisSeries {
  name: string
  xs: number[]
  ys: number[]
}

export interface AnalysisEnvelope {
  name: string
  summary: string
  /** Null means no validated accuracy band is available for this method. */
  low: number | null
  high: number | null
  basis: string
  caveats: string[]
}

/** Observed sampling spread. These ranges do not bound the physical geometry. */
export interface WaterlineSampling {
  kind: 'observed_grid_range'
  rangeIsPhysicalBound: false
  freeboardMm: [number, number] | null
  draftMm: [number, number] | null
  waterlineMm: [number, number] | null
  gridChangeMm: {
    freeboard: number | null
    draft: number | null
    waterline: number | null
    top: number | null
    bottom: number | null
  }
  grids: {
    resolution: number
    cellMm: number
    floats: boolean
    sampledBottomMm: number | null
    sampledTopMm: number | null
    waterlineMm: number | null
    rootBandMm: [number, number] | null
    shellClear: boolean
    extentSource: 'interior_centres' | 'partial_cells' | 'unknown'
  }[]
  clearance: 'non_positive' | 'unresolved' | 'sampled_positive'
  limitations: string[]
}

/** Small-angle rigid-model diagnostics, separate from physical capsize validation. */
export interface WaterlineStability {
  method: 'polyhedral_uniform' | 'sampled_field'
  magnitudeQualified: boolean
  gmMm: number | null
  sampledGmMm: number | null
  observedGmRangeMm: [number, number] | null
  sampledSign: 'positive' | 'negative' | 'mixed_or_zero' | 'unavailable'
  physicalCapsizeValidated: false
  equilibrium: 'aligned' | 'offset' | 'unresolved'
  modelWaterlineMm: number | null
  terms: {
    kbMm: number | null
    kgMm: number | null
    bmMm: number | null
    displacementMm3: number | null
    waterplaneAreaMm2: number | null
    iMinMm4: number | null
  }
  legacyGuardPassed: boolean
  assumptions: string[]
  limitations: string[]
}

export interface AnalysisMessage extends ResponseContext {
  type: 'analysis'
  request_id: string | null
  kind: string
  quantities: AnalysisQuantity[]
  series: AnalysisSeries[]
  overlays: unknown[]
  envelope: AnalysisEnvelope
  /** Whether the result may be presented as an answer. NOT the same as
   *  "the job finished": a sweep whose trend does not clear its own
   *  discretisation noise ran perfectly and means nothing. */
  certifiable: boolean
  notes: string[]
  /** Which analyses the server still holds for this document, newest last —
   *  one slot per kind. Sent by the server rather than tracked here, because
   *  document edits drop geometry-dependent reports and a client-side list would go on
   *  offering links to reports that no longer exist. */
  retained: string[]
  /** Optional for older servers and analyses other than waterline. */
  sampling?: WaterlineSampling
  /** Optional for older servers and analyses other than waterline. */
  stability?: WaterlineStability
  /** Present for structural analyses; absent on older servers and other methods. */
  meshDiagnostics?: MeshDiagnostics | null
}

export interface AnalysisProgressMessage extends ResponseContext {
  type: 'analysis_progress'
  request_id: string | null
  done: number
  total: number
}


/** Reply to a `cancel`. `was_running` distinguishes "stopped a job" from
 *  "there was nothing to stop", which the UI needs in order to avoid
 *  reporting a cancellation that did not happen. */
export interface CancelledMessage extends ResponseContext {
  type: 'cancelled'
  kind: string | null
  was_running: boolean
  job?: ProjectJob | null
  generation?: number
}
