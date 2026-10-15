import { useDocStore, type Quality } from '../store'
import { readSimulationPreflight } from '../simulationPreflight'

const mpa = (value: number) => (value / 1e6).toLocaleString('en', { maximumSignificantDigits: 4 })

export default function SimulationPreflightNotice({ quality }: { quality: Quality }) {
  const advisory = useDocStore(state => state.simulationPreflight)
  const revisionId = useDocStore(state => state.revisionId)
  const pendingEdits = useDocStore(state => state.pendingEdits)
  const status = useDocStore(state => state.status)
  const current = status === 'connected' && pendingEdits === 0 ? readSimulationPreflight(advisory, revisionId) : null
  const tier1 = quality === 'preview' || quality === 'accurate'
  const available = current?.status === 'available'
  const candidates = available ? current.high_stiffness_materials : []
  return <div className={`simulation-preflight${candidates.length ? ' warning' : ''}`} role="note" aria-label="Before simulation">
    <strong>Before Solve and Animate</strong>
    {!available && <p>Material applicability is unknown. {pendingEdits > 0 ? 'Waiting for the edited inputs.' :
      status !== 'connected' ? 'Connect to receive current material information.' : current?.reason || 'Current authored material information is unavailable.'}</p>}
    {available && (candidates.length ? <>
      <p>Authored material candidates exceed Tier 1’s {mpa(current.tier1_ceiling_pa)} MPa stiffness ceiling:</p>
      <ul>{candidates.map((material, index) => <li key={index}>{material.name}: {mpa(material.youngs_modulus_pa)} MPa</li>)}</ul>
    </> : <p>No authored constituent above Tier 1’s {mpa(current.tier1_ceiling_pa)} MPa ceiling was identified. This is not a pass or an accuracy check.</p>)}
    <p><strong>Solve:</strong> {tier1 ? 'Tier 1 sampled-material diagnostic.' : 'Tier 2; applicability not established here.'}
      {' '}<strong>Animate:</strong> Tier 1 for both modes, independent of the Solve tier.</p>
    {current && current.declared_insert_count !== null && current.declared_insert_count > 0 && <p>
      {current.declared_insert_count} declared insert(s). Static Tier 1 masks inserts in its stiffness check; all-inclusion meshes are still checked.
      {' '}Animation has no inclusion mask and may warn on insert material.
    </p>}
    {current?.declared_insert_count === null && <p>Declared-insert information is unknown.</p>}
    <details><summary>What this advisory checks</summary>
      <p>These are constituents of the active shape’s material palette. Their presence does not establish the sampled soft-region maximum. This Tier 1 advisory does not establish Tier 2 applicability or physical accuracy.</p>
      <p>Static Tier 1 excludes declared-inclusion elements from its stiffness check when soft elements exist, and checks all elements when none do. The mask does not make the solver rigid-body physics. Both animation modes use Tier 1, independently of the Solve tier selector; the stiffness ceiling still applies.</p>
      <p>Material comparison uses its selected comparison materials; this authored-palette advisory does not assess them. All launch options remain available. Numerical convergence and physical validation still need their separate checks.</p>
      {current && <><p>{current.basis}</p><p>Input revision: <code>{current.revision_id}</code></p></>}
    </details>
  </div>
}
