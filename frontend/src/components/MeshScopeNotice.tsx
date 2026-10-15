import type { MeshDiagnostics } from '../types'
import { readMeshDiagnostics } from '../meshScope'

const format = (value: number) => value.toLocaleString(undefined, { maximumSignificantDigits: 6 })

/** Visible scope is separate from capped/collapsed solver notes. */
export default function MeshScopeNotice({ diagnostics, label = 'Simulation mesh' }: {
  diagnostics?: MeshDiagnostics | null
  label?: string
}) {
  const observed = readMeshDiagnostics(diagnostics)
  const meshes = observed?.meshes ?? []
  const removed = observed?.any_components_removed === true
  const unknown = !meshes.length || !!observed?.unknown_mesh_count
  const single = meshes.length === 1 ? meshes[0] : null
  const summary = removed
    ? single && single.discarded_tet_count > 0
      ? `Uses 1 of ${single.component_count} observed mesh components; ${single.component_count - 1} discarded.`
      : 'Components were discarded from one or more observed meshes.'
    : unknown ? 'Component selection is not recorded for every mesh.'
      : 'No observed tetrahedra were discarded.'

  return <section className={`mesh-scope${removed || unknown ? ' warn' : ''}`} aria-label={`${label} scope`}>
    <p className="mesh-scope-summary"><strong>{label}:</strong> {summary}</p>
    {removed && <p>Results involving a filtered mesh describe its automatically retained component, not the whole design. Separate bodies were not simulated together.</p>}
    {unknown && removed && <p>Some component-selection evidence is unavailable.</p>}
    <details>
      <summary>Mesh scope details</summary>
      <p>Counts and volumes describe sampled tetrahedra in the rest configuration before and after component filtering, not the deformed playback. They do not prove complete coverage of the authored geometry or physical accuracy.</p>
      {meshes.length > 1 && <p>Each observation is a separate mesh. These counts and volumes must not be added together as a design total.</p>}
      {meshes.map((mesh, index) => <div className="mesh-scope-observation" key={index}>
        <strong>Mesh observation {index + 1}</strong>
        {mesh ? <>
          <p>{mesh.component_count} observed components; 1 retained, {mesh.component_count - 1} discarded. Selection uses the largest face-connected group by tetrahedron count.</p>
          <dl>
            <div><dt>Candidate tetrahedra</dt><dd>{mesh.candidate_tet_count.toLocaleString()}</dd></div>
            <div><dt>Retained tetrahedra</dt><dd>{mesh.retained_tet_count.toLocaleString()}</dd></div>
            <div><dt>Discarded tetrahedra</dt><dd>{mesh.discarded_tet_count.toLocaleString()}</dd></div>
            <div><dt>Candidate mesh volume</dt><dd>{format(mesh.candidate_volume_mm3)} mm³</dd></div>
            <div><dt>Retained mesh volume</dt><dd>{format(mesh.retained_volume_mm3)} mm³</dd></div>
            <div><dt>Discarded mesh volume</dt><dd>{format(mesh.discarded_volume_mm3)} mm³</dd></div>
          </dl>
          <p>{mesh.basis}</p>
        </> : <p>Component selection not recorded.</p>}
      </div>)}
      {observed && observed.unknown_mesh_count > 0 && <p>{observed.unknown_mesh_count} mesh observation(s) have unknown selection.</p>}
    </details>
  </section>
}
