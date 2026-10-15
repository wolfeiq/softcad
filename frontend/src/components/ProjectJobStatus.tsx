import { isOwnRequest, projectBusy, useDocStore } from '../store'

const labels: Record<string, string> = {
  solve: 'Structural solve', animate: 'Animation', compare_materials: 'Material comparison',
  run_analysis: 'Analysis', stl: 'Part STL export', usd: 'USD export', undercuts: 'Undercut check',
  mold: 'Mold export', volume: 'Material volume export', wall: 'Wall thickness check',
  shrinkage: 'Shrinkage-compensated export',
  draft: 'Nominal mold draft check', mold_draft: 'Nominal mold draft check',
  material_fit: 'Material curve fit',
  material_evaluation: 'Frozen material-fit evaluation',
  obj: 'Nominal OBJ export', export_obj: 'Nominal OBJ export',
  export_stl: 'Part STL export', export_usd: 'USD export', check_undercuts: 'Undercut check',
  export_mold: 'Mold export', export_volume: 'Material volume export', minimum_wall: 'Wall thickness check',
  export_shrinkage: 'Shrinkage-compensated export',
}

export default function ProjectJobStatus() {
  const job = useDocStore((state) => state.projectJob)
  const pending = useDocStore((state) => state.pendingJob)
  const busy = useDocStore(projectBusy)
  const cancel = useDocStore((state) => state.cancelProjectJob)
  if (!busy) return null
  const cancelling = job?.state === 'cancelling' || pending?.state === 'cancelling'
  const kind = job?.kind ?? pending?.kind ?? 'run_analysis'
  const elsewhere = !!job && !isOwnRequest(job.request_id)
  return <div className="workspace-job" role="status" aria-live="polite">
    <div><strong>{cancelling ? 'Cancelling; waiting for calculation to stop' : `${labels[kind] ?? 'Project calculation'} in progress`}</strong>
      <span>{elsewhere ? 'Started in another viewer. ' : ''}Checks and exports share one job for this project.{cancelling ? ' New work can start when it stops.' : ''}</span></div>
    <button type="button" disabled={cancelling} onClick={cancel}>{cancelling ? 'Cancelling…' : 'Cancel project job'}</button>
  </div>
}
