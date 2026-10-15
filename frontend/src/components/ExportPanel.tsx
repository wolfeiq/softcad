import { useEffect, useRef, useState } from 'react'
import { projectBusy, useDocStore, type HttpJob } from '../store'
import { downloadProjectBlob, projectResponse } from '../projectRequests'
import FabricationChecks from './FabricationChecks'
import MoldRecipeEditor from './MoldRecipeEditor'
import NominalObjExport from './NominalObjExport'

export default function ExportPanel() {
  const projectId = useDocStore((s) => s.projectId)
  const hasMaterial = useDocStore((s) => !!s.mesh?.stiffness)
  const computing = useDocStore(projectBusy)
  const pendingEdits = useDocStore((s) => s.pendingEdits)
  const ready = useDocStore((s) => s.status === 'connected' && s.documentRevision !== null && !!s.mesh)

  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const active = useRef<HttpJob | null>(null)

  useEffect(() => {
    const unsubscribe = useDocStore.subscribe((next, previous) => {
      if (next.documentEpoch !== previous.documentEpoch) {
        active.current = null
        setBusy(null)
        setError(null)
      }
    })
    return () => { unsubscribe(); active.current?.cancel(); active.current = null }
  }, [])

  if (!projectId) return null

  const unavailable = computing || !!pendingEdits || !ready

  async function run(label: string, fn: (job: HttpJob) => Promise<void>) {
    let job: HttpJob | null = null
    try {
      job = useDocStore.getState().beginHttpJob(label)
      active.current = job
      setBusy(label)
      setError(null)
      await fn(job)
    } catch (e) {
      if (!job || job.isCurrent()) setError(e instanceof Error ? e.message : String(e))
    } finally {
      if (!job || active.current === job) { active.current = null; setBusy(null) }
      job?.finish()
    }
  }

  return (
    <div className="export-panel">
      <h2>Fabrication</h2>

      <NominalObjExport />

      <button
        className="export-button"
        disabled={unavailable}
        onClick={() =>
          run('stl', async (job) => {
            await downloadProjectBlob(job, await projectResponse(job, 'stl'), `${job.projectId}.stl`)
          })
        }
      >
        Download part STL
      </button>

      {/* Recorded as unreachable in 2.47 and again in 2.48: the route existed
          and nothing pointed at it, which for anyone who does not read the
          server is the same as it not existing. The note is not decoration —
          a hand-off file's two silent failure modes are its units and whether
          its points are the rest shape or a settled one, and the person
          clicking this is the only one who can tell which they wanted. */}
      <button
        className="export-button"
        disabled={unavailable}
        onClick={() =>
          run('usd', async (job) => {
            await downloadProjectBlob(job, await projectResponse(job, 'usd'), `${job.projectId}.usda`)
          })
        }
      >
        Download USD (for simulation)
      </button>
      <p className="param-note">
        Geometry, the material field, and a tetrahedral simulation mesh — in millimetres, Z-up. Carries
        no feature tree, no boundary conditions and no accuracy envelope, and says so in the file. If a
        solve is retained the points are the <em>settled</em> shape and the stage is labelled
        <code> solved</code>; otherwise they are the nominal one. Editing the document drops the solve, so
        an export after an edit reverts to nominal rather than describing a shape that no longer exists.
      </p>

      <MoldRecipeEditor />

      <div className="param-group-label">volume export</div>
      {!hasMaterial && <p className="param-note">Needs a material — add a Material or Gradient feature.</p>}
      <button
        className="export-button"
        disabled={unavailable || !hasMaterial}
        onClick={() =>
          run('volume', async (job) => downloadProjectBlob(job,
            await projectResponse(job, 'volume', { mode: 'labels', resolution: 48 }), `${job.projectId}_labels.zip`))
        }
      >
        {busy === 'volume' ? 'Sampling…' : 'Multi-material slices (zip)'}
      </button>
      <p className="param-note">
        Grayscale-DLP export needs your printer's measured dose calibration, so it is API-only rather than a button
        with a guessed curve — a generic ramp cures to the wrong stiffness on every real machine.
      </p>

      {error && <p className="undercut-report warn">{error}</p>}
      {!!pendingEdits && <p className="param-note" role="status">Updating the model before export…</p>}
      <FabricationChecks />
    </div>
  )
}
