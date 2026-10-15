import { useEffect, useRef, useState } from 'react'
import { projectBusy, useDocStore, type HttpJob } from '../store'
import { downloadProjectBlob, projectResponse } from '../projectRequests'

export default function NominalObjExport() {
  const ready = useDocStore(s => s.status === 'connected' && s.documentRevision !== null && !!s.mesh?.vertices?.length)
  const unavailable = useDocStore(s => projectBusy(s) || !!s.pendingEdits)
  const [error, setError] = useState<string | null>(null)
  const active = useRef<HttpJob | null>(null)
  useEffect(() => {
    const unsubscribe = useDocStore.subscribe((next, previous) => {
      if (next.documentEpoch !== previous.documentEpoch) {
        active.current = null
        setError(null)
      }
    })
    return () => { unsubscribe(); active.current?.cancel(); active.current = null }
  }, [])

  async function download() {
    let job: HttpJob | null = null
    try {
      job = useDocStore.getState().beginHttpJob('obj')
      active.current = job
      setError(null)
      await downloadProjectBlob(job, await projectResponse(job, 'obj'), `${job.projectId}.obj`)
    } catch (cause) {
      if (!job || job.isCurrent()) setError(cause instanceof Error ? cause.message : String(cause))
    } finally {
      if (active.current === job) active.current = null
      job?.finish()
    }
  }

  return <section aria-label="Nominal OBJ export">
    <button className="export-button" disabled={!ready || unavailable} onClick={download}>Download nominal OBJ</button>
    <p className="param-note">Undeformed triangular geometry in millimetres, Z-up, with the current input identity in file comments. No materials, textures, loads or animation are encoded. Finite sampling can miss thin features; this is not manufacturing validation. STEP export is unsupported.</p>
    {error && <p className="undercut-report warn" role="alert">{error}</p>}
  </section>
}
