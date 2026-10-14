import { useEffect, useRef, useState } from 'react'
import { useDocStore } from '../store'
import {
  readWallReport, sameFabricationDocument, shrinkageRequest, wallRequest, wallVerdict,
  type FabricationDocument, type WallReport,
} from '../fabricationInputs'
import './fabricationChecks.css'

type Operation = 'wall' | 'shrinkage'
interface RequestContext {
  document: FabricationDocument
  controller: AbortController
  operation: Operation
}

async function responseError(response: Response): Promise<string> {
  try {
    const body = await response.json()
    return typeof body.detail === 'string' ? body.detail : `Request failed (${response.status}): ${JSON.stringify(body.detail ?? body)}`
  } catch {
    return `Request failed (${response.status}). Try again.`
  }
}

const mm = (value: number) => `${value.toLocaleString(undefined, { maximumSignificantDigits: 5 })} mm`

export default function FabricationChecks({ disabled = false, onBusyChange }: {
  disabled?: boolean
  onBusyChange?: (busy: boolean) => void
}) {
  const projectId = useDocStore((s) => s.projectId)
  const nodes = useDocStore((s) => s.nodes)
  const rootId = useDocStore((s) => s.rootId)
  const status = useDocStore((s) => s.status)
  const hasMesh = useDocStore((s) => s.mesh !== null)
  const computing = useDocStore((s) => s.solving || s.animating || s.analysisRunning)
  const [minimum, setMinimum] = useState('')
  const [wallResolution, setWallResolution] = useState('64')
  const [percent, setPercent] = useState('')
  const [kind, setKind] = useState('')
  const [exportResolution, setExportResolution] = useState('96')
  const [busy, setBusy] = useState<Operation | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [wall, setWall] = useState<{ document: FabricationDocument; report: WallReport } | null>(null)
  const [download, setDownload] = useState<{ document: FabricationDocument; factor: number; linear: number; kind: string; percent: string } | null>(null)
  const active = useRef<RequestContext | null>(null)

  useEffect(() => {
    onBusyChange?.(busy !== null)
    return () => onBusyChange?.(false)
  }, [busy, onBusyChange])

  useEffect(() => {
    const unsubscribe = useDocStore.subscribe((next, previous) => {
      if (next.projectId !== previous.projectId || next.nodes !== previous.nodes
        || next.rootId !== previous.rootId || next.status !== previous.status) {
        active.current?.controller.abort()
        active.current = null
        setBusy(null)
        setWall(null)
        setDownload(null)
        setError(null)
      }
    })
    return () => {
      unsubscribe()
      active.current?.controller.abort()
      active.current = null
    }
  }, [])

  const current = { projectId, nodes, rootId, status }
  const visibleWall = wall && sameFabricationDocument(wall.document, current) ? wall.report : null
  const visibleDownload = download && sameFabricationDocument(download.document, current) ? download : null
  const unavailable = disabled || busy !== null || computing || status !== 'connected' || !projectId || !rootId || !hasMesh

  function begin(operation: Operation): RequestContext | null {
    const state = useDocStore.getState()
    if (unavailable || state.status !== 'connected' || !state.projectId || !state.rootId || !state.mesh) return null
    const context = { document: { projectId: state.projectId, nodes: state.nodes, rootId: state.rootId, status: state.status },
      controller: new AbortController(), operation }
    active.current = context
    setBusy(operation)
    setError(null)
    return context
  }

  function isCurrent(context: RequestContext) {
    return active.current === context && !context.controller.signal.aborted
      && sameFabricationDocument(context.document, useDocStore.getState())
  }

  async function post(context: RequestContext, body: unknown) {
    const response = await fetch(`/export/${context.document.projectId}/${context.operation}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
      signal: context.controller.signal,
    })
    if (!response.ok) throw new Error(await responseError(response))
    return response
  }

  function finish(context: RequestContext, caught?: unknown) {
    if (isCurrent(context) && caught !== undefined) {
      setError(caught instanceof Error ? caught.message : String(caught))
    }
    if (active.current === context) {
      active.current = null
      setBusy(null)
    }
  }

  async function checkWall() {
    let body: ReturnType<typeof wallRequest>
    try { body = wallRequest(minimum, wallResolution) }
    catch (caught) { setError((caught as Error).message); return }
    const context = begin('wall')
    if (!context) return
    setWall(null)
    try {
      const response = await post(context, body)
      const result = readWallReport(await response.json())
      if (isCurrent(context)) setWall({ document: context.document, report: result })
      finish(context)
    } catch (caught) { finish(context, caught) }
  }

  async function downloadCompensatedPart() {
    let body: ReturnType<typeof shrinkageRequest>
    try { body = shrinkageRequest(percent, kind, exportResolution) }
    catch (caught) { setError((caught as Error).message); return }
    const context = begin('shrinkage')
    if (!context) return
    const requestedPercent = String(body.shrinkage * 100)
    setDownload(null)
    try {
      const response = await post(context, body)
      const factorHeader = response.headers.get('X-Scale-Factor')
      const linearHeader = response.headers.get('X-Linear-Shrinkage')
      const factor = Number(factorHeader)
      const linear = Number(linearHeader)
      if (factorHeader === null || linearHeader === null || !Number.isFinite(factor) || factor <= 0
        || !Number.isFinite(linear) || linear < 0 || linear >= 1
        || response.headers.get('X-Shrinkage-Kind') !== body.kind) {
        throw new Error('The export did not return consistent shrinkage settings. No file was downloaded.')
      }
      const blob = await response.blob()
      if (isCurrent(context)) {
        const url = URL.createObjectURL(blob)
        const link = document.createElement('a')
        link.href = url
        link.download = `${context.document.projectId}_${body.kind}_${requestedPercent}pct_compensated.stl`
        link.click()
        setTimeout(() => URL.revokeObjectURL(url), 10_000)
        setDownload({ document: context.document, factor, linear, kind: body.kind, percent: requestedPercent })
      }
      finish(context)
    } catch (caught) { finish(context, caught) }
  }

  const verdict = visibleWall ? wallVerdict(visibleWall) : null

  return (
    <div className="fabrication-checks">
      <section aria-labelledby="fabrication-wall-title">
        <h3 id="fabrication-wall-title">Check wall thickness</h3>
        <p>Sample the current, undeformed part before fabrication. A thin feature can fall between samples, so this cannot prove every wall is thick enough.</p>
        <form noValidate onSubmit={(event) => { event.preventDefault(); void checkWall() }}>
          <label>
            <span>Required minimum wall (mm) <small>optional</small></span>
            <input type="number" step="any" min="0" value={minimum} disabled={busy !== null}
              placeholder="Use your process requirement" onChange={(event) => { setMinimum(event.target.value); setWall(null); setError(null) }} />
          </label>
          <p className="fabrication-checks-hint">Leave blank to measure without choosing a process limit.</p>
          <details>
            <summary>Wall sampling settings</summary>
            <label><span>Samples per axis</span>
              <input type="number" min="8" step="1" value={wallResolution} disabled={busy !== null}
                onChange={(event) => { setWallResolution(event.target.value); setWall(null); setError(null) }} />
            </label>
            <p>More samples may reveal smaller features. Doubling this value uses about eight times as many grid samples.</p>
          </details>
          <button className="export-button" type="submit" disabled={unavailable}>
            {busy === 'wall' ? 'Checking wall thickness…' : 'Check wall thickness'}
          </button>
        </form>
        {visibleWall && verdict && (
          <div className={`fabrication-checks-result ${verdict.tone}`} role="status">
            <strong>{verdict.title}</strong>
            <dl>
              <div><dt>Thinnest sampled wall</dt><dd>{visibleWall.minWall === null ? 'Not measured' : mm(visibleWall.minWall)}</dd></div>
              <div><dt>Features below this may be missed</dt><dd>{mm(visibleWall.resolvableBelow)}</dd></div>
              <div><dt>Grid spacing</dt><dd>{mm(visibleWall.spacing)}</dd></div>
              {visibleWall.processMinimum !== undefined && <div><dt>Your required minimum</dt><dd>{mm(visibleWall.processMinimum)}</dd></div>}
              <div><dt>Sampling</dt><dd>{visibleWall.resolution} per axis · {visibleWall.ridgeSamples.toLocaleString()} ridge samples</dd></div>
              {visibleWall.minWall !== null && <div><dt>Location (x, y, z)</dt><dd>{visibleWall.location === null ? 'Not measured' : `${visibleWall.location.map((n) => n.toLocaleString(undefined, { maximumSignificantDigits: 4 })).join(', ')} mm`}</dd></div>}
            </dl>
            <p>{visibleWall.caveat}</p>
          </div>
        )}
      </section>

      <section aria-labelledby="fabrication-shrinkage-title">
        <h3 id="fabrication-shrinkage-title">Compensate cure shrinkage</h3>
        <p>Download an enlarged part STL using the shrinkage reported by your material data. Linear and volumetric percentages are different; choose the stated convention.</p>
        <form noValidate onSubmit={(event) => { event.preventDefault(); void downloadCompensatedPart() }}>
          <label><span>Shrinkage convention</span>
            <select value={kind} disabled={busy !== null} onChange={(event) => { setKind(event.target.value); setDownload(null); setError(null) }}>
              <option value="">Choose from your material data</option>
              <option value="linear">Linear (change in length)</option>
              <option value="volumetric">Volumetric (change in volume)</option>
            </select>
          </label>
          <label><span>Cure shrinkage (%)</span>
            <input type="number" min="0" max="99.999999" step="any" value={percent} disabled={busy !== null}
              placeholder="Enter the measured or datasheet %" onChange={(event) => { setPercent(event.target.value); setDownload(null); setError(null) }} />
          </label>
          <details>
            <summary>STL sampling settings</summary>
            <label><span>Samples per axis</span>
              <input type="number" min="2" step="1" value={exportResolution} disabled={busy !== null}
                onChange={(event) => { setExportResolution(event.target.value); setDownload(null); setError(null) }} />
            </label>
          </details>
          <button type="submit" className="export-button" disabled={unavailable || !kind || !percent.trim()}>
            {busy === 'shrinkage' ? 'Building compensated STL…' : 'Download shrinkage-compensated part STL'}
          </button>
        </form>
        <p className="fabrication-checks-hint">Assumes free, uniform shrinkage about the part’s centre. It does not model gripping a core or residual stress. This download leaves your design and the mold-halves export unchanged.</p>
        {visibleDownload && (
          <div className="fabrication-checks-result neutral" role="status">
            <strong>Compensated STL downloaded</strong>
            <p>{visibleDownload.percent}% {visibleDownload.kind} shrinkage. Server scale factor: ×{visibleDownload.factor.toFixed(6)}; equivalent linear shrinkage: {(visibleDownload.linear * 100).toLocaleString(undefined, { maximumFractionDigits: 4 })}%.</p>
          </div>
        )}
      </section>
      {error && <p className="fabrication-checks-error" role="alert">{error}</p>}
      {(status !== 'connected' || !hasMesh || !rootId) && <p className="fabrication-checks-hint">Connect to a project with visible geometry to run these checks.</p>}
    </div>
  )
}
