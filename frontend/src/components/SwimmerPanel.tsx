import { useState } from 'react'
import { useDocStore } from '../store'
import { buildSwimmerRequest, SWIMMER_ANALYSES, type SwimmerAnalysisKind, type SwimmerInputs } from '../swimmerAnalysis'
import type { AnalysisMessage } from '../types'

function FlotationResult({ analysis, projectId }: { analysis: AnalysisMessage; projectId: string }) {
  const label = SWIMMER_ANALYSES.find((item) => item.kind === analysis.kind)?.label
  if (!label) return null
  const report = `/export/${encodeURIComponent(projectId)}/report`
  const query = `?kind=${encodeURIComponent(analysis.kind)}`

  return (
    <section className="swimmer-result" aria-label={`${label} result`}>
      <h3>{label} result</h3>
      {!analysis.certifiable && (
        <p className="swimmer-warning" role="status">
          This analysis did not pass all qualification checks. Review the marked quantities and limits below.
        </p>
      )}
      {analysis.quantities.length > 0 && (
        <dl className="swimmer-quantities">
          {analysis.quantities.map((quantity, index) => (
            <div key={index} className={quantity.qualified ? undefined : 'unqualified'}>
              <dt>{quantity.name}</dt>
              <dd>
                <span>{quantity.mark}{quantity.rendered} {quantity.unit}</span>
                {quantity.location && <small>at ({quantity.location.map((value) => value.toFixed(1)).join(', ')}) mm</small>}
              </dd>
            </div>
          ))}
        </dl>
      )}
      <details className="swimmer-result-notes" open>
        <summary>Interpretation & limits</summary>
        <p>{analysis.envelope.summary}</p>
        {analysis.notes.map((note, index) => <p key={index}>{note}</p>)}
        {analysis.envelope.caveats.length > 0 && (
          <ul>{analysis.envelope.caveats.map((note, index) => <li key={index}>{note}</li>)}</ul>
        )}
      </details>
      <details className="swimmer-result-notes">
        <summary>Basis for each quantity</summary>
        {analysis.quantities.map((quantity, index) => (
          <p key={index}><strong>{quantity.name}:</strong> {quantity.basis}</p>
        ))}
      </details>
      <p className="swimmer-export">
        Export with limits:{' '}
        <a className="export-link" href={`${report}.html${query}`} target="_blank" rel="noreferrer">HTML</a>
        {' · '}
        <a className="export-link" href={`${report}.md${query}`} target="_blank" rel="noreferrer">Markdown</a>
      </p>
    </section>
  )
}

interface Props {
  onCreateSwimmer: () => void
  creating: boolean
}

/** The swimmer workflow uses the same server reports and qualification marks as every other analysis. */
export default function SwimmerPanel({ onCreateSwimmer, creating }: Props) {
  const status = useDocStore((state) => state.status)
  const order = useDocStore((state) => state.order)
  const rootId = useDocStore((state) => state.rootId)
  const projectId = useDocStore((state) => state.projectId)
  const running = useDocStore((state) => state.analysisRunning)
  const solving = useDocStore((state) => state.solving)
  const animating = useDocStore((state) => state.animating)
  const analysis = useDocStore((state) => state.analysis)
  const progress = useDocStore((state) => state.analysisProgress)
  const error = useDocStore((state) => state.errorMessage)
  const runAnalysis = useDocStore((state) => state.runAnalysis)
  const cancel = useDocStore((state) => state.cancelAnalysis)
  const [kind, setKind] = useState<SwimmerAnalysisKind>('waterline')
  const [input, setInput] = useState<SwimmerInputs>({
    water: 'fresh', flooded: false, up: 'z', resolution: 'standard',
    depth: '', separation: '1', station: '',
  })
  const setField = <K extends keyof SwimmerInputs>(key: K, value: SwimmerInputs[K]) =>
    setInput((previous) => ({ ...previous, [key]: value }))
  const request = buildSwimmerRequest(kind, input)
  const ready = status === 'connected' && !!rootId && order.length > 0
  const busy = running || solving || animating || creating
  const isFlotation = kind !== 'mass_properties' && kind !== 'cavity_load'
  const selected = SWIMMER_ANALYSES.find((item) => item.kind === kind)!

  return (
    <section className="panel swimmer-panel" aria-labelledby="swimmer-heading">
      <h2 id="swimmer-heading">Swimmer · flotation</h2>
      <p className="swimmer-intro">Check mass, flotation and ballast before designing propulsion.</p>
      <p className="swimmer-hint">Static body checks. Swimming speed, thrust and gait are not modelled.</p>
      <button className="swimmer-starter" disabled={busy} onClick={onCreateSwimmer}>
        {creating ? 'Creating hull…' : 'Start a swimmer hull'}
      </button>
      <p className="swimmer-hint">Creates a separate editable starter with a sealed cavity and silicone material.</p>

      <fieldset disabled={!ready || busy} className="swimmer-fields">
        <label className="swimmer-field">
          <span>Check</span>
          <select value={kind} onChange={(event) => setKind(event.target.value as SwimmerAnalysisKind)}>
            {SWIMMER_ANALYSES.map((item) => <option key={item.kind} value={item.kind}>{item.label}</option>)}
          </select>
        </label>
        <p className="swimmer-question">{selected.question}</p>
        {kind !== 'mass_properties' && (
          <label className="swimmer-field">
            <span>Water</span>
            <select value={input.water} onChange={(event) => setField('water', event.target.value as SwimmerInputs['water'])}>
              <option value="fresh">Fresh water</option>
              <option value="sea">Sea water</option>
            </select>
          </label>
        )}
        {isFlotation && (
          <>
            <label className="swimmer-field">
              <span>Cavities</span>
              <select value={input.flooded ? 'flooded' : 'sealed'} onChange={(event) => setField('flooded', event.target.value === 'flooded')}>
                <option value="sealed">Sealed, air-filled</option>
                <option value="flooded">Flooded with water</option>
              </select>
            </label>
            <label className="swimmer-field">
              <span>Up direction</span>
              <select value={input.up} onChange={(event) => setField('up', event.target.value as SwimmerInputs['up'])}>
                <option value="z">+Z (default)</option>
                <option value="y">+Y</option>
                <option value="x">+X</option>
              </select>
            </label>
          </>
        )}
        {kind === 'ballast_trim' && (
          <>
            <label className="swimmer-field">
              <span>Upright margin (mm)</span>
              <input type="number" min="0" step="0.1" value={input.separation}
                onChange={(event) => setField('separation', event.target.value)} />
            </label>
            <p className="swimmer-hint">Target height of the centre of buoyancy above the centre of mass. Ballast is an ideal point mass; add a real insert and recheck.</p>
          </>
        )}
        {kind === 'level_trim' && (
          <>
            <label className="swimmer-field">
              <span>Ballast distance (mm)</span>
              <input type="number" min="0.1" step="1" placeholder="Automatic" value={input.station}
                onChange={(event) => setField('station', event.target.value)} />
            </label>
            <p className="swimmer-hint">Leave blank to find a point inside the solid. A distance is measured from the centre of mass toward the buoyancy offset. Read the remaining offset after ballast; this is not a guarantee of level trim.</p>
          </>
        )}
        {kind === 'cavity_load' && (
          <>
            <label className="swimmer-field">
              <span>Operating depth (m)</span>
              <input type="number" min="0" step="0.1" placeholder="Enter depth" value={input.depth}
                onChange={(event) => setField('depth', event.target.value)} />
            </label>
            <p className="swimmer-hint">Assumes cavities sealed at atmospheric pressure. Reports the pressure load; collapse and depth survival are not predicted.</p>
          </>
        )}
        <label className="swimmer-field">
          <span>Sampling</span>
          <select value={input.resolution} onChange={(event) => setField('resolution', event.target.value as SwimmerInputs['resolution'])}>
            <option value="standard">Standard · 64 / 96</option>
            <option value="fine">Fine · 96 / 144</option>
          </select>
        </label>
        <p className="swimmer-hint">Two grids estimate numerical uncertainty. Fine sampling is slower and helps resolve thin walls.</p>
        {request.error && <p className="swimmer-hint swimmer-warning">{request.error}</p>}
        <button className="swimmer-run" disabled={!!request.error} onClick={() => {
          if (!request.error) runAnalysis(request.kind!, request.params!)
        }}>Run {selected.label.toLowerCase()}</button>
      </fieldset>
      {!ready && <p className="swimmer-hint" role="status">{status !== 'connected' ? 'Connect to a project to run a check.' : 'Add a body, or start a swimmer hull above.'}</p>}
      {busy && (
        <p className="swimmer-progress" role="status">
          {running ? `Analysis running${progress ? ` · ${progress.done} / ${progress.total}` : '…'}` : creating ? 'Creating a swimmer hull…' : 'Waiting for the current solve or animation…'}
          {running && <button onClick={cancel}>Cancel analysis</button>}
        </p>
      )}
      {error && <p className="swimmer-warning" role="alert">{error}</p>}
      <details className="swimmer-help">
        <summary>What these checks cover</summary>
        <p>Static hydrostatics of the undeformed body. Swimming speed, thrust, drag and gait are not modelled.</p>
        <p>Assign material to the body for mass and flotation. Closed geometry defines sealed cavities; a pressure feature is not required. Surface checks use the attitude drawn and do not rotate the body into equilibrium.</p>
        <p>Changing these controls applies to the next run. Results and exports describe the settings in their own notes; editing the body clears them.</p>
      </details>
      {analysis && projectId && <FlotationResult analysis={analysis} projectId={projectId} />}
    </section>
  )
}
