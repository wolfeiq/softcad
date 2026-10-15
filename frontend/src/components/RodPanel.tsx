import { useMemo, useState } from 'react'
import { projectBusy, useDocStore } from '../store'
import { buildRodRequest, DEFAULT_ROD_INPUTS, rodPlot, rodSetupIssue, type RodInputs } from '../rodInputs'
import type { AnalysisMessage, AnalysisSeries } from '../types'
import './rodPanel.css'

function tick(value: number) {
  return value === 0 ? '0' : Number(value.toPrecision(4)).toString()
}

function CentrelinePlot({ series }: { series: AnalysisSeries[] }) {
  const result = useMemo(() => rodPlot(series), [series])
  if (!result.plot) return <p className="rod-panel-warning">{result.error}</p>
  const { plot } = result
  const colors = ['#83e3c0', '#edbd7b', '#91b9ef']
  return <figure className="rod-panel-plot">
    <svg viewBox={`0 0 ${plot.width} ${plot.height}`} role="img" aria-label="Rod deflection in millimetres along arc length in millimetres, on linear axes">
      <line x1={plot.left} y1={plot.top} x2={plot.left} y2={plot.bottom} />
      <line x1={plot.left} y1={plot.bottom} x2={plot.right} y2={plot.bottom} />
      {plot.yMax > 0 && <>
        <line className="rod-panel-grid" x1={plot.left} y1={plot.top} x2={plot.right} y2={plot.top} />
        <text x={plot.left - 7} y={plot.top + 4} textAnchor="end">{tick(plot.yMax)}</text>
      </>}
      <text x={plot.left - 7} y={plot.bottom + 4} textAnchor="end">0</text>
      <text x={plot.left} y={plot.bottom + 19} textAnchor="middle">0</text>
      <text x={plot.right} y={plot.bottom + 19} textAnchor="end">{tick(plot.xMax)}</text>
      <text x={(plot.left + plot.right) / 2} y={plot.height - 8} textAnchor="middle">Arc length (mm) · linear</text>
      <text x={plot.left} y={14}>Deflection (mm)</text>
      {plot.paths.map((path, index) => <polyline key={index} points={path.points} fill="none" stroke={colors[index % colors.length]} strokeWidth={2.5} />)}
    </svg>
    <figcaption>{plot.paths.map((path) => path.name).join(' · ')}{plot.yMax === 0 ? ' — all returned deflections are zero.' : ''}</figcaption>
  </figure>
}

function ReportLinks({ projectId, revisionId }: { projectId: string; revisionId?: string }) {
  const identityRequired = useDocStore((state) => !!state.revisionId || !!state.activeVariantId)
  const base = `/export/${encodeURIComponent(projectId)}/report`
  const query = new URLSearchParams({ kind: 'rod' })
  if (revisionId) query.set('expected_revision_id', revisionId)
  if (identityRequired && !revisionId) return <p className="rod-panel-warning">Run the analysis again to export a report with its input revision.</p>
  return <div className="rod-panel-exports">
    <a href={`${base}.html?${query}`} target="_blank" rel="noreferrer">Open full rod report ↗</a>
    <a href={`${base}.md?${query}`} target="_blank" rel="noreferrer">Save Markdown</a>
  </div>
}

function RodResult({ analysis, projectId }: { analysis: AnalysisMessage; projectId: string }) {
  return <section className="rod-panel-result" aria-label="Rod deflection result">
    <h3>Rod result</h3>
    <p className={analysis.certifiable ? 'rod-panel-status' : 'rod-panel-warning'} role="status">
      {analysis.certifiable ? 'The solver reports that it reached rest. Read the qualification of each value below.' : 'This result did not pass its qualification checks. Read the solver notes before using the deflection.'}
    </p>
    <CentrelinePlot series={analysis.series} />
    <dl className="rod-panel-quantities">
      {analysis.quantities.map((quantity, index) => <div key={index} className={quantity.qualified ? '' : 'rod-panel-unqualified'}>
        <dt>{quantity.name}</dt>
        <dd>
          {quantity.mark && <strong className="rod-panel-mark">{quantity.mark.replaceAll('**', '').trim()}</strong>}
          <span>{quantity.rendered} <small>{quantity.unit}</small></span>
          <p>{quantity.basis}</p>
          {quantity.location && <p>Position: ({quantity.location.map(tick).join(', ')}) mm</p>}
        </dd>
      </div>)}
    </dl>
    <div className="rod-panel-envelope">
      <strong>{analysis.envelope.name}</strong>
      <p>{analysis.envelope.summary}</p>
      <p>{analysis.envelope.basis}</p>
    </div>
    <details className="rod-panel-details" open>
      <summary>Solver notes & limits</summary>
      {analysis.notes.map((note, index) => <p key={index}>{note}</p>)}
      {analysis.envelope.caveats.length > 0 && <ul>{analysis.envelope.caveats.map((note, index) => <li key={index}>{note}</li>)}</ul>}
    </details>
    <ReportLinks projectId={projectId} revisionId={analysis.revision_id} />
  </section>
}

export default function RodPanel({ onEditModel }: { onEditModel?: () => void }) {
  const status = useDocStore((state) => state.status)
  const rootId = useDocStore((state) => state.rootId)
  const nodes = useDocStore((state) => state.nodes)
  const mesh = useDocStore((state) => state.mesh)
  const projectId = useDocStore((state) => state.projectId)
  const analysis = useDocStore((state) => state.analysis)
  const running = useDocStore((state) => state.analysisRunning)
  const progress = useDocStore((state) => state.analysisProgress)
  const error = useDocStore((state) => state.errorMessage)
  const runAnalysis = useDocStore((state) => state.runAnalysis)
  const cancel = useDocStore((state) => state.cancelAnalysis)
  const [input, setInput] = useState<RodInputs>(DEFAULT_ROD_INPUTS)
  const setField = (name: keyof RodInputs, value: string) => setInput((previous) => ({ ...previous, [name]: value }))
  const request = buildRodRequest(input)
  const boundaryIssue = useMemo(() => rodSetupIssue(nodes, rootId), [nodes, rootId])
  const setupIssue = boundaryIssue || (!mesh ? 'Wait for the model preview to finish before running this analysis.'
    : !mesh.stiffness?.length ? 'Assign a Material or Gradient to the active model using Materials & loads. Rod deflection needs its stiffness and density.' : null)
  const connected = status === 'connected' && !!projectId
  const busy = useDocStore(projectBusy)
  const result = analysis?.kind === 'rod' ? analysis : null
  const hasRetainedRod = analysis?.retained.includes('rod')

  const start = () => {
    if (!connected || busy || setupIssue || !request.params) return
    runAnalysis('rod', request.params)
  }

  return <section className="rod-panel" aria-label="Rod bending analysis">
    <p className="rod-panel-eyebrow">Analysis · slender bodies</p>
    <h2>Bend a straight rod</h2>
    <p>Estimate bending along a straight, slender body using a one-dimensional centreline. Choose this only when its cross-section stays roughly rigid.</p>
    <div className="rod-panel-scope">
      <strong>Check that this model fits your part</strong>
      <p>No twist, pressure actuation or contact. A swelling chamber, curved arm or ballooning bellows needs a 3D model. Rod mode represents one bending direction.</p>
      <p>This is not the fast mode. More segments can make it much slower; a run can take several minutes.</p>
    </div>
    {!connected && <p className="rod-panel-warning" role="status">Connect to a project before running rod analysis.</p>}
    {connected && setupIssue && <div className="rod-panel-warning" role="status">
      <p>{setupIssue}</p>
      {onEditModel && <button type="button" onClick={onEditModel}>Edit model & loads</button>}
    </div>}
    <fieldset className="rod-panel-inputs" disabled={!connected || busy}>
      <label>
        <span>Direction along the body’s length</span>
        <select value={input.axis} onChange={(event) => setField('axis', event.target.value)}>
          <option value="x">X axis</option><option value="y">Y axis</option><option value="z">Z axis</option>
        </select>
        <small>The reduction does not find a curved centreline.</small>
      </label>
      <div className="rod-panel-input-row">
        <label><span>Centreline segments</span><input type="number" min={2} step={1} value={input.segments} onChange={(event) => setField('segments', event.target.value)} /><small>{buildRodRequest(input).params ? `${Number(input.segments) + 1} nodes along the length` : 'At least 2 segments / 3 nodes'}</small></label>
        <label><span>Maximum solver steps</span><input type="number" min={1} step={1} value={input.maxSteps} onChange={(event) => setField('maxSteps', event.target.value)} /><small>Increase if the solver does not reach rest.</small></label>
      </div>
    </fieldset>
    {request.error && <p className="rod-panel-warning" role="alert">{request.error}</p>}
    <button type="button" className="rod-panel-primary" disabled={!connected || busy || !!setupIssue || !!request.error} onClick={start}>Run rod analysis</button>
    {busy && <div className="rod-panel-pending" role="status">
      <p>A project calculation is running{running && progress ? ` (${progress.done} / ${progress.total})` : ''}. See the project job status above.</p>
      <button type="button" onClick={cancel}>Stop calculation</button>
    </div>}
    {error && <p className="rod-panel-warning" role="alert">{error}</p>}
    {result && projectId && <RodResult analysis={result} projectId={projectId} />}
    {!result && hasRetainedRod && projectId && <div className="rod-panel-saved"><p>A rod report is saved for this design revision.</p><ReportLinks projectId={projectId} revisionId={analysis?.revision_id} /></div>}
  </section>
}
