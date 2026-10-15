import { useState } from 'react'
import type { BatchPreview, BatchRow, FitPrediction, MaterialBatch, MaterialFit, MaterialProvenance } from '../materialBatches'
import { materialNumber, sourceLabel } from '../materialBatches'

export function BatchRows({ rows }: { rows: BatchRow[] }) {
  const [page, setPage] = useState(0)
  const current = Math.min(page, Math.max(0, Math.ceil(rows.length / 50) - 1))
  return <div>
    <p>{rows.length ? `Rows ${current * 50 + 1}–${Math.min((current + 1) * 50, rows.length)} of ${rows.length}.` : 'No rows.'} Original CSV row order is retained; all rows are available through these pages.</p>
    <div className="material-table-scroll"><table><thead><tr><th>CSV row</th><th>Original fields</th><th>Stretch ratio</th><th>Engineering stress (Pa)</th><th>Mode / specimen</th><th>Use and issues</th></tr></thead><tbody>
      {rows.slice(current * 50, (current + 1) * 50).map((row, index) => <tr key={`${row.row_number}:${index}`}>
        <td>{row.row_number}</td><td><pre>{JSON.stringify(row.original, null, 2)}</pre></td><td>{materialNumber(row.stretch)}</td><td>{materialNumber(row.stress_pa)}</td>
        <td>{row.mode}<br />{row.specimen_id || 'Missing specimen ID'}</td><td>{row.included ? 'Included' : 'Excluded'}{row.exclusion_reason && <p>{row.exclusion_reason}</p>}
          {row.errors.map((error, i) => <p className="material-error" key={i}>{error}</p>)}</td>
      </tr>)}
    </tbody></table></div>
    <button type="button" disabled={current === 0} onClick={() => setPage(current - 1)}>Previous CSV rows</button>
    <button type="button" disabled={(current + 1) * 50 >= rows.length} onClick={() => setPage(current + 1)}>Next CSV rows</button>
  </div>
}

export function BatchPreviewView({ preview }: { preview: BatchPreview }) {
  return <section aria-label="CSV preview"><h4>{preview.valid ? 'CSV ready for review' : 'CSV needs correction'}</h4>
    <p>{preview.included_count} included rows; {preview.excluded_count} excluded rows. Excluded rows are retained in the saved source.</p>
    {preview.errors.map((error, index) => <p role="alert" key={index}>{error}</p>)}
    <p className="material-identity">Source hash: {preview.source_hash}</p>
    <BatchRows key={preview.source_hash} rows={preview.rows} />
  </section>
}

export function BatchDetails({ batch }: { batch: MaterialBatch }) {
  return <section aria-label="Saved batch details"><h4>{batch.name}</h4>
    <p>{sourceLabel(batch.source.provenance)}. Source units: stretch ratio and {batch.source.stress_unit} engineering stress.</p>
    <dl><div><dt>Immutable batch revision</dt><dd className="material-identity">{batch.id}</dd></div>
      <div><dt>Batch family</dt><dd className="material-identity">{batch.batch_id}</dd></div>
      <div><dt>Previous batch revision</dt><dd className="material-identity">{batch.parent_revision_id ?? 'First revision'}</dd></div>
      <div><dt>Saved</dt><dd>{batch.created_at}</dd></div></dl>
    <details><summary>Metadata, original CSV and every saved row</summary>
      <pre>{JSON.stringify(batch.source.metadata, null, 2)}</pre><p>Omitted or null metadata is unknown.</p>
      <pre>{batch.source.csv}</pre><BatchRows key={batch.id} rows={batch.rows} />
    </details>
  </section>
}

export function PredictionCurve({ predictions, mode, provenance, evaluation = false }: { predictions: FitPrediction[]; mode: string; provenance: MaterialProvenance; evaluation?: boolean }) {
  const points = predictions.filter(row => row.mode === mode)
  const valid = points.filter(row => Number.isFinite(row.stretch) && Number.isFinite(row.measured_pa))
  if (!valid.length) return <p>{mode}: no plottable supplied data.</p>
  const xs = valid.map(row => row.stretch), ys = valid.flatMap(row => [row.measured_pa, ...(typeof row.predicted_pa === 'number' && Number.isFinite(row.predicted_pa) ? [row.predicted_pa] : [])])
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(0, ...ys), y1 = Math.max(0, ...ys)
  // Finite imported observations may span nearly the entire numeric range.
  // Normalize before subtracting so a signed range cannot overflow its span.
  const xScale = Math.max(Math.abs(x0), Math.abs(x1)) || 1, yScale = Math.max(Math.abs(y0), Math.abs(y1)) || 1
  const px = (value: number) => 48 + (value / xScale - x0 / xScale) / ((x1 / xScale - x0 / xScale) || 1) * 284
  const py = (value: number) => 170 - (value / yScale - y0 / yScale) / ((y1 / yScale - y0 / yScale) || 1) * 140
  const curve = [...valid].filter(row => typeof row.predicted_pa === 'number' && Number.isFinite(row.predicted_pa)).sort((a, b) => a.stretch - b.stretch)
  return <figure><figcaption>{mode}: {sourceLabel(provenance)} (dots), {evaluation ? 'unchanged-fit prediction' : 'fitted engineering stress'} (line)</figcaption>
    <svg viewBox="0 0 360 220" role="img" aria-label={`${mode} supplied and ${evaluation ? 'unchanged-fit predicted' : 'fitted'} stress in Pa versus stretch ratio, shared linear axes`}>
      <line x1="48" x2="332" y1={py(0)} y2={py(0)} stroke="#8291a6" /><line x1="48" x2="48" y1="30" y2="170" stroke="#8291a6" />
      <polyline points={curve.map(row => `${px(row.stretch)},${py(row.predicted_pa!)}`).join(' ')} fill="none" stroke="#f5b45b" strokeWidth="2" />
      {valid.map((row, index) => <circle key={index} cx={px(row.stretch)} cy={py(row.measured_pa)} r="3" fill="#6cc8ef"><title>{`CSV row ${row.row_number}, specimen ${row.specimen_id}: ${row.measured_pa} Pa at ${row.stretch}`}</title></circle>)}
      <text x="48" y="190">{materialNumber(x0)}</text><text x="332" y="190" textAnchor="end">{materialNumber(x1)}</text>
      <text x="190" y="212" textAnchor="middle">Stretch ratio</text><text x="48" y="16">{materialNumber(y1)} Pa</text>
      <text x="48" y="166">{materialNumber(y0)} Pa</text>
    </svg>
    <p>{evaluation ? 'Included finite observations are plotted, including observations with failed predictions. Excluded rows remain in the table. The line joins only computed predictions at supplied stretches; gaps and extrapolation are not validated.' : 'Every included row is plotted on shared linear axes. Lines join predictions at supplied stretches; they are not a validation outside the supplied range.'}</p>
  </figure>
}

export function FitDetails({ fit, batch }: { fit: MaterialFit; batch: MaterialBatch | null }) {
  const verified = fit.origin === 'local' && fit.diagnostics.numerical_checks_passed === true
  return <section aria-label="Fit report"><h4>{fit.name}</h4>
    <p className="material-warning"><strong>{fit.diagnostics.failure_reason ? 'Fit failed' : verified ? 'Curve-fit numerical checks passed' : 'Curve-fit numerical qualification unverified'}.</strong> Physical validation: unknown. Held-out validation: not performed at fit creation. Later evaluations are separate records and do not alter this fit’s qualification.</p>
    {fit.origin === 'imported' && <p className="material-warning">Imported fit: a valid content hash checks integrity only. Refit its source batch locally to regenerate numerical diagnostics. Marking it reviewed does not verify it.</p>}
    {fit.diagnostics.failure_reason && <p role="alert">{fit.diagnostics.failure_reason}</p>}
    <dl><div><dt>Immutable fit ID</dt><dd className="material-identity">{fit.id}</dd></div>
      <div><dt>Source batch revision</dt><dd className="material-identity">{fit.batch_revision_id}</dd></div>
      <div><dt>Dataset hash</dt><dd className="material-identity">{fit.dataset_hash}</dd></div>
      <div><dt>Model / software</dt><dd>{fit.options.model} / {fit.software_version}</dd></div>
      <div><dt>Residual (Pa)</dt><dd>{materialNumber(fit.diagnostics.residual_pa)}</dd></div>
      <div><dt>Relative residual</dt><dd>{materialNumber(fit.diagnostics.relative_residual)}</dd></div>
      <div><dt>Young’s modulus (Pa)</dt><dd>{materialNumber(fit.youngs_modulus_pa)}</dd></div>
      <div><dt>Supplied Poisson ratio / density</dt><dd>{materialNumber(fit.options.nu)} / {materialNumber(fit.options.rho_kg_m3)} kg/m³</dd></div>
      <div><dt>Start agreement</dt><dd>{materialNumber(fit.diagnostics.start_agreement)}</dd></div>
    </dl>
    <p>Coverage is limited to these included modes and stretch ratios. This does not establish validity at other strains, loading rates, temperatures, or test modes.</p>
    <ul>{fit.modes.map(mode => <li key={mode}>{mode}: {fit.stretch_ranges[mode]?.map(materialNumber).join('–') ?? 'Unknown range'}; {fit.predictions.filter(row => row.mode === mode).length} included rows</li>)}</ul>
    <div className="material-curves">{fit.modes.map(mode => <PredictionCurve key={mode} predictions={fit.predictions} mode={mode} provenance={batch?.source.provenance ?? 'unknown'} />)}</div>
    <details><summary>Coefficients, uncertainty and fitting options</summary>
      <p>Coefficient uncertainty is a conditional local covariance estimate for this model and supplied rows. It is not a batch distribution, measurement error budget, or physical validation. Poor coefficient identifiability can remain despite a close curve fit.</p>
      <table><thead><tr><th>Coefficient</th><th>Value</th><th>Conditional uncertainty</th><th>Well determined</th></tr></thead><tbody>
        {Object.entries(fit.coefficients).map(([key, value]) => <tr key={key}><td>{key}</td><td>{materialNumber(value)}</td><td>{materialNumber(fit.diagnostics.uncertainty[key])}</td><td>{fit.diagnostics.well_determined[key] === true ? 'Yes (conditional)' : 'No / unknown'}</td></tr>)}
      </tbody></table>
      <p>Degenerate terms: {JSON.stringify(fit.diagnostics.degenerate_terms)}. Parameter bounds reached: {JSON.stringify(fit.diagnostics.at_bounds)}. Redundant terms: {JSON.stringify(fit.diagnostics.redundant_terms)}.</p>
      <pre>{JSON.stringify(fit.options, null, 2)}</pre>
    </details>
    {fit.notes.length > 0 && <ul>{fit.notes.map((note, index) => <li key={index}>{note}</li>)}</ul>}
    <details><summary>Every fitted row and residual (Pa)</summary><p>Original row and specimen IDs identify each included observation; no held-out rows are implied.</p>
      <div className="material-table-scroll"><table><thead><tr><th>Row</th><th>Mode</th><th>Specimen</th><th>Stretch</th><th>Supplied Pa</th><th>Predicted Pa</th><th>Residual Pa</th></tr></thead><tbody>
        {fit.predictions.map((row, index) => <tr key={index}><td>{row.row_number}</td><td>{row.mode}</td><td>{row.specimen_id}</td><td>{materialNumber(row.stretch)}</td><td>{materialNumber(row.measured_pa)}</td><td>{materialNumber(row.predicted_pa)}</td><td>{materialNumber(row.residual_pa)}</td></tr>)}
      </tbody></table></div>
    </details>
  </section>
}
