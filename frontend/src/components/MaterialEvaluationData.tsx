import { useState } from 'react'
import { materialNumber, sourceLabel, type EvaluationStatistics, type MaterialEvaluation, type MaterialFit } from '../materialBatches'
import { PredictionCurve } from './MaterialBatchData'

function Statistics({ value }: { value: EvaluationStatistics }) {
  return <dl><div><dt>Computed observations</dt><dd>{value.count}</dd></div>
    <div><dt>RMSE (Pa)</dt><dd>{materialNumber(value.rmse_pa)}</dd></div>
    <div><dt>Mean absolute error (Pa)</dt><dd>{materialNumber(value.mae_pa)}</dd></div>
    <div><dt>Signed mean error (Pa)</dt><dd>{materialNumber(value.bias_pa)}</dd></div>
    <div><dt>Largest absolute error (Pa)</dt><dd>{materialNumber(value.max_abs_error_pa)}</dd></div>
    <div><dt>Supplied stress RMS (Pa)</dt><dd>{materialNumber(value.measured_rms_pa)}</dd></div>
    <div><dt>Relative RMSE</dt><dd>{materialNumber(value.relative_rmse)}{value.relative_rmse_reason && <> — {value.relative_rmse_reason}</>}</dd></div>
  </dl>
}

export default function MaterialEvaluationData({ evaluation: value, fit }: { evaluation: MaterialEvaluation; fit: MaterialFit }) {
  const [page, setPage] = useState(0)
  const current = Math.min(page, Math.max(0, Math.ceil(value.rows.length / 50) - 1))
  const overlap = value.overlap
  const predictions = value.rows.filter(row => row.included && typeof row.stretch === 'number' && typeof row.measured_pa === 'number').map(row => ({
    row_number: row.row_number, mode: row.mode, specimen_id: row.specimen_id, stretch: row.stretch!, measured_pa: row.measured_pa!,
    predicted_pa: row.prediction_status === 'computed' ? row.predicted_pa : null, residual_pa: row.residual_pa,
  }))
  return <section aria-label="Frozen-fit evaluation report"><h4>{value.name}</h4>
    <p className="material-warning"><strong>Predictions with unchanged coefficients.</strong> Experimental independence: unknown. Physical validation: unknown. Small errors do not establish either, and this evaluation does not change fit qualification, review acknowledgement or comparison eligibility.</p>
    {value.origin === 'imported' && <p className="material-warning">Imported evaluation: hashes check integrity and record consistency only. Imported results do not establish a verified experiment or numerical qualification.</p>}
    <p>Training source: {sourceLabel(value.training_provenance)}. Evaluation source: {sourceLabel(value.evaluation_provenance)}.</p>
    <dl><div><dt>Immutable evaluation ID</dt><dd className="material-identity">{value.id}</dd></div>
      <div><dt>Frozen fit ID</dt><dd className="material-identity">{value.fit_id}</dd></div>
      <div><dt>Training batch revision</dt><dd className="material-identity">{value.training_batch_revision_id}</dd></div>
      <div><dt>Evaluation batch revision</dt><dd className="material-identity">{value.evaluation_batch_revision_id}</dd></div>
      <div><dt>Model / software / origin</dt><dd>{value.model} / {value.software_version} / {value.origin}</dd></div>
      <div><dt>Saved</dt><dd>{value.created_at}</dd></div></dl>
    <p>{value.counts.total} rows: {value.counts.included} included; {value.counts.excluded} excluded; {value.counts.predicted} predictions computed; {value.counts.failed} included predictions unavailable.</p>
    {value.counts.failed > 0 && <p className="material-warning">Error statistics cover only the computed subset. Failed predictions are not zero errors; their reasons remain in the row table.</p>}
    <p>{value.counts.outside_training_range} included rows outside their training mode’s stretch range; {value.counts.unseen_mode} included rows in previously unseen modes. These are extrapolation warnings, not validity assessments.</p>
    <section aria-label="Dataset overlap evidence"><h5>Known overlap evidence</h5>
      <p>Same batch revision: {overlap.same_batch_revision ? 'Yes — training-data replay' : 'No'}. Same source hash: {overlap.same_source_hash ? 'Yes' : 'No'}.</p>
      <p>{overlap.matching_included_rows} evaluation rows match an included training (mode, stretch, stress) tuple. Matching values do not prove the same experiment was reused.</p>
      <p>Shared specimen identifiers: {overlap.shared_specimen_ids.length ? overlap.shared_specimen_ids.join(', ') : 'None recorded'}.</p>
      <p>Different IDs, hashes or specimen labels do not prove independent experiments. A replay or overlapping dataset must not be described as an independent held-out test.</p>
    </section>
    <section aria-label="Overall evaluation errors"><h5>Computed-subset errors</h5><Statistics value={value.statistics} />
      <p>Signed errors are predicted minus supplied engineering stress. Relative RMSE is RMSE divided by supplied-stress RMS over the same computed rows; it is unknown when that denominator is zero. No automatic pass threshold is applied.</p>
    </section>
    {Object.entries(value.per_mode).map(([mode, statistics]) => {
      const rows = value.rows.filter(row => row.mode === mode)
      const stretches = rows.filter(row => row.included && typeof row.stretch === 'number' && Number.isFinite(row.stretch)).map(row => row.stretch!)
      return <section key={mode} aria-label={`${mode} evaluation errors`}><h5>{mode}</h5>
        <p>Training stretch range: {fit.stretch_ranges[mode]?.map(materialNumber).join('–') ?? 'No training observations in this mode'}. Evaluation stretch range: {stretches.length ? `${materialNumber(Math.min(...stretches))}–${materialNumber(Math.max(...stretches))}` : 'No included finite stretches'}.</p>
        <p>{rows.filter(row => row.included).length} included; {rows.filter(row => !row.included).length} excluded; {rows.filter(row => row.training_coverage === 'outside_range').length} outside the training stretch range; {rows.filter(row => row.training_coverage === 'unseen_mode').length} in an unseen mode.</p>
        <Statistics value={statistics} />
        <div className="material-curves"><PredictionCurve predictions={predictions} mode={mode} provenance={value.evaluation_provenance} evaluation /></div>
      </section>
    })}
    <details><summary>Frozen coefficients and identity hashes</summary><pre>{JSON.stringify(value.coefficients, null, 2)}</pre>
      <dl>{[['Fit content hash', value.fit_content_hash], ['Original source fit hash', value.source_fit_content_hash], ['Training dataset hash', value.training_dataset_hash], ['Evaluation dataset hash', value.evaluation_dataset_hash], ['Evaluation content hash', value.content_hash]].map(([label, hash]) => <div key={label}><dt>{label}</dt><dd className="material-identity">{hash}</dd></div>)}</dl>
    </details>
    {value.notes.length > 0 && <ul>{value.notes.map((note, index) => <li key={index}>{note}</li>)}</ul>}
    <details><summary>Every evaluation row and signed residual</summary>
      <p>Original CSV order, row numbers and exclusions are retained. Rows {value.rows.length ? current * 50 + 1 : 0}–{Math.min((current + 1) * 50, value.rows.length)} of {value.rows.length}; all rows are accessible below and in the JSON download.</p>
      <div className="material-table-scroll"><table><thead><tr><th>CSV row / specimen</th><th>Mode / stretch</th><th>Included / exclusion</th><th>Supplied Pa</th><th>Predicted Pa</th><th>Signed error Pa</th><th>Training coverage / prediction</th></tr></thead><tbody>
        {value.rows.slice(current * 50, (current + 1) * 50).map((row, index) => <tr key={`${row.row_number}:${index}`}>
          <td>{row.row_number}<br />{row.specimen_id}</td><td>{row.mode}<br />{materialNumber(row.stretch)}</td><td>{row.included ? 'Included' : 'Excluded'}{row.exclusion_reason && <p>{row.exclusion_reason}</p>}</td>
          <td>{materialNumber(row.measured_pa)}</td><td>{materialNumber(row.predicted_pa)}</td><td>{materialNumber(row.residual_pa)}</td>
          <td>{({ in_range: 'Within training stretch range', outside_range: 'Outside training stretch range', unseen_mode: 'Previously unseen mode', excluded: 'Excluded' })[row.training_coverage]}<br />{row.prediction_status.replaceAll('_', ' ')}{row.failure_reason && <p className="material-warning">{row.failure_reason}</p>}</td>
        </tr>)}
      </tbody></table></div>
      <button type="button" disabled={current === 0} onClick={() => setPage(current - 1)}>Previous evaluation rows</button>
      <button type="button" disabled={(current + 1) * 50 >= value.rows.length} onClick={() => setPage(current + 1)}>Next evaluation rows</button>
    </details>
  </section>
}
