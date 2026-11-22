import { useEffect, useRef, useState } from 'react'
import { listMaterials } from '../api'
import { projectBusy, useDocStore, type HttpJob } from '../store'
import type { MaterialPreset } from '../types'
import { evaluateMaterialFit, fitMaterialBatch, fitOptions, materialBundleUrl, materialPath, materialRequest, metadataLabels, materialNumber,
  type BatchInput, type BatchPreview, type BundlePreview, type FitOptions, type MaterialBatch, type MaterialCatalog, type MaterialEvaluation, type MaterialFit, type MaterialProvenance, type StressUnit } from '../materialBatches'
import { BatchDetails, BatchPreviewView, FitDetails } from './MaterialBatchData'
import MaterialEvaluationData from './MaterialEvaluationData'

interface Context { projectId: string; revisionId: string | null; epoch: number; notice: string | null }
interface CsvDraft { name: string; csv: string; unit: string; provenance: MaterialProvenance; metadata: Record<string, string>; parent: string | null }
const blankDraft = (): CsvDraft => ({ name: '', csv: '', unit: '', provenance: 'unknown', metadata: {}, parent: null })
const fitDefaults: Record<keyof FitOptions, string> = { model: 'yeoh', ogden_terms: '2', starts: '24', seed: '0', nu: '', rho_kg_m3: '' }
const message = (error: unknown) => error instanceof Error ? error.message : String(error)

export default function MaterialBatchPanel() {
  const state = useDocStore(state => state)
  const { projectId, revisionId, documentEpoch: epoch, materialCatalogRevisionId: notice, status, pendingEdits } = state
  const [catalog, setCatalog] = useState<{ context: Context; value: MaterialCatalog } | null>(null)
  const [refresh, setRefresh] = useState(0)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [success, setSuccess] = useState<string | null>(null)
  const [operation, setOperation] = useState<string | null>(null)
  const [draft, setDraft] = useState<CsvDraft>(blankDraft)
  const [preview, setPreview] = useState<{ context: Context; catalog: string; version: number; input: BatchInput; value: BatchPreview } | null>(null)
  const [batchId, setBatchId] = useState('')
  const [batch, setBatch] = useState<{ context: Context; value: MaterialBatch } | null>(null)
  const [fitId, setFitId] = useState('')
  const [fit, setFit] = useState<{ context: Context; value: MaterialFit; batch: MaterialBatch } | null>(null)
  const [fitName, setFitName] = useState('')
  const [options, setOptions] = useState(fitDefaults)
  const [bundleText, setBundleText] = useState('')
  const [bundlePreview, setBundlePreview] = useState<{ context: Context; catalog: string; version: number; bundle: unknown; value: BundlePreview } | null>(null)
  const [presets, setPresets] = useState<MaterialPreset[]>([])
  const [preset, setPreset] = useState('')
  const [comparisonFit, setComparisonFit] = useState('')
  const [evaluationBatchId, setEvaluationBatchId] = useState('')
  const [evaluationName, setEvaluationName] = useState('')
  const [evaluationId, setEvaluationId] = useState('')
  const [evaluation, setEvaluation] = useState<{ context: Context; value: MaterialEvaluation; fit: MaterialFit } | null>(null)
  const alive = useRef(true)
  const requests = useRef({ list: 0, batch: 0, fit: 0, csv: 0, bundle: 0, evaluation: 0 })
  const action = useRef<symbol | null>(null)
  const activeFit = useRef<HttpJob | null>(null)
  const acceptedCatalog = useRef<string | null>(null)

  const context = (): Context | null => projectId ? { projectId, revisionId, epoch, notice } : null
  const current = (captured: Context) => {
    const latest = useDocStore.getState()
    return alive.current && latest.projectId === captured.projectId && latest.revisionId === captured.revisionId &&
      latest.documentEpoch === captured.epoch && latest.status === 'connected' && latest.pendingEdits === 0
  }
  const matching = (captured: Context) => captured.projectId === projectId && captured.revisionId === revisionId && captured.epoch === epoch && status === 'connected' && pendingEdits === 0
  const catalogValue = catalog && matching(catalog.context) && catalog.context.notice === notice ? catalog.value : null
  const selectedBatch = batch && matching(batch.context) && batch.value.id === batchId ? batch.value : null
  const selectedFit = fit && matching(fit.context) && fit.value.id === fitId ? fit : null
  const selectedEvaluation = evaluation && matching(evaluation.context) && evaluation.value.id === evaluationId ? evaluation : null
  const evaluationBatch = catalogValue?.batches.find(item => item.id === evaluationBatchId)
  const disabled = status !== 'connected' || !projectId || !revisionId || pendingEdits > 0 || projectBusy(state) || !!operation
  const catalogCurrent = (captured: Context, expected: string) => current(captured) &&
    useDocStore.getState().materialCatalogRevisionId === captured.notice && acceptedCatalog.current === expected
  const canWrite = (captured: Context, expected: string) => catalogCurrent(captured, expected) && !projectBusy(useDocStore.getState()) && !action.current
  const begin = (label: string) => { const token = Symbol(label); action.current = token; setOperation(label); setError(null); setSuccess(null); return token }
  const finish = (token: symbol) => { if (action.current === token) { action.current = null; if (alive.current) setOperation(null) } }
  const acceptCatalog = (captured: Context, value: MaterialCatalog, publication = false) => {
    if (!current(captured)) return false
    const latest = useDocStore.getState().materialCatalogRevisionId
    // Notifications have no monotonic sequence and can arrive out of order.
    // Treat them as invalidation tokens; only a completed GET supplies the CAS
    // identity. Our publication can also match its own already-arrived notice.
    if (latest !== captured.notice && !(publication && latest === value.catalog_revision_id)) return false
    acceptedCatalog.current = value.catalog_revision_id
    setCatalog({ context: { ...captured, notice: latest }, value }); return true
  }

  useEffect(() => {
    alive.current = true
    const counters = requests.current
    const unsubscribe = useDocStore.subscribe((next, previous) => {
      if (next.projectId !== previous.projectId || next.documentEpoch !== previous.documentEpoch || next.revisionId !== previous.revisionId || next.status !== previous.status) {
        activeFit.current?.cancel(); activeFit.current = null
        action.current = null; setOperation(null)
      }
    })
    return () => { alive.current = false; counters.list++; counters.batch++; counters.fit++; counters.csv++; counters.bundle++; counters.evaluation++; unsubscribe(); activeFit.current?.cancel(); activeFit.current = null }
  }, [])
  useEffect(() => {
    let cancelled = false
    listMaterials().then(value => { if (!cancelled) setPresets(value) }).catch(() => { /* Comparison choices can be reloaded with the panel. */ })
    return () => { cancelled = true }
  }, [])
  useEffect(() => {
    const ticket = ++requests.current.list
    const captured = context()
    if (!captured || status !== 'connected' || pendingEdits) return
    setLoading(true)
    materialRequest<MaterialCatalog>(captured.projectId).then(value => {
      if (ticket === requests.current.list && current(captured)) acceptCatalog(captured, value)
    }).catch(caught => { if (ticket === requests.current.list && current(captured)) setError(`Could not load material catalog: ${message(caught)}`) })
      .finally(() => { if (alive.current && ticket === requests.current.list) setLoading(false) })
    // Each response is matched against the live project, connection and input; catalog notices are independent.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, revisionId, epoch, notice, status, pendingEdits, refresh])
  useEffect(() => {
    const ticket = ++requests.current.batch, captured = context()
    if (!captured || !batchId || status !== 'connected' || pendingEdits) return
    materialRequest<MaterialBatch>(captured.projectId, `/batches/${encodeURIComponent(batchId)}`).then(value => {
      if (ticket === requests.current.batch && current(captured) && value.id === batchId) setBatch({ context: captured, value })
    }).catch(caught => { if (ticket === requests.current.batch && current(captured)) setError(message(caught)) })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, revisionId, epoch, status, pendingEdits, batchId])
  useEffect(() => {
    const ticket = ++requests.current.fit, captured = context()
    if (!captured || !fitId || status !== 'connected' || pendingEdits) return
    materialRequest<MaterialFit>(captured.projectId, `/fits/${encodeURIComponent(fitId)}`).then(async value => {
      const source = await materialRequest<MaterialBatch>(captured.projectId, `/batches/${encodeURIComponent(value.batch_revision_id)}`)
      if (ticket === requests.current.fit && current(captured) && value.id === fitId && source.id === value.batch_revision_id) setFit({ context: captured, value, batch: source })
    }).catch(caught => { if (ticket === requests.current.fit && current(captured)) setError(message(caught)) })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, revisionId, epoch, status, pendingEdits, fitId])
  useEffect(() => {
    const ticket = ++requests.current.evaluation, captured = context()
    if (!captured || !evaluationId || status !== 'connected' || pendingEdits) return
    materialRequest<MaterialEvaluation>(captured.projectId, `/evaluations/${encodeURIComponent(evaluationId)}`).then(async value => {
      const frozen = await materialRequest<MaterialFit>(captured.projectId, `/fits/${encodeURIComponent(value.fit_id)}`)
      if (frozen.id !== value.fit_id || frozen.content_hash !== value.fit_content_hash) throw new Error('The evaluation and frozen fit identities do not match. Refresh the catalog before reopening this record.')
      if (ticket === requests.current.evaluation && current(captured) && value.id === evaluationId) setEvaluation({ context: captured, value, fit: frozen })
    }).catch(caught => { if (ticket === requests.current.evaluation && current(captured)) setError(message(caught)) })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, revisionId, epoch, status, pendingEdits, evaluationId])

  const edit = (patch: Partial<CsvDraft>) => { requests.current.csv++; setDraft({ ...draft, ...patch }); setPreview(null); setError(null); setSuccess(null) }
  const editBundle = (text: string) => { requests.current.bundle++; setBundleText(text); setBundlePreview(null); setError(null) }
  const readFile = async (file: File | undefined, kind: 'csv' | 'bundle') => {
    const captured = context(), version = ++requests.current[kind]
    if (!file || !captured) return
    const max = kind === 'csv' ? 262144 : 8 * 1024 * 1024
    if (file.size > max) { setError(`The ${kind} file exceeds the ${kind === 'csv' ? '256 KiB' : '8 MiB'} import limit.`); return }
    try {
      const value = await file.text()
      if (!current(captured) || requests.current[kind] !== version) return
      requests.current[kind]++
      if (kind === 'csv') { setDraft(previous => ({ ...previous, csv: value })); setPreview(null) }
      else { setBundleText(value); setBundlePreview(null) }
      setError(null)
    } catch (caught) { if (current(captured) && requests.current[kind] === version) setError(message(caught)) }
  }
  const input = (): BatchInput => {
    if (!draft.name.trim()) throw new Error('Give this batch a name.')
    if (!['Pa', 'kPa', 'MPa'].includes(draft.unit)) throw new Error('Choose the engineering-stress unit used in the CSV.')
    if (!draft.csv.trim()) throw new Error('Choose a CSV file or paste its rows.')
    if (new TextEncoder().encode(draft.csv).length > 262144) throw new Error('CSV exceeds the 256 KiB import limit.')
    const temperature = draft.metadata.temperature_c?.trim() ?? ''
    if (temperature && !Number.isFinite(Number(temperature))) throw new Error('Temperature must be finite or left unknown.')
    return { name: draft.name.trim(), csv: draft.csv, stress_unit: draft.unit as StressUnit, stretch_unit: 'ratio', provenance: draft.provenance,
      parent_revision_id: draft.parent, metadata: { ...Object.fromEntries(Object.keys(metadataLabels).map(key => [key, draft.metadata[key]?.trim() || null])), temperature_c: temperature ? Number(temperature) : null } }
  }
  const previewCsv = async () => {
    const captured = context(), expected = catalogValue?.catalog_revision_id, version = requests.current.csv
    if (disabled || !captured || !expected || !canWrite(captured, expected)) return
    const token = begin('Previewing CSV')
    try {
      const payload = input(), value = await materialRequest<BatchPreview>(captured.projectId, '/preview', payload)
      if (catalogCurrent(captured, expected) && version === requests.current.csv) setPreview({ context: captured, catalog: expected, version, input: payload, value })
    } catch (caught) { if (current(captured)) setError(message(caught)) } finally { finish(token) }
  }
  const previewCurrent = !!preview && matching(preview.context) && preview.context.notice === notice && preview.catalog === catalogValue?.catalog_revision_id && preview.version === requests.current.csv
  const saveBatch = async () => {
    if (disabled || !preview || !previewCurrent || preview.version !== requests.current.csv || !preview.value.valid || !canWrite(preview.context, preview.catalog)) return
    const token = begin('Saving batch revision')
    try {
      const value = await materialRequest<{ catalog_revision_id: string; batch: MaterialBatch }>(preview.context.projectId, '/batches', { ...preview.input, expected_catalog_revision_id: preview.catalog })
      if (current(preview.context)) {
        setRefresh(value => value + 1); setPreview(null)
        setBatchId(value.batch.id); setBatch({ context: preview.context, value: value.batch })
        setSuccess('Immutable batch revision saved. Select it below to fit its included rows.'); setDraft(blankDraft())
      }
    } catch (caught) { if (current(preview.context)) setError(message(caught)) } finally { finish(token) }
  }
  const startRevision = () => {
    if (disabled || !selectedBatch || !batch || !current(batch.context)) return
    requests.current.csv++
    setDraft({ name: selectedBatch.name, csv: selectedBatch.source.csv, unit: selectedBatch.source.stress_unit, provenance: selectedBatch.source.provenance,
      parent: selectedBatch.id, metadata: Object.fromEntries(Object.entries(selectedBatch.source.metadata).map(([key, value]) => [key, value === null ? '' : String(value)])) })
    setPreview(null); setSuccess('A new revision draft is ready in step 1. Edit and preview it before saving. The original revision is unchanged.'); setError(null)
  }
  let parsedOptions: FitOptions | null = null, optionIssue: string | null = null
  try { parsedOptions = fitOptions(options) } catch (caught) { optionIssue = message(caught) }
  const runFit = async () => {
    const captured = context(), expected = catalogValue?.catalog_revision_id
    if (disabled || !captured || !expected || !selectedBatch || !fitName.trim() || !parsedOptions || !canWrite(captured, expected)) return
    const source = selectedBatch.id, token = begin('Fitting material curve')
    let job: HttpJob | null = null
    try {
      job = useDocStore.getState().beginHttpJob('material_fit'); activeFit.current = job
      const result = await fitMaterialBatch(job, { batch_revision_id: source, name: fitName.trim(), options: parsedOptions, expected_catalog_revision_id: expected })
      if (current(captured) && job.isCurrent() && result.fit.batch_revision_id === source) {
        setRefresh(value => value + 1); setFitId(result.fit.id); setFit({ context: captured, value: result.fit, batch: selectedBatch })
        setSuccess('Fit record saved. Review its diagnostics and limits below; saving a fit does not validate the material.')
      }
    } catch (caught) { if (current(captured)) setError(message(caught)) }
    finally { if (activeFit.current === job) activeFit.current = null; job?.finish(); finish(token) }
  }
  const markReviewed = async () => {
    const captured = context(), expected = catalogValue?.catalog_revision_id
    if (disabled || !captured || !expected || !selectedFit || !canWrite(captured, expected)) return
    const token = begin('Recording review')
    try {
      const value = await materialRequest<MaterialCatalog>(captured.projectId, `/fits/${encodeURIComponent(selectedFit.value.id)}/review`, { expected_catalog_revision_id: expected })
      if (current(captured)) { acceptCatalog(captured, value, true); setSuccess('Review acknowledged. Numerical and physical validation statuses are unchanged.'); setRefresh(value => value + 1) }
    } catch (caught) { if (current(captured)) setError(message(caught)) } finally { finish(token) }
  }
  const runEvaluation = async () => {
    const captured = context(), expected = catalogValue?.catalog_revision_id
    if (disabled || !captured || !expected || !selectedFit || !evaluationBatch || !evaluationName.trim() || !canWrite(captured, expected)) return
    const frozenFit = selectedFit.value, target = evaluationBatch.id, token = begin('Evaluating unchanged fit')
    let job: HttpJob | null = null
    try {
      job = useDocStore.getState().beginHttpJob('material_evaluation'); activeFit.current = job
      const result = await evaluateMaterialFit(job, { name: evaluationName.trim(), fit_id: frozenFit.id, evaluation_batch_revision_id: target, expected_catalog_revision_id: expected })
      if (current(captured) && job.isCurrent() && result.evaluation.fit_id === frozenFit.id && result.evaluation.evaluation_batch_revision_id === target && result.evaluation.fit_content_hash === frozenFit.content_hash) {
        setRefresh(value => value + 1); setEvaluationId(result.evaluation.id); setEvaluation({ context: captured, value: result.evaluation, fit: frozenFit })
        setSuccess('Immutable evaluation saved with unchanged coefficients. Fit qualification and comparison eligibility are unchanged; independence and physical validation remain unknown.')
      }
    } catch (caught) { if (current(captured)) setError(message(caught)) }
    finally { if (activeFit.current === job) activeFit.current = null; job?.finish(); finish(token) }
  }
  const checkBundle = async () => {
    const captured = context(), expected = catalogValue?.catalog_revision_id, version = requests.current.bundle
    if (disabled || !captured || !expected || !canWrite(captured, expected)) return
    const token = begin('Previewing bundle')
    try {
      if (new TextEncoder().encode(bundleText).length > 8 * 1024 * 1024) throw new Error('Bundle exceeds the 8 MiB import limit.')
      const parsed: unknown = JSON.parse(bundleText)
      const value = await materialRequest<BundlePreview>(captured.projectId, '/bundle/preview', { bundle: parsed })
      if (catalogCurrent(captured, expected) && version === requests.current.bundle) setBundlePreview({ context: captured, catalog: expected, version, bundle: parsed, value })
    } catch (caught) { if (current(captured)) setError(message(caught)) } finally { finish(token) }
  }
  const bundleCurrent = !!bundlePreview && matching(bundlePreview.context) && bundlePreview.context.notice === notice && bundlePreview.catalog === catalogValue?.catalog_revision_id && bundlePreview.version === requests.current.bundle
  const importBundle = async () => {
    if (disabled || !bundlePreview || !bundleCurrent || bundlePreview.version !== requests.current.bundle || !bundlePreview.value.valid || !canWrite(bundlePreview.context, bundlePreview.catalog)) return
    const token = begin('Importing material bundle')
    try {
      const value = await materialRequest<MaterialCatalog>(bundlePreview.context.projectId, '/bundle/import', { bundle: bundlePreview.bundle, expected_catalog_revision_id: bundlePreview.catalog })
      if (current(bundlePreview.context)) { acceptCatalog(bundlePreview.context, value, true); setBundleText(''); setBundlePreview(null); setSuccess('Bundle imported. Imported fit diagnostics remain unverified; refit locally for numerical checks.'); setRefresh(value => value + 1) }
    } catch (caught) { if (current(bundlePreview.context)) setError(message(caught)) } finally { finish(token) }
  }
  const compare = () => {
    const captured = context(), expected = catalogValue?.catalog_revision_id
    const selected = catalogValue?.fits.find(item => item.id === comparisonFit)
    if (disabled || !captured || !expected || !canWrite(captured, expected) || !selected?.comparison_available ||
      !catalogValue?.reviewed_fit_ids.includes(selected.id) || !presets.some(item => item.key === preset)) return
    useDocStore.getState().runMaterialTable([selected.comparison_key, preset])
  }
  const comparison = state.analysis?.kind === 'material_table' ? state.analysis : null
  const comparisonReport = (format: 'html' | 'md') => `/export/${encodeURIComponent(projectId!)}/report.${format}?${new URLSearchParams({ kind: 'material_table', expected_revision_id: comparison?.revision_id ?? '' })}`
  const csvStale = !!preview && !previewCurrent
  return <details className="material-batches revision-history">
    <summary><svg className="record-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.25" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M9 3h6M10 3v6L4 19q-1 2 2 2h12q3 0 2-2L14 9V3M7 15h10" /></svg><span>Material batches and curve fits<small>Specimens, measurements &amp; fitted properties</small></span></summary>
    <p>Import your test rows, review the units, save an immutable batch revision, then fit and review a material law. No measurements are provided automatically.</p>
    <p>Material data is saved with this project, separately from design Undo, checkpoints and variants. Importing or reviewing it does not change the part or assign a material.</p>
    <p className="material-identity">Catalog revision: {catalogValue?.catalog_revision_id ?? (loading ? 'Loading…' : 'Unavailable — refresh to load')}</p>
    <button type="button" disabled={status !== 'connected' || !!operation} onClick={() => { setError(null); setRefresh(value => value + 1) }}>Refresh material catalog</button>
    {status !== 'connected' && <p role="status">Connect to a project to import, fit or review material data.</p>}
    {operation && <p role="status">{operation}…</p>}{error && <p className="material-error" role="alert">{error}</p>}{success && <p role="status">{success}</p>}
    <section><h3>1. Import and review CSV</h3>
      <p>Stretch must be a ratio L/L₀ = 1 + engineering strain (10% strain is 1.1). Stress must be engineering stress, force divided by the original cross-sectional area. Choose its unit explicitly.</p>
      <p>Required column headers: <code>stretch,stress,mode,specimen_id</code>. Modes: uniaxial, equibiaxial, planar. Optional columns: <code>included,exclusion_reason</code>; use true/false for inclusion and give a reason when excluding a row.</p>
      <fieldset disabled={!!operation}><label><span>Batch name</span><input aria-label="Batch name" value={draft.name} onChange={event => edit({ name: event.target.value })} /></label>
        <label><span>Engineering-stress unit in CSV</span><select aria-label="CSV stress unit" value={draft.unit} onChange={event => edit({ unit: event.target.value })}>
          <option value="">Choose source unit</option>{['Pa', 'kPa', 'MPa'].map(unit => <option key={unit}>{unit}</option>)}</select></label>
        <label><span>Data source</span><select aria-label="Material data source" value={draft.provenance} onChange={event => edit({ provenance: event.target.value as MaterialProvenance })}>
          <option value="unknown">Unknown</option><option value="measured">Measured (user declared)</option><option value="synthetic">Synthetic</option><option value="literature">Literature</option></select></label>
        <label><span>CSV file</span><input aria-label="Material CSV file" type="file" accept=".csv,text/csv" onChange={event => void readFile(event.target.files?.[0], 'csv')} /></label>
        <label><span>Or paste CSV</span><textarea aria-label="Material CSV" rows={7} value={draft.csv} placeholder="Column headers and your own test rows" onChange={event => edit({ csv: event.target.value })} /></label>
        <details><summary>Optional test and specimen metadata</summary><p>Leave unknown fields blank. These are supplied descriptions, not verified measurements.</p>
          {Object.entries(metadataLabels).map(([key, label]) => <label key={key}><span>{label}</span><textarea aria-label={label} maxLength={4000} rows={2} value={draft.metadata[key] ?? ''} onChange={event => edit({ metadata: { ...draft.metadata, [key]: event.target.value } })} /></label>)}
          <label><span>Test temperature (°C)</span><input aria-label="Test temperature (°C)" type="number" step="any" value={draft.metadata.temperature_c ?? ''} placeholder="Unknown" onChange={event => edit({ metadata: { ...draft.metadata, temperature_c: event.target.value } })} /></label>
        </details>
      </fieldset>
      {draft.parent && <p className="material-identity">New revision of {draft.parent}. The previous revision will be retained.</p>}
      <button type="button" disabled={!!operation} onClick={() => { requests.current.csv++; setDraft(blankDraft()); setPreview(null) }}>Start a separate batch</button>
      <button type="button" disabled={disabled || !catalogValue} onClick={() => void previewCsv()}>Preview CSV and conversions</button>
      {preview && <BatchPreviewView preview={preview.value} />}
      {csvStale && <p className="material-warning">The catalog, design or connection changed. Your CSV is retained; preview it again before saving.</p>}
      <button type="button" disabled={disabled || !previewCurrent || !preview?.value.valid} onClick={() => void saveBatch()}>Save reviewed batch revision</button>
      <p className="material-small">Operational limits: 256 KiB UTF-8 CSV, 2,048 rows, 128 batch revisions, 128 fits, 128 evaluations and 8 MiB total catalog. Fitting and evaluation accept included stretches from 0.05 to 20 and absolute engineering stress up to 10¹² Pa; intake can preserve other finite rows. Evaluations retain skipped rows and their reasons. These are storage and interactive-work limits, not physical validity limits or accuracy guarantees.</p>
    </section>
    <section><h3>2. Fit a saved batch revision</h3>
      <label><span>Saved batch revision</span><select aria-label="Saved batch revision" value={batchId} disabled={!!operation} onChange={event => setBatchId(event.target.value)}>
        <option value="">Choose a batch revision</option>{catalogValue?.batches.map(item => <option key={item.id} value={item.id}>{item.name} · {item.created_at} · {item.id}</option>)}</select></label>
      {selectedBatch && <><BatchDetails batch={selectedBatch} /><a href={materialPath(projectId!, `/batches/${encodeURIComponent(selectedBatch.id)}`)} download>Download this batch JSON</a>
        <button type="button" disabled={disabled} onClick={startRevision}>Start a new revision from this batch</button></>}
      <fieldset disabled={disabled}><label><span>Fit name</span><input aria-label="Fit name" value={fitName} onChange={event => setFitName(event.target.value)} /></label>
        <label><span>Material law</span><select aria-label="Fit model" value={options.model} onChange={event => setOptions({ ...options, model: event.target.value })}>
          <option value="neo_hookean">Neo-Hookean</option><option value="yeoh">Yeoh</option><option value="ogden">Ogden</option></select></label>
        <details><summary>Fit settings and comparison properties</summary>
          {([['ogden_terms', 'Ogden terms (1–3)'], ['starts', 'Optimization starts (1–24)'], ['seed', 'Random seed'], ['nu', 'Poisson ratio (optional)'], ['rho_kg_m3', 'Density kg/m³ (optional)']] as const).map(([key, label]) =>
            <label key={key}><span>{label}</span><input aria-label={label} type="number" step={key === 'nu' || key === 'rho_kg_m3' ? 'any' : '1'} value={options[key]} placeholder={key === 'nu' || key === 'rho_kg_m3' ? 'Unknown' : undefined} onChange={event => setOptions({ ...options, [key]: event.target.value })} /></label>)}
          <p>Poisson ratio and density are supplied assumptions, not fitted from these stress rows. Leave them unknown if unavailable. Both are required for material comparisons. Ogden terms, starts and seed are retained in the fit record; their use depends on the selected model.</p>
        </details>
      </fieldset>
      {optionIssue && <p role="alert">{optionIssue}</p>}
      <button type="button" disabled={disabled || !catalogValue || !selectedBatch || !fitName.trim() || !!optionIssue} onClick={() => void runFit()}>Fit selected batch revision</button>
    </section>
    <section><h3>3. Review a fit and compare explicitly</h3>
      <label><span>Saved fit</span><select aria-label="Saved material fit" value={fitId} disabled={!!operation} onChange={event => setFitId(event.target.value)}>
        <option value="">Choose a fit</option>{catalogValue?.fits.map(item => <option key={item.id} value={item.id}>{item.name} · {item.origin} · {item.id}</option>)}</select></label>
      {selectedFit && <><FitDetails fit={selectedFit.value} batch={selectedFit.batch} /><a href={materialPath(projectId!, `/fits/${encodeURIComponent(selectedFit.value.id)}`)} download>Download this fit JSON</a>
        <p>Review records only that you have read the source, diagnostics and limitations. It does not validate the curve, coefficients or physical material.</p>
        <button type="button" disabled={disabled || !catalogValue || catalogValue.reviewed_fit_ids.includes(selectedFit.value.id)} onClick={() => void markReviewed()}>
          {catalogValue?.reviewed_fit_ids.includes(selectedFit.value.id) ? 'Review acknowledged (not validation)' : 'Mark reviewed (not validated)'}</button>
      </>}
      <p>Use an explicitly reviewed fit in the existing material comparison. A positive modulus and supplied Poisson ratio and density are required. This does not assign it to the part: MaterialAssign still offers the existing presets.</p>
      <label><span>Reviewed comparison fit</span><select aria-label="Reviewed comparison fit" value={comparisonFit} onChange={event => setComparisonFit(event.target.value)}>
        <option value="">Choose an eligible reviewed fit</option>{catalogValue?.fits.filter(item => item.comparison_available && catalogValue.reviewed_fit_ids.includes(item.id)).map(item => <option key={item.id} value={item.id}>{item.name} · fit:{item.id}</option>)}</select></label>
      <label><span>Reference preset</span><select aria-label="Reference material preset" value={preset} onChange={event => setPreset(event.target.value)}><option value="">Choose a reference</option>{presets.map(item => <option key={item.key} value={item.key}>{item.name}</option>)}</select></label>
      {!presets.length && <p>Reference presets are unavailable. Reopen this project to retry loading them.</p>}
      <button type="button" disabled={disabled || !comparisonFit || !preset || !state.rootId || !state.mesh} onClick={compare}>Compare reviewed fit with reference</button>
      {comparison && <section aria-label="Material comparison result"><h4>Material comparison result</h4>
        <p className="material-identity">Design input revision: {comparison.revision_id ?? 'Unknown'}</p>
        {comparison.quantities?.map((quantity, index) => <p key={index}>{quantity.name}: {materialNumber(quantity.value)} {quantity.unit} — {quantity.trustworthy ? 'Within reported numerical basis' : 'Unverified'}<br />{quantity.basis}</p>)}
        {comparison.notes?.map((note, index) => <p key={index}>{note}</p>)}
        {comparison.revision_id && <p><a href={comparisonReport('html')}>Download comparison HTML report</a> · <a href={comparisonReport('md')}>Download comparison Markdown report</a></p>}
      </section>}
    </section>
    <section><h3>4. Evaluate an unchanged fit against saved data</h3>
      <p>Select a saved fit in step 3, then choose an evaluation dataset here. Coefficients stay frozen: this predicts engineering stress without refitting or running a structural solve. Any saved fit can be evaluated, including imported or unreviewed fits; evaluation does not make a fit eligible for comparison.</p>
      <p className="material-identity">Frozen fit: {selectedFit ? `${selectedFit.value.name} · ${selectedFit.value.id}` : 'Choose a saved fit in step 3.'}</p>
      <fieldset disabled={disabled}>
        <label><span>Evaluation name</span><input aria-label="Evaluation name" value={evaluationName} onChange={event => setEvaluationName(event.target.value)} /></label>
        <label><span>Evaluation batch revision</span><select aria-label="Evaluation batch revision" value={evaluationBatchId} onChange={event => setEvaluationBatchId(event.target.value)}>
          <option value="">Choose a saved dataset</option>{catalogValue?.batches.map(item => <option key={item.id} value={item.id}>{item.name} · {item.created_at} · {item.id}{item.id === selectedFit?.value.batch_revision_id ? ' · training-data replay' : ''}</option>)}</select></label>
      </fieldset>
      {evaluationBatch && selectedFit && <p className="material-warning">{evaluationBatch.id === selectedFit.value.batch_revision_id ? 'This is a replay of the training dataset.' : evaluationBatch.source_hash === selectedFit.batch.source_hash ? 'This dataset has the same source hash as the training data.' : 'A different dataset identity does not establish experimental independence.'} Known specimen and row overlap will be reported. Physical validation remains unknown.</p>}
      <button type="button" disabled={disabled || !catalogValue || !selectedFit || !evaluationBatch || !evaluationName.trim()} onClick={() => void runEvaluation()}>Evaluate frozen fit and save record</button>
      <label><span>Saved evaluation</span><select aria-label="Saved fit evaluation" value={evaluationId} disabled={!!operation} onChange={event => setEvaluationId(event.target.value)}>
        <option value="">Choose an evaluation</option>{catalogValue?.evaluations?.map(item => <option key={item.id} value={item.id}>{item.name} · {item.origin} · {item.id}</option>)}</select></label>
      {selectedEvaluation && <><MaterialEvaluationData key={selectedEvaluation.value.id} evaluation={selectedEvaluation.value} fit={selectedEvaluation.fit} />
        <p><a href={materialPath(projectId!, `/evaluations/${encodeURIComponent(selectedEvaluation.value.id)}`)} download>Download this evaluation JSON</a> · <a href={materialPath(projectId!, `/batches/${encodeURIComponent(selectedEvaluation.value.evaluation_batch_revision_id)}`)} download>Download evaluation source batch JSON</a></p>
      </>}
    </section>
    <details><summary>Transfer material data between projects</summary>
      <p>Export the current catalog with original rows, immutable batch revisions, fit records and saved evaluations. Import previews are explicit; ID or name collisions are refused, so an existing record is never overwritten. To revise an existing batch, use “Start a new revision” above.</p>
      {projectId && catalogValue && <a href={materialBundleUrl(projectId, catalogValue.catalog_revision_id)} download>Download this catalog bundle</a>}
      <label><span>Material bundle JSON file</span><input aria-label="Material bundle file" type="file" accept=".json,application/json" disabled={!!operation} onChange={event => void readFile(event.target.files?.[0], 'bundle')} /></label>
      <label><span>Or paste bundle JSON</span><textarea aria-label="Material bundle JSON" rows={5} value={bundleText} disabled={!!operation} onChange={event => editBundle(event.target.value)} /></label>
      <button type="button" disabled={disabled || !catalogValue || !bundleText.trim()} onClick={() => void checkBundle()}>Preview material bundle</button>
      {bundlePreview && <div><p>{bundlePreview.value.batch_count} batch revisions, {bundlePreview.value.fit_count} fits and {bundlePreview.value.evaluation_count ?? 0} evaluations. {bundlePreview.value.valid ? 'Bundle ready for review.' : 'Bundle cannot be imported.'}</p>
        {[...bundlePreview.value.errors, ...bundlePreview.value.warnings].map((item, index) => <p key={index}>{item}</p>)}
        {!bundleCurrent && <p className="material-warning">The catalog or connection changed. Preview the bundle again before importing.</p>}</div>}
      <p>Hashes check integrity only. Imported fits are numerically unverified and physically unvalidated, including after review acknowledgement; fit locally to regenerate diagnostics. Imported evaluation records preserve their source evidence but do not verify experimental independence or physical validity.</p>
      <button type="button" disabled={disabled || !bundleCurrent || !bundlePreview?.value.valid} onClick={() => void importBundle()}>Import reviewed bundle without overwriting</button>
    </details>
  </details>
}
