import { useEffect, useRef, useState } from 'react'
import { projectBusy, useDocStore } from '../store'
import { buildSwimmerRequest, type SwimmerAnalysisKind, type SwimmerInputs } from '../swimmerAnalysis'
import type { AnalysisMessage, AnalysisQuantity, WaterlineSampling, WaterlineStability } from '../types'
import './swimmerPanel.css'

const CHECKS: Record<SwimmerAnalysisKind, {
  question: string
  title: string
  help: string
  action: string
  next: string
  highlights: { name: string; label: string; help?: string }[]
}> = {
  waterline: {
    question: 'Will it float? · Start here',
    title: 'See where the water reaches',
    help: 'Find how much of your model sits above and below the water, in the position shown.',
    action: 'Check flotation',
    next: 'Want more of the hull above water? Try a larger air pocket or a lighter body, then check again.',
    highlights: [
      { name: 'freeboard', label: 'Signed freeboard estimate', help: 'Sampled top minus the estimated waterline. Zero or negative does not show above-water clearance.' },
      { name: 'draft', label: 'Draft estimate', help: 'Estimated waterline minus the sampled bottom of the body.' },
      { name: 'submerged fraction', label: 'Body under water' },
    ],
  },
  buoyancy: {
    question: 'Will it rise or sink underwater?',
    title: 'Check a fully submerged body',
    help: 'Find the upward or downward force when the whole model is under water.',
    action: 'Check underwater buoyancy',
    next: 'Compare sealed and flooded air pockets to see how a leak would change this result.',
    highlights: [
      { name: 'net downward force', label: 'Net downward force', help: 'Negative means upward. Positive means downward.' },
      { name: 'centre of buoyancy above centre of mass', label: 'Balance when submerged', help: 'Positive separation gives a restoring tendency at small tilt.' },
    ],
  },
  mass_properties: {
    question: 'How heavy is it?',
    title: 'Measure the body',
    help: 'Estimate material volume, mass and the balance point of the shape you have made.',
    action: 'Calculate mass & volume',
    next: 'Use the flotation check next to see where this body would sit in water.',
    highlights: [{ name: 'mass', label: 'Body mass' }, { name: 'volume', label: 'Material volume' }],
  },
  ballast_trim: {
    question: 'How much ballast does it need?',
    title: 'Estimate ballast underwater',
    help: 'Estimate added weight to balance buoyancy and help a fully submerged body stay upright.',
    action: 'Estimate ballast',
    next: 'These are ideal point weights. Add a real ballast feature to the model, then check buoyancy again.',
    highlights: [
      { name: 'ballast for neutral buoyancy', label: 'Weight to balance buoyancy', help: 'Positive means add weight; negative means remove it.' },
      { name: 'ballast to hang upright', label: 'Weight for upright balance' },
    ],
  },
  level_trim: {
    question: 'Can ballast help it sit level?',
    title: 'Reduce the tilt at the surface',
    help: 'For a body that already floats, estimate a ballast position and check how much imbalance remains.',
    action: 'Estimate surface trim',
    next: 'Check the remaining imbalance and placement limits before adding ballast. A level body can still be unstable.',
    highlights: [
      { name: 'levelling ballast', label: 'Suggested ballast' },
      { name: 'horizontal offset after ballast', label: 'Imbalance after ballast', help: 'Distance between the balance points in the horizontal plane.' },
      { name: 'offset remaining', label: 'Imbalance remaining' },
    ],
  },
  cavity_load: {
    question: 'What is the pressure at depth?',
    title: 'Check pressure on air pockets',
    help: 'Find the water pressure acting on closed air pockets at your chosen depth.',
    action: 'Check pressure at depth',
    next: 'This is the pressure load, not a safe operating depth. Wall collapse and survival are not predicted.',
    highlights: [
      { name: 'external head at depth', label: 'Outside pressure on a sealed pocket' },
      { name: 'sealed cavities found', label: 'Closed air pockets found' },
    ],
  },
}

const CHECK_ORDER: SwimmerAnalysisKind[] = ['waterline', 'buoyancy', 'mass_properties', 'ballast_trim', 'level_trim', 'cavity_load']

function isSwimmerKind(kind: string): kind is SwimmerAnalysisKind {
  return Object.prototype.hasOwnProperty.call(CHECKS, kind)
}

const formatNumber = (value: number | null | undefined): string =>
  value != null && Number.isFinite(value) ? new Intl.NumberFormat('en', { maximumSignificantDigits: 5 }).format(value) : 'Unavailable'
const formatRange = (range: [number, number] | null): string =>
  range && range.every(Number.isFinite) ? `${formatNumber(range[0])} to ${formatNumber(range[1])} mm` : 'Unavailable'
const formatSigned = (value: number | null | undefined): string =>
  `${value != null && Number.isFinite(value) && value > 0 ? '+' : ''}${formatNumber(value)}`
const qualifiedGm = (stability?: WaterlineStability): boolean =>
  stability?.magnitudeQualified === true && stability.gmMm != null && Number.isFinite(stability.gmMm)
const gmQualification = (qualified: boolean): string =>
  qualified ? 'Qualified for supported rigid model' : 'Unverified numerical estimate'

/** Keep the server's numerical value. Legacy height ± strings do not provide
 * a total geometry-error bound, so render those explicitly as estimates. */
function ReportValue({ quantity, samplingEstimate = false, stabilityQualified }: {
  quantity: AnalysisQuantity; samplingEstimate?: boolean; stabilityQualified?: boolean
}) {
  const signed = samplingEstimate && quantity.name === 'freeboard' && quantity.value > 0 ? '+' : ''
  if (stabilityQualified !== undefined) return <>
    <span className="swimmer-flow-mark">{gmQualification(stabilityQualified)}</span>
    <span>{formatSigned(quantity.value)} <small>{quantity.unit}</small></span>
  </>
  return <>
    {quantity.mark && !samplingEstimate && <span className="swimmer-flow-mark">{quantity.mark.replaceAll('**', '').trim()}</span>}
    {samplingEstimate && <span className="swimmer-flow-mark">Unverified geometry estimate</span>}
    <span>{samplingEstimate ? `${signed}${formatNumber(quantity.value)}` : quantity.rendered} <small>{quantity.unit}</small></span>
  </>
}

function StabilityEvidence({ stability, legacyGm }: { stability?: WaterlineStability; legacyGm?: AnalysisQuantity }) {
  const gm = stability ? stability.gmMm : legacyGm?.value
  const available = gm != null && Number.isFinite(gm)
  const qualified = qualifiedGm(stability)
  const signLabels = {
    positive: 'Sampled GM readings are positive',
    negative: 'Sampled GM readings are negative',
    mixed_or_zero: 'Sampled GM readings include mixed signs or zero',
    unavailable: 'Sampled-sign consistency is unavailable',
  }
  const terms = stability ? [
    ['Buoyancy coordinate KB', stability.terms.kbMm, 'mm'],
    ['Mass coordinate KG', stability.terms.kgMm, 'mm'],
    ['Waterplane contribution BM', stability.terms.bmMm, 'mm'],
    ['Displaced volume', stability.terms.displacementMm3, 'mm³'],
    ['Waterplane area', stability.terms.waterplaneAreaMm2, 'mm²'],
    ['Smaller principal waterplane moment', stability.terms.iMinMm4, 'mm⁴'],
  ] as const : []
  return <section aria-label="Small-angle stability">
    <h3>Small-angle stability</h3>
    <dl className="swimmer-flow-highlights">
      <div className={qualified ? '' : 'swimmer-flow-unverified'}>
        <dt>Signed metacentric height GM</dt>
        <dd><span>{formatSigned(gm)}{available && <small> mm</small>}</span></dd>
      </div>
    </dl>
    {available && <p className="swimmer-flow-help">{gm > 0
      ? 'Positive GM gives a restoring tendency for a small tilt at an equilibrium attitude in the reported rigid model.'
      : gm < 0
        ? 'Negative GM gives a destabilizing tendency for a small tilt at an equilibrium attitude in the reported rigid model.'
        : 'GM is zero; this estimate does not establish a restoring tendency.'}</p>}
    <dl className="swimmer-flow-measurements">
      <div><dt>Numerical model qualification</dt><dd>{gmQualification(qualified)}</dd></div>
      <div><dt>Sampled-sign consistency</dt><dd>{signLabels[stability?.sampledSign ?? 'unavailable']}
        <p>Agreement of sampled signs does not validate the GM magnitude.</p></dd></div>
      <div><dt>Physical capsize resistance</dt><dd>Not validated
        <p>Positive GM does not establish finite-angle stability, wave response or stability after deformation. The body may still capsize.</p></dd></div>
    </dl>
    {!stability ? <p className="swimmer-flow-footnote">Stability diagnostics are unavailable for this result. Any legacy GM value remains unverified, even if its older report marked it qualified.</p> : <>
      <p className="swimmer-flow-help">{stability.equilibrium === 'aligned'
        ? 'The model’s buoyancy and mass centres are aligned horizontally at the reported attitude. This alone does not validate physical stability.'
        : stability.equilibrium === 'offset'
          ? 'The model has a horizontal balance offset. The reported attitude is not a freely floating equilibrium.'
          : 'Equilibrium at the reported attitude is unresolved.'}</p>
      <dl className="swimmer-flow-measurements">
        <div><dt>Stability-model waterline</dt><dd>{formatNumber(stability.modelWaterlineMm)}{stability.modelWaterlineMm != null && Number.isFinite(stability.modelWaterlineMm) ? ' mm' : ''}
          <p>This belongs to the stability calculation. The sampled waterline, freeboard and draft above are separate estimates.</p></dd></div>
        <div><dt>Observed sampled GM range</dt><dd>{formatRange(stability.observedGmRangeMm)}
          <p>This observed GM range is not a physical error bound or a total uncertainty.</p></dd></div>
      </dl>
      <details className="swimmer-flow-details">
        <summary>Stability method, assumptions and limits</summary>
        <div>
          <p>Method: {stability.method === 'polyhedral_uniform' ? 'uniform polyhedral rigid model' : 'sampled field'}.</p>
          <p>Sampled GM estimate: {formatSigned(stability.sampledGmMm)}{stability.sampledGmMm != null && Number.isFinite(stability.sampledGmMm) ? ' mm' : ''}.</p>
          <p>Earlier sampling guard: {stability.legacyGuardPassed ? 'passed' : 'did not pass'}. That guard alone does not qualify the GM magnitude.</p>
          <p>KB and KG are coordinates along the selected up direction from a shared coordinate origin, not heights above a keel.</p>
          <dl className="swimmer-flow-measurements">
            {terms.map(([label, value, unit]) => <div key={label}><dt>{label}</dt><dd>{formatNumber(value)}{value != null && Number.isFinite(value) ? ` ${unit}` : ''}</dd></div>)}
          </dl>
          {stability.assumptions.length > 0 && <><strong>Model assumptions</strong><ul>{stability.assumptions.map((item, index) => <li key={index}>{item}</li>)}</ul></>}
          {stability.limitations.length > 0 && <><strong>Limits of this result</strong><ul>{stability.limitations.map((item, index) => <li key={index}>{item}</li>)}</ul></>}
        </div>
      </details>
    </>}
  </section>
}

function SamplingEvidence({ sampling }: { sampling?: WaterlineSampling }) {
  if (!sampling) return <p className="swimmer-flow-footnote">Sampling diagnostics are unavailable for this result. The height estimates do not establish physical clearance or a total error bound.</p>
  const changes = [
    ['Freeboard', sampling.gridChangeMm.freeboard], ['Draft', sampling.gridChangeMm.draft],
    ['Waterline', sampling.gridChangeMm.waterline], ['Sampled top', sampling.gridChangeMm.top],
    ['Sampled bottom', sampling.gridChangeMm.bottom],
  ] as const
  const extentLabels = { interior_centres: 'interior grid centres', partial_cells: 'partial cells', unknown: 'unknown' }
  return <section aria-label="Waterline sampling evidence">
    <strong>Observed range across grids and root bands</strong>
    <p className="swimmer-flow-footnote">This is an observed sampling range, not a physical error bound. Unsampled geometry and other numerical errors can lie outside it.</p>
    <dl className="swimmer-flow-measurements">
      <div><dt>Freeboard range</dt><dd>{formatRange(sampling.freeboardMm)}</dd></div>
      <div><dt>Draft range</dt><dd>{formatRange(sampling.draftMm)}</dd></div>
      <div><dt>Waterline range</dt><dd>{formatRange(sampling.waterlineMm)}</dd></div>
    </dl>
    <details className="swimmer-flow-details">
      <summary>Grid changes and sampling details</summary>
      <div>
        <p>Grid-to-grid changes are reported separately. Small changes do not bound unsampled geometry or establish physical accuracy.</p>
        <dl className="swimmer-flow-measurements">
          {changes.map(([name, value]) => <div key={name}><dt>{name} grid change</dt><dd>{formatNumber(value)}{value != null && Number.isFinite(value) ? ' mm' : ''}</dd></div>)}
        </dl>
        {sampling.grids.map((grid, index) => <div key={index}>
          <strong>Grid {grid.resolution} · cell size {formatNumber(grid.cellMm)} mm</strong>
          <p>{grid.floats ? 'A floating solution was sampled.' : 'No floating solution was sampled.'} Boundary shell {grid.shellClear ? 'clear' : 'not clear'}.</p>
          <p>Sampled bottom: {formatNumber(grid.sampledBottomMm)} mm; sampled top: {formatNumber(grid.sampledTopMm)} mm. Extents from {extentLabels[grid.extentSource]}.</p>
          <p>Waterline: {formatNumber(grid.waterlineMm)} mm; numerical root band: {formatRange(grid.rootBandMm)}.</p>
        </div>)}
        {sampling.limitations.length > 0 && <ul>{sampling.limitations.map((limitation, index) => <li key={index}>{limitation}</li>)}</ul>}
      </div>
    </details>
  </section>
}

function FlotationResult({ analysis, projectId, onEditModel }: {
  analysis: AnalysisMessage
  projectId: string
  onEditModel?: () => void
}) {
  const identityRequired = useDocStore((state) => !!state.revisionId || !!state.activeVariantId)
  if (!isSwimmerKind(analysis.kind)) return null
  const check = CHECKS[analysis.kind]
  const waterline = analysis.kind === 'waterline'
  const freeboard = analysis.quantities.find(quantity => quantity.name === 'freeboard')?.value
  const nonPositiveClearance = (freeboard != null && Number.isFinite(freeboard) && freeboard <= 0) || analysis.sampling?.clearance === 'non_positive'
  const heightEstimate = (name: string) => waterline && ['freeboard', 'draft', 'waterline height'].includes(name)
  const gmQuantity = (name: string) => waterline && name === 'metacentric height GM'
  const highlights = check.highlights.flatMap((highlight) => {
    const quantity = analysis.quantities.find((item) => item.name === highlight.name)
    return quantity ? [{ ...highlight, quantity }] : []
  })
  const unverified = waterline || !analysis.certifiable || analysis.quantities.some((quantity) => !quantity.qualified)
  const report = `/export/${encodeURIComponent(projectId)}/report`
  const query = new URLSearchParams({ kind: analysis.kind })
  if (analysis.revision_id) query.set('expected_revision_id', analysis.revision_id)

  return (
    <section className="swimmer-flow-result" aria-label={`${check.title} result`}>
      <p className="swimmer-flow-eyebrow">Your result</p>
      <h2>{check.title}</h2>
      <p className="swimmer-flow-help">For the body as drawn, before it bends or moves.</p>
      <p className="design-brief-revision">Result input revision: <code>{analysis.revision_id ?? 'Unavailable in this older result'}</code></p>
      {waterline && <div className="swimmer-flow-warning" role="status">
        <strong>{nonPositiveClearance ? 'No verified clearance above water' : 'Above-water clearance remains unverified'}</strong>
        <p>{nonPositiveClearance
          ? 'The signed freeboard estimate is zero or negative. It does not show verified clearance above the water. Review the sampled geometry and waterline before acting on this result.'
          : analysis.sampling?.clearance === 'sampled_positive'
            ? 'The sampled freeboard is positive. The observed range does not bound the true geometry or total error, so it cannot verify clearance.'
            : 'Sampling has not resolved the clearance. A positive estimate alone cannot verify how much of the real body remains above water.'}</p>
      </div>}
      {unverified && !waterline && <div className="swimmer-flow-warning" role="status">
        <strong>Some results need checking</strong>
        <p>{!analysis.certifiable ? 'This calculation did not pass all of its qualification checks.' : 'Some individual values are marked unverified.'} Read the explanation and limits before using these figures.</p>
      </div>}
      {highlights.length > 0 ? (
        <dl className="swimmer-flow-highlights">
          {highlights.map(({ name, label, help, quantity }) => (
            <div key={name} className={quantity.qualified && !heightEstimate(name) ? '' : 'swimmer-flow-unverified'}>
              <dt>{label}</dt>
              <dd><ReportValue quantity={quantity} samplingEstimate={heightEstimate(name)} />{help && <p>{help}</p>}</dd>
            </div>
          ))}
        </dl>
      ) : <p className="swimmer-flow-help">No usable summary values were returned. Open the explanation below to see what prevented this check.</p>}
      {waterline && <StabilityEvidence stability={analysis.stability} legacyGm={analysis.quantities.find(quantity => gmQuantity(quantity.name))} />}
      {waterline && <SamplingEvidence sampling={analysis.sampling} />}
      <p className="swimmer-flow-footnote">Read each value's qualification and basis before using it. These are static water checks; swimming speed and thrust are not predicted.</p>
      <details className="swimmer-flow-details">
        <summary>{unverified ? 'Read why · explanation & limits' : 'Read the explanation & limits'}</summary>
        <div>
          {analysis.notes.map((note, index) => <p key={index}>{note}</p>)}
          <p>{analysis.envelope.summary}</p>
          {analysis.envelope.caveats.length > 0 && <ul>{analysis.envelope.caveats.map((note, index) => <li key={index}>{note}</li>)}</ul>}
        </div>
      </details>
      <details className="swimmer-flow-details">
        <summary>All measurements & how they were calculated</summary>
        <dl className="swimmer-flow-measurements">
          {analysis.quantities.map((quantity, index) => (
            <div key={index} className={(gmQuantity(quantity.name) ? qualifiedGm(analysis.stability) : quantity.qualified && !heightEstimate(quantity.name)) ? '' : 'swimmer-flow-unverified'}>
              <dt>{quantity.name}</dt>
              <dd>
                <ReportValue quantity={quantity} samplingEstimate={heightEstimate(quantity.name)} stabilityQualified={gmQuantity(quantity.name) ? qualifiedGm(analysis.stability) : undefined} />
                {quantity.location && <p>Position: ({quantity.location.map((value) => value.toFixed(1)).join(', ')}) mm</p>}
                <p>{quantity.basis}</p>
              </dd>
            </div>
          ))}
        </dl>
      </details>
      <div className="swimmer-flow-next">
        <strong>What to try next</strong>
        <p>{check.next}</p>
        {onEditModel && <button className="swimmer-flow-secondary" onClick={onEditModel}>Edit the model</button>}
      </div>
      <div className="swimmer-flow-exports">
        {identityRequired && !analysis.revision_id ? <p>Run the check again to export a report with its input revision.</p> : <>
          <a href={`${report}.html?${query}`} target="_blank" rel="noreferrer">Open full report ↗</a>
          <a href={`${report}.md?${query}`} target="_blank" rel="noreferrer">Save Markdown</a>
        </>}
        <p>Reports include the measurements and their limits.</p>
      </div>
    </section>
  )
}

interface Props {
  onCreateSwimmer: () => void
  creating: boolean
  view?: 'all' | 'setup' | 'results'
  onResults?: () => void
  onEditModel?: () => void
}

export default function SwimmerPanel({ onCreateSwimmer, creating, view = 'all', onResults, onEditModel }: Props) {
  const status = useDocStore((state) => state.status)
  const order = useDocStore((state) => state.order)
  const rootId = useDocStore((state) => state.rootId)
  const projectId = useDocStore((state) => state.projectId)
  const brief = useDocStore((state) => state.brief)
  const pendingEdits = useDocStore((state) => state.pendingEdits)
  const running = useDocStore((state) => state.analysisRunning)
  const computing = useDocStore(projectBusy)
  const analysis = useDocStore((state) => state.analysis)
  const progress = useDocStore((state) => state.analysisProgress)
  const error = useDocStore((state) => state.errorMessage)
  const runAnalysis = useDocStore((state) => state.runAnalysis)
  const cancel = useDocStore((state) => state.cancelAnalysis)
  const [kind, setKind] = useState<SwimmerAnalysisKind>('waterline')
  const [settings, setSettings] = useState<SwimmerInputs>({
    water: 'fresh', flooded: false, up: 'z', resolution: 'standard',
    depth: '', separation: '1', station: '',
  })
  const [overrides, setOverrides] = useState<{ water?: SwimmerInputs['water']; depth?: string }>({})
  const input: SwimmerInputs = {
    ...settings, water: overrides.water ?? brief?.water ?? 'fresh',
    depth: overrides.depth ?? (brief?.depth_m != null ? String(brief.depth_m) : ''),
  }
  const pending = useRef<{ projectId: string; kind: SwimmerAnalysisKind; previous: AnalysisMessage | null; started: boolean } | null>(null)
  const setField = <K extends keyof SwimmerInputs>(key: K, value: SwimmerInputs[K]) => {
    if (key === 'water' || key === 'depth') setOverrides((previous) => ({ ...previous, [key]: value }))
    else setSettings((previous) => ({ ...previous, [key]: value }))
  }
  const request = buildSwimmerRequest(kind, input)
  const ready = status === 'connected' && !!rootId && order.length > 0
  const saving = (pendingEdits ?? 0) > 0
  const busy = computing || creating || saving
  const isFlotation = kind !== 'mass_properties' && kind !== 'cavity_load'
  const check = CHECKS[kind]
  const swimmerResult = analysis && isSwimmerKind(analysis.kind) ? analysis : null
  const missingMaterial = !!error && /no material|material.*(?:missing|assign)|no (?:mass|weight)/i.test(error)

  useEffect(() => {
    const ownRun = pending.current
    if (!ownRun) return
    if (ownRun.projectId !== projectId || status !== 'connected' || error) {
      pending.current = null
      return
    }
    if (running) {
      ownRun.started = true
      return
    }
    // Never advance on a retained report, a different panel's run, or mount.
    if (ownRun.started) {
      pending.current = null
      if (analysis && analysis !== ownRun.previous && analysis.kind === ownRun.kind) onResults?.()
    }
  }, [analysis, running, projectId, status, error, onResults])

  const startCheck = () => {
    if (!ready || busy || !projectId || request.error) return
    pending.current = { projectId, kind, previous: analysis, started: false }
    runAnalysis(request.kind!, request.params!)
    // The store starts synchronously. A rejected request must not let an
    // unrelated future completion advance this panel.
    if (useDocStore.getState().analysisRunning) pending.current.started = true
    else pending.current = null
  }

  return (
    <section className="swimmer-flow" aria-label={view === 'results' ? 'Flotation results' : 'Check your swimmer'}>
      {view !== 'results' && <>
        <p className="swimmer-flow-eyebrow">Check</p>
        <h2>Will your model float?</h2>
        <p className="swimmer-flow-intro">Start with a flotation check. Choose the water, keep the air pockets sealed, and run it.</p>
        {view === 'all' && <div className="swimmer-flow-starter">
          <button className="swimmer-flow-secondary" disabled={busy} onClick={onCreateSwimmer}>{creating ? 'Creating model…' : 'Start a swimmer model'}</button>
          <p>A new editable hollow body with silicone material.</p>
        </div>}
        <fieldset disabled={!ready || busy} className="swimmer-flow-fields">
          <label className="swimmer-flow-field">
            <span>What do you want to find out?</span>
            <select value={kind} onChange={(event) => setKind(event.target.value as SwimmerAnalysisKind)}>
              {CHECK_ORDER.map((item) => <option key={item} value={item}>{CHECKS[item].question}</option>)}
            </select>
          </label>
          <p className="swimmer-flow-help">{check.help}</p>
          {kind !== 'mass_properties' && <div className="swimmer-brief-defaults">
            <strong>Conditions for this run</strong>
            <p>{brief?.water ? `Saved water: ${brief.water === 'sea' ? 'sea water' : 'fresh water'}.` : 'No water type is saved in the brief. This run starts with fresh water; choose the intended water below.'}
              {kind === 'cavity_load' && (brief?.depth_m != null ? ` Saved depth: ${brief.depth_m} m.` : ' No operating depth is saved; enter a depth below.')}</p>
            <p>{overrides.water !== undefined || overrides.depth !== undefined
              ? 'Per-run overrides are active. They do not change the saved design brief.'
              : 'Saved water and depth are used when specified. Changing either field below overrides this run only.'}</p>
            <button type="button" className="swimmer-flow-secondary" disabled={overrides.water === undefined && overrides.depth === undefined} onClick={() => setOverrides({})}>Reset water and depth to brief</button>
            {(brief?.current_m_s != null || brief?.mission_duration_s != null || brief?.tether != null) && <p>Saved current, mission and tether requirements do not add motion, endurance or tether physics to these static checks.</p>}
          </div>}
          {kind !== 'mass_properties' && <label className="swimmer-flow-field">
            <span>Water</span>
            <select value={input.water} onChange={(event) => setField('water', event.target.value as SwimmerInputs['water'])}>
              <option value="fresh">Fresh water</option>
              <option value="sea">Sea water</option>
            </select>
          </label>}
          {isFlotation && <label className="swimmer-flow-field">
            <span>Air pockets inside the body</span>
            <select value={input.flooded ? 'flooded' : 'sealed'} onChange={(event) => setField('flooded', event.target.value === 'flooded')}>
              <option value="sealed">Sealed with air</option>
              <option value="flooded">Filled with water</option>
            </select>
            <small>Use sealed for a watertight hull. Choose filled with water to check what happens if it floods.</small>
          </label>}
          {kind === 'cavity_load' && <label className="swimmer-flow-field">
            <span>Depth below the surface (m)</span>
            <input type="number" min="0" step="0.1" placeholder="For example, 2" value={input.depth} onChange={(event) => setField('depth', event.target.value)} />
            <small>Zero means the surface. Air pockets are assumed to be sealed at atmospheric pressure.</small>
          </label>}
          <details className="swimmer-flow-details swimmer-flow-advanced">
            <summary>Advanced settings <span>Optional</span></summary>
            <div>
              {isFlotation && <label className="swimmer-flow-field">
                <span>Which way is up?</span>
                <select value={input.up} onChange={(event) => setField('up', event.target.value as SwimmerInputs['up'])}>
                  <option value="z">+Z · starter model default</option>
                  <option value="y">+Y</option>
                  <option value="x">+X</option>
                </select>
                <small>Change this only if you built the model in a different orientation.</small>
              </label>}
              {kind === 'ballast_trim' && <label className="swimmer-flow-field">
                <span>Upright balance margin (mm)</span>
                <input type="number" min="0" step="0.1" value={input.separation} onChange={(event) => setField('separation', event.target.value)} />
                <small>Target height of the centre of buoyancy above the centre of mass. Default: 1 mm.</small>
              </label>}
              {kind === 'level_trim' && <label className="swimmer-flow-field">
                <span>Ballast distance from the balance point (mm)</span>
                <input type="number" min="0.1" step="1" placeholder="Find a position automatically" value={input.station} onChange={(event) => setField('station', event.target.value)} />
                <small>Leave blank to find a point inside the body. A supplied distance runs toward the buoyancy offset from the centre of mass.</small>
              </label>}
              <label className="swimmer-flow-field">
                <span>Calculation detail</span>
                <select value={input.resolution} onChange={(event) => setField('resolution', event.target.value as SwimmerInputs['resolution'])}>
                  <option value="standard">Standard · start here</option>
                  <option value="fine">Finer · slower, for thin walls</option>
                </select>
                <small>Compares two sampling grids: {input.resolution === 'standard' ? '64 and 96' : '96 and 144'} cells along the longest side. Agreement alone is not a physical error bound.</small>
              </label>
            </div>
          </details>
          {request.error && <p className="swimmer-flow-validation" role="status">{request.error}{(kind === 'ballast_trim' || kind === 'level_trim') && ' You can change this in Advanced settings.'}</p>}
          <button className="swimmer-flow-primary" disabled={!!request.error} onClick={startCheck}>{running ? 'Checking your model…' : check.action}</button>
        </fieldset>
        {!ready && <div className="swimmer-flow-empty" role="status">
          <strong>{status !== 'connected' ? 'Open a model first' : 'Your model needs a body'}</strong>
          <p>{status !== 'connected' ? 'Choose a project at the top of the app, then come back to this check.' : 'Create a swimmer model in the Model step, or add a body to this project.'}</p>
          {onEditModel && <button className="swimmer-flow-secondary" onClick={onEditModel}>Go to Model</button>}
        </div>}
        {!running && busy && <p className="swimmer-flow-help" role="status">{creating ? 'Creating your model…' : saving ? 'Saving your design. Wait before running a check.' : 'Wait for the current project calculation to finish, or cancel it using the job status above.'}</p>}
      </>}
      {running && <div className="swimmer-flow-pending" role="status">
        <strong>Checking your model…</strong>
        <p>{progress ? `${progress.done} of ${progress.total} calculation steps complete.` : 'Preparing the calculation.'} You can stop this check below.</p>
        <button className="swimmer-flow-secondary" onClick={() => { pending.current = null; cancel() }}>Stop check</button>
      </div>}
      {error && <div className="swimmer-flow-warning" role="alert">
        <strong>{missingMaterial ? 'Choose a material for the body' : 'This check could not finish'}</strong>
        <p>{missingMaterial ? 'The calculation needs a material density to work out weight. Open Model, assign a material such as Ecoflex, then run the check again.' : error}</p>
        {missingMaterial && <details><summary>Technical message</summary><p>{error}</p></details>}
        {onEditModel && <button className="swimmer-flow-secondary" onClick={onEditModel}>Edit the model</button>}
      </div>}
      {view !== 'setup' && <>
        {swimmerResult && projectId && !running
          ? <FlotationResult analysis={swimmerResult} projectId={projectId} onEditModel={onEditModel} />
          : view === 'results' && !running && !error && <div className="swimmer-flow-empty">
            <p className="swimmer-flow-eyebrow">Results</p>
            <h2>No flotation result yet</h2>
            <p>Go to Check and choose “Will it float?” to run your first calculation. Editing the model clears results so they always describe the current shape.</p>
          </div>}
      </>}
      {view !== 'results' && <p className="swimmer-flow-footnote">Checks the body at rest in still water. Swimming speed, thrust and motion are not modelled.</p>}
    </section>
  )
}
