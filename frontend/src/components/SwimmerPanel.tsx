import { useEffect, useRef, useState } from 'react'
import { useDocStore } from '../store'
import { buildSwimmerRequest, type SwimmerAnalysisKind, type SwimmerInputs } from '../swimmerAnalysis'
import type { AnalysisMessage, AnalysisQuantity } from '../types'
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
      { name: 'freeboard', label: 'Above the water', help: 'Height of the top of the body above the surface.' },
      { name: 'draft', label: 'Below the water', help: 'Depth from the surface to the bottom of the body.' },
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

/** The server owns the value, its uncertainty and whether it can be trusted. */
function ReportValue({ quantity }: { quantity: AnalysisQuantity }) {
  return <>
    {quantity.mark && <span className="swimmer-flow-mark">{quantity.mark.replaceAll('**', '').trim()}</span>}
    <span>{quantity.rendered} <small>{quantity.unit}</small></span>
  </>
}

function FlotationResult({ analysis, projectId, onEditModel }: {
  analysis: AnalysisMessage
  projectId: string
  onEditModel?: () => void
}) {
  if (!isSwimmerKind(analysis.kind)) return null
  const check = CHECKS[analysis.kind]
  const highlights = check.highlights.flatMap((highlight) => {
    const quantity = analysis.quantities.find((item) => item.name === highlight.name)
    return quantity ? [{ ...highlight, quantity }] : []
  })
  const unverified = !analysis.certifiable || analysis.quantities.some((quantity) => !quantity.qualified)
  const report = `/export/${encodeURIComponent(projectId)}/report`
  const query = `?kind=${encodeURIComponent(analysis.kind)}`

  return (
    <section className="swimmer-flow-result" aria-label={`${check.title} result`}>
      <p className="swimmer-flow-eyebrow">Your result</p>
      <h2>{check.title}</h2>
      <p className="swimmer-flow-help">For the body as drawn, before it bends or moves.</p>
      {unverified && <div className="swimmer-flow-warning" role="status">
        <strong>Some results need checking</strong>
        <p>{!analysis.certifiable ? 'This calculation did not pass all of its qualification checks.' : 'Some individual values are marked unverified.'} Read the explanation and limits before using these figures.</p>
      </div>}
      {highlights.length > 0 ? (
        <dl className="swimmer-flow-highlights">
          {highlights.map(({ name, label, help, quantity }) => (
            <div key={name} className={quantity.qualified ? '' : 'swimmer-flow-unverified'}>
              <dt>{label}</dt>
              <dd><ReportValue quantity={quantity} />{help && <p>{help}</p>}</dd>
            </div>
          ))}
        </dl>
      ) : <p className="swimmer-flow-help">No usable summary values were returned. Open the explanation below to see what prevented this check.</p>}
      <p className="swimmer-flow-footnote">The ± amount shows reported uncertainty. These are static water checks; swimming speed and thrust are not predicted.</p>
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
            <div key={index} className={quantity.qualified ? '' : 'swimmer-flow-unverified'}>
              <dt>{quantity.name}</dt>
              <dd>
                <ReportValue quantity={quantity} />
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
        <a href={`${report}.html${query}`} target="_blank" rel="noreferrer">Open full report ↗</a>
        <a href={`${report}.md${query}`} target="_blank" rel="noreferrer">Save Markdown</a>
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
  const pending = useRef<{ projectId: string; kind: SwimmerAnalysisKind; previous: AnalysisMessage | null; started: boolean } | null>(null)
  const setField = <K extends keyof SwimmerInputs>(key: K, value: SwimmerInputs[K]) =>
    setInput((previous) => ({ ...previous, [key]: value }))
  const request = buildSwimmerRequest(kind, input)
  const ready = status === 'connected' && !!rootId && order.length > 0
  const busy = running || solving || animating || creating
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
                <small>Compares two grids to estimate uncertainty: {input.resolution === 'standard' ? '64 and 96' : '96 and 144'} cells along the longest side.</small>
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
        {!running && (solving || animating || creating) && <p className="swimmer-flow-help" role="status">{creating ? 'Creating your model…' : 'Wait for the current calculation to finish.'}</p>}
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
