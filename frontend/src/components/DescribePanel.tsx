import { useEffect, useState } from 'react'
import {
  createFromIntent, describe, describeOptions,
  type DescribeOptions, type DescribeSummary,
} from '../api'

/** Check the tool's coverage of stated requirements before creating a design. */

const VERDICT_STYLE: Record<string, { label: string; className: string }> = {
  reachable: { label: 'reachable', className: 'verdict-ok' },
  out_of_reach: { label: 'out of reach', className: 'verdict-far' },
  unmodelled: { label: 'not modelled', className: 'verdict-none' },
  unverified: { label: 'unverified', className: 'verdict-warn' },
}

interface Props {
  onCreated: (id: string) => void
}

export default function DescribePanel({ onCreated }: Props) {
  const [options, setOptions] = useState<DescribeOptions | null>(null)
  const [morphology, setMorphology] = useState('finger')
  const [environment, setEnvironment] = useState('air')
  const [fabrication, setFabrication] = useState('undecided')
  const [tether, setTether] = useState(true)
  const [targets, setTargets] = useState<Record<string, string>>({})
  const [result, setResult] = useState<DescribeSummary | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    describeOptions().then(setOptions).catch(() => setOptions(null))
  }, [])

  if (!options) return null

  const body = () => {
    const values = Object.entries(targets).filter(([, value]) => value.trim() !== '')
    if (values.some(([, value]) => !Number.isFinite(Number(value)))) {
      throw new Error('Targets must be finite numbers, or left blank.')
    }
    return { morphology, environment, fabrication, tether,
      targets: Object.fromEntries(values.map(([key, value]) => [key, Number(value)])) }
  }

  const run = async () => {
    setBusy(true)
    setError(null)
    try { setResult(await describe(body())) }
    catch (failure) { setError(failure instanceof Error ? failure.message : String(failure)) }
    finally { setBusy(false) }
  }

  const start = async () => {
    setBusy(true)
    setError(null)
    try { onCreated((await createFromIntent({ ...body(), name: `${morphology} design` })).id) }
    catch (failure) { setError(failure instanceof Error ? failure.message : String(failure)) }
    finally { setBusy(false) }
  }

  const environmentSpec = options.environments.find((e) => e.key === environment)

  return (
    <details className="describe">
      <summary>Describe what you are building</summary>
      <p className="param-note">This starts a new project with a saved, editable design brief. Target requirements are not achieved results. Edit the current project's brief above to keep its geometry.</p>
      <fieldset disabled={busy} className="describe-fields">
      <label className="select-row">
        <span>morphology</span>
        <select value={morphology} onChange={(e) => { setMorphology(e.target.value); setResult(null) }}>
          {options.morphologies.map((m) => (
            <option key={m.key} value={m.key}>{m.key} — {m.summary}</option>
          ))}
        </select>
      </label>

      <label className="select-row">
        <span>environment</span>
        <select value={environment} onChange={(e) => { setEnvironment(e.target.value); setResult(null) }}>
          {options.environments.map((e) => (
            <option key={e.key} value={e.key}>
              {e.key}{e.modelled ? '' : ' — not modelled'}
            </option>
          ))}
        </select>
      </label>

      {environmentSpec && !environmentSpec.modelled && (
        <p className="param-note warn">{environmentSpec.note}</p>
      )}

      <label className="select-row">
        <span>fabrication</span>
        <select value={fabrication} onChange={(e) => { setFabrication(e.target.value); setResult(null) }}>
          {options.fabrication.map((f) => (
            <option key={f.key} value={f.key}>{f.key}</option>
          ))}
        </select>
      </label>

      <label className="select-row">
        <span>tether</span>
        <select value={tether ? 'true' : 'false'} onChange={(event) => { setTether(event.target.value === 'true'); setResult(null) }}>
          <option value="true">Tethered</option>
          <option value="false">Untethered</option>
        </select>
      </label>

      <div className="param-group-label">targets — leave blank to skip</div>
      {options.targets.map((t) => (
        <label className="select-row" key={t.key}>
          <span>{t.key.replace(/_/g, ' ')} ({t.unit})</span>
          <input
            type="number"
            step="any"
            value={targets[t.key] ?? ''}
            placeholder={t.unit}
            onChange={(e) => { setTargets({ ...targets, [t.key]: e.target.value }); setResult(null) }}
          />
        </label>
      ))}
      </fieldset>

      <button disabled={busy} onClick={run}>
        {busy ? 'Checking…' : 'What can this tool tell me?'}
      </button>

      {error && <p className="param-note warn">{error}</p>}

      {result && (
        <div className="describe-result">
          <p className="describe-score">
            <strong>{result.answerable}</strong> of <strong>{result.stated}</strong>{' '}
            target{result.stated === 1 ? '' : 's'} answerable
          </p>
          <ul className="verdicts">
            {result.targets.map((v) => {
              const style = VERDICT_STYLE[v.verdict] ?? {
                label: v.verdict, className: 'verdict-warn',
              }
              return (
                <li key={v.target}>
                  <span className={`verdict ${style.className}`}>{style.label}</span>
                  <span className="verdict-name">
                    {v.target.replace(/_/g, ' ')} = {v.value}{' '}{v.unit}
                  </span>
                  <p className="param-note">{v.basis}</p>
                </li>
              )
            })}
          </ul>
          <p className="param-note">{result.startingPoint}</p>
          <p className="param-note">{result.fabricationNote}</p>
          <button disabled={busy} onClick={start}>
            {result.seed ? `Start from ${result.seed}` : 'Start an empty document'}
          </button>
        </div>
      )}
    </details>
  )
}
