import { useEffect, useState } from 'react'
import {
  createFromIntent, describe, describeOptions,
  type DescribeOptions, type DescribeSummary,
} from '../api'

/** Stage 1 — say what you are building, and find out what this tool can tell
 *  you about it.
 *
 *  The form is the cheap half. The half worth having is the verdict list: every
 *  target checked against what this project has *measured*, so a designer finds
 *  out in the first ten seconds rather than after a week. A swimmer asking for
 *  thrust gets `unmodelled` — there is no fluid physics here at all — and that
 *  is the most useful sentence the tool can say to them.
 */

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
  const [targets, setTargets] = useState<Record<string, string>>({})
  const [result, setResult] = useState<DescribeSummary | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    describeOptions().then(setOptions).catch(() => setOptions(null))
  }, [])

  if (!options) return null

  const body = () => ({
    morphology,
    environment,
    fabrication,
    // Blank fields are omitted rather than sent as 0. A stated target of zero
    // is a real statement — "no deflection" — and would be judged as one.
    targets: Object.fromEntries(
      Object.entries(targets)
        .filter(([, v]) => v !== '' && !Number.isNaN(Number(v)))
        .map(([k, v]) => [k, Number(v)]),
    ),
  })

  const run = () => {
    setBusy(true)
    setError(null)
    describe(body())
      .then(setResult)
      .catch((e) => setError(String(e.message ?? e)))
      .finally(() => setBusy(false))
  }

  const start = () => {
    setBusy(true)
    createFromIntent({ ...body(), name: `${morphology} design` })
      .then((p) => onCreated(p.id))
      .catch((e) => setError(String(e.message ?? e)))
      .finally(() => setBusy(false))
  }

  const environmentSpec = options.environments.find((e) => e.key === environment)

  return (
    <details className="describe">
      <summary>Describe what you are building</summary>

      <label className="select-row">
        <span>morphology</span>
        <select value={morphology} onChange={(e) => setMorphology(e.target.value)}>
          {options.morphologies.map((m) => (
            <option key={m.key} value={m.key}>{m.key} — {m.summary}</option>
          ))}
        </select>
      </label>

      <label className="select-row">
        <span>environment</span>
        <select value={environment} onChange={(e) => setEnvironment(e.target.value)}>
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
        <select value={fabrication} onChange={(e) => setFabrication(e.target.value)}>
          {options.fabrication.map((f) => (
            <option key={f.key} value={f.key}>{f.key}</option>
          ))}
        </select>
      </label>

      <div className="param-group-label">targets — leave blank to skip</div>
      {options.targets.map((t) => (
        <label className="select-row" key={t.key}>
          <span>{t.key.replace(/_/g, ' ')}</span>
          <input
            type="number"
            value={targets[t.key] ?? ''}
            placeholder={t.unit}
            onChange={(e) => setTargets({ ...targets, [t.key]: e.target.value })}
          />
        </label>
      ))}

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
