import { useState } from 'react'
import { checkUndercuts, downloadUrl, postDownload } from '../api'
import { useDocStore } from '../store'
import type { UndercutReport } from '../types'

const AXES = ['x', 'y', 'z'] as const

export default function ExportPanel() {
  const projectId = useDocStore((s) => s.projectId)
  const hasMaterial = useDocStore((s) => !!s.mesh?.stiffness)

  const [axis, setAxis] = useState<'x' | 'y' | 'z'>('z')
  const [value, setValue] = useState(0)
  const [wall, setWall] = useState(8)
  const [shrink, setShrink] = useState(0.2)
  const [report, setReport] = useState<UndercutReport | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  if (!projectId) return null

  const moldBody = { axis, value, wall, shrink, resolution: 72 }

  async function run(label: string, fn: () => Promise<void>) {
    setBusy(label)
    setError(null)
    try {
      await fn()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
    }
  }

  return (
    <div className="export-panel">
      <h2>Fabrication</h2>

      <button
        className="export-button"
        disabled={busy !== null}
        onClick={() =>
          run('stl', async () => {
            window.open(downloadUrl(`/export/${projectId}/stl`), '_blank')
          })
        }
      >
        Download part STL
      </button>

      <div className="param-group-label">parting surface</div>
      <label className="select-row">
        <span>axis</span>
        <select value={axis} onChange={(e) => setAxis(e.target.value as 'x' | 'y' | 'z')}>
          {AXES.map((a) => (
            <option key={a} value={a}>
              {a}
            </option>
          ))}
        </select>
      </label>
      <label className="select-row">
        <span>at</span>
        <input type="number" step={0.5} value={value} onChange={(e) => setValue(parseFloat(e.target.value) || 0)} />
      </label>
      <label className="select-row">
        <span>wall</span>
        <input type="number" step={0.5} value={wall} onChange={(e) => setWall(parseFloat(e.target.value) || 0)} />
      </label>
      <label className="select-row">
        <span>shrink</span>
        <input type="number" step={0.05} value={shrink} onChange={(e) => setShrink(parseFloat(e.target.value) || 0)} />
      </label>

      <button
        className="export-button"
        disabled={busy !== null}
        onClick={() =>
          run('undercuts', async () => setReport(await checkUndercuts(projectId, moldBody)))
        }
      >
        {busy === 'undercuts' ? 'Checking…' : 'Check undercuts'}
      </button>

      {report && (
        <p className={`undercut-report ${report.isMoldable ? 'ok' : 'warn'}`}>
          {report.isMoldable ? '✓ ' : '⚠ '}
          {report.summary}
        </p>
      )}

      <button
        className="export-button"
        disabled={busy !== null}
        onClick={() =>
          run('mold', () => postDownload(`/export/${projectId}/mold`, moldBody, `${projectId}_mold.zip`))
        }
      >
        {busy === 'mold' ? 'Building…' : 'Download mold halves (zip)'}
      </button>

      <div className="param-group-label">volume export</div>
      {!hasMaterial && <p className="param-note">Needs a material — add a Material or Gradient feature.</p>}
      <button
        className="export-button"
        disabled={busy !== null || !hasMaterial}
        onClick={() =>
          run('labels', () =>
            postDownload(
              `/export/${projectId}/volume`,
              { mode: 'labels', resolution: 48 },
              `${projectId}_labels.zip`,
            ),
          )
        }
      >
        {busy === 'labels' ? 'Sampling…' : 'Multi-material slices (zip)'}
      </button>
      <p className="param-note">
        Grayscale-DLP export needs your printer's measured dose calibration, so it is API-only rather than a button
        with a guessed curve — a generic ramp cures to the wrong stiffness on every real machine.
      </p>

      {error && <p className="undercut-report warn">{error}</p>}
    </div>
  )
}
