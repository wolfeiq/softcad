import { useState } from 'react'
import { checkUndercuts, downloadUrl, postDownload } from '../api'
import { useDocStore } from '../store'
import type { UndercutReport } from '../types'
import FabricationChecks from './FabricationChecks'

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
  const [checksBusy, setChecksBusy] = useState(false)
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
        disabled={busy !== null || checksBusy}
        onClick={() =>
          run('stl', async () => {
            window.open(downloadUrl(`/export/${projectId}/stl`), '_blank')
          })
        }
      >
        Download part STL
      </button>

      {/* Recorded as unreachable in 2.47 and again in 2.48: the route existed
          and nothing pointed at it, which for anyone who does not read the
          server is the same as it not existing. The note is not decoration —
          a hand-off file's two silent failure modes are its units and whether
          its points are the rest shape or a settled one, and the person
          clicking this is the only one who can tell which they wanted. */}
      <button
        className="export-button"
        disabled={busy !== null || checksBusy}
        onClick={() =>
          run('usd', async () => {
            window.open(downloadUrl(`/export/${projectId}/usd`), '_blank')
          })
        }
      >
        Download USD (for simulation)
      </button>
      <p className="param-note">
        Geometry, the material field, and a tetrahedral simulation mesh — in millimetres, Z-up. Carries
        no feature tree, no boundary conditions and no accuracy envelope, and says so in the file. If a
        solve is retained the points are the <em>settled</em> shape and the stage is labelled
        <code> solved</code>; otherwise they are the nominal one. Editing the document drops the solve, so
        an export after an edit reverts to nominal rather than describing a shape that no longer exists.
      </p>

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
        <span>cavity offset (mm)</span>
        <input type="number" step={0.05} value={shrink} onChange={(e) => setShrink(parseFloat(e.target.value) || 0)} />
      </label>
      <p className="param-note">This is a constant surface offset for the mold cavity. For a linear or volumetric cure-shrinkage percentage, use the compensated part export below.</p>

      <button
        className="export-button"
        disabled={busy !== null || checksBusy}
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
        disabled={busy !== null || checksBusy}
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
        disabled={busy !== null || checksBusy || !hasMaterial}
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
      <FabricationChecks disabled={busy !== null} onBusyChange={setChecksBusy} />
    </div>
  )
}
