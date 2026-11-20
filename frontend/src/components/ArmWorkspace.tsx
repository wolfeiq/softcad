import { useEffect, useRef, useState } from 'react'
import { projectBusy, useDocStore, type Quality } from '../store'
import type { FeatureNodeData } from '../types'
import Viewport from './Viewport'
import { ArmSetupParams, PneumaticArmParams } from './ParamPanel'
import ArmBench from './ArmBench'
import ArmExperiment from './ArmExperiment'
import StiffnessLegend from './StiffnessLegend'

const steps = ['Geometry', 'Pressure & payload', 'Simulate', 'Fabricate', 'Measure & control'] as const
const stepIcons = [
  'M12 3 3 8v8l9 5 9-5V8ZM3 8l9 5 9-5M12 13v8M7.5 5.5l9 5',
  'M4 17a9 9 0 1 1 16 0M12 13l4-5M7 17h10M12 4v2M5 8l2 1M19 8l-2 1',
  'm9 5 10 7-10 7ZM4 5v14',
  'M4 9h16v11H4ZM7 9V4h10v5M8 14h8M12 9v5',
  'M3 17h3l3-10 6 14 3-10h3M3 3v18h18',
]
function StepIcon({ index }: { index: number }) {
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={stepIcons[index]} /></svg>
}
const descriptions = {
  Geometry: 'Size the body and its three independent chambers.',
  'Pressure & payload': 'Set the loads for your next simulation.',
  Simulate: 'Inspect the predicted shape and tip position.',
  Fabricate: 'Prepare tooling and a protocol for your prototype.',
  'Measure & control': 'Compare experiments, fit models and explore positioning.',
}

export default function ArmWorkspace({ setup }: { setup: FeatureNodeData }) {
  const [step, setStep] = useState<typeof steps[number]>('Geometry')
  const [quality, setQuality] = useState<Quality>('tier2')
  const [refinement, setRefinement] = useState<1 | 2>(1)
  const workspaceRef = useRef<HTMLDivElement>(null)
  useEffect(() => { workspaceRef.current?.scrollIntoView({ block: 'start' }) }, [step])
  const geom = useDocStore(s => {
    let node = s.nodes[setup.inputs[0]]
    while (node && ['MaterialAssign', 'MaterialGradient'].includes(node.type)) node = s.nodes[node.inputs[0]]
    return node?.type === 'PneumaticArm' ? node : null
  })
  const setParam = useDocStore(s => s.setParam)
  const solve = useDocStore(s => s.solve?.revisionId === s.revisionId ? s.solve : null)
  const ready = useDocStore(s => s.status === 'connected' && !s.pendingEdits && !projectBusy(s))
  const busy = useDocStore(projectBusy)
  const mesh = useDocStore(s => s.mesh)
  const error = useDocStore(s => s.errorMessage)
  const tip = solve?.armPrediction?.tip
  const stepIndex = steps.indexOf(step)

  return <div className="arm-workspace" ref={workspaceRef}>
    <section className="workspace-intro">
      <div><p className="workspace-eyebrow">PNEUMATIC SOFT ROBOT</p><h1>Three-chamber arm</h1>
        <p>Design, simulate and prepare your next prototype.</p></div>
      <span className="workspace-badge">Experimental model</span>
    </section>
    <nav className="arm-navigation" aria-label="Arm workflow">
      {steps.map((name, index) => <button key={name} aria-pressed={step === name}
        aria-controls="arm-step-panel" onClick={() => setStep(name)}>
        <span className="arm-nav-icon"><StepIcon index={index} /></span>
        <span className="arm-nav-label"><small aria-hidden="true">STEP {String(index + 1).padStart(2, '0')}</small>{name}</span>
        <span className="arm-nav-arrow" aria-hidden="true">↗</span>
      </button>)}
    </nav>
    <main className={`workspace-layout arm-layout arm-step-${stepIndex}`}>
      <section className="workspace-preview" aria-label="Arm model preview">
        <div className="workspace-preview-heading">
          <div><strong>{step === 'Simulate' && solve ? 'Structural result' : 'Arm geometry'}</strong>
            <span>{step === 'Simulate' && solve ? 'Predicted deformation' : 'Undeformed geometry'} · mm</span></div>
          <button disabled={!mesh} onClick={() => useDocStore.getState().fitView()}>Fit model</button>
        </div>
        <div className="viewport-wrap"><Viewport studio nominal={step !== 'Simulate'} />{step === 'Simulate' && <StiffnessLegend />}</div>
        <p className="workspace-view-hint">Drag to rotate <span>·</span> Scroll to zoom <span>·</span> Right-drag to pan</p>
      </section>
      <section className="workspace-controls arm-controls" id="arm-step-panel" aria-label={step}>
        <header className="arm-panel-heading"><span className="arm-panel-icon"><StepIcon index={stepIndex} /></span><div><h2>{step}</h2><p>{descriptions[step]}</p></div></header>
        {step === 'Geometry' && geom && <PneumaticArmParams node={geom} setParam={(key, value, commit) => setParam(geom.id, key, value, commit)} />}
        {step === 'Pressure & payload' && <ArmSetupParams guided node={setup} setParam={(key, value, commit) => setParam(setup.id, key, value, commit)} />}
        {step === 'Simulate' && <div className="arm-simulation">
          <label>Simulation model <select value={quality} onChange={e => setQuality(e.target.value as Quality)}>
            <option value="preview">Preview</option><option value="tier2">Hyperelastic reference</option><option value="tier2_p2">Quadratic reference</option>
          </select></label>
          {quality === 'tier2' && <label>Mesh resolution <select value={refinement} onChange={e => setRefinement(Number(e.target.value) as 1 | 2)}>
            <option value={1}>Coarse</option><option value={2}>Refined</option>
          </select></label>}
          <p className="param-note">Start with a coarse mesh. Compare a refined solve before interpreting a positioning prediction.</p>
          <button className="product-primary" disabled={!ready} onClick={() => useDocStore.getState().requestSolve(quality, quality === 'tier2' ? refinement : undefined)}>
            {busy ? 'Calculation in progress…' : 'Run structural solve'}
          </button>
          {solve && <div className="arm-solve-result" role="status">
            <p className={solve.converged ? 'solve-converged' : 'param-note warn'}>{solve.converged ? 'Solver converged' : 'Solver unconverged'} · {solve.steps} iterations</p>
            {tip?.status === 'computed' && <><h3>Predicted tip position</h3><dl className="arm-tip-values">
              {tip.predicted_mm.map((value, index) => <div key={index}><dt>{['X', 'Y', 'Z'][index]} <span>mm</span></dt><dd>{value.toFixed(2)}</dd></div>)}
            </dl><p className="param-note">Numerical prediction · physical validation required.</p></>}
            {tip?.status === 'unavailable' && <p>{tip.reason}</p>}
            <p className="param-note">{solve.quality}</p>
          </div>}
          {solve?.notes?.length ? <details className="arm-solver-warnings"><summary>Solver warnings ({solve.notes.length})</summary>{solve.notes.map((note, index) => <p key={index}>{note}</p>)}</details> : null}
        </div>}
        {step === 'Fabricate' && <ArmBench guided />}
        {step === 'Measure & control' && <ArmExperiment guided />}
        {error && <p className="workspace-error" role="alert">{error}</p>}
        <footer className="arm-step-footer">
          {stepIndex > 0 && <button onClick={() => setStep(steps[stepIndex - 1])}>Back</button>}
          {stepIndex < steps.length - 1 && <button className="product-primary" onClick={() => setStep(steps[stepIndex + 1])}>
            {steps[stepIndex + 1]} <span aria-hidden="true">↗</span>
          </button>}
        </footer>
      </section>
    </main>
  </div>
}
