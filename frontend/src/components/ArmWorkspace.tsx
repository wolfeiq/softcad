import { useState } from 'react'
import { projectBusy,useDocStore,type Quality } from '../store'
import type { FeatureNodeData } from '../types'
import Viewport from './Viewport'
import { ArmSetupParams,PneumaticArmParams } from './ParamPanel'
import ArmBench from './ArmBench'
import ArmExperiment from './ArmExperiment'

const steps = ['Geometry','Pressure & payload','Simulate','Fabricate','Measure & control'] as const

export default function ArmWorkspace({setup}: {setup: FeatureNodeData}) {
  const [step,setStep] = useState<typeof steps[number]>('Geometry')
  const [quality,setQuality] = useState<Quality>('tier2')
  const [refinement,setRefinement] = useState<1|2>(1)
  const geom = useDocStore(s => {
    let node = s.nodes[setup.inputs[0]]
    while (node && ['MaterialAssign','MaterialGradient'].includes(node.type)) node = s.nodes[node.inputs[0]]
    return node?.type==='PneumaticArm' ? node : null
  })
  const setParam = useDocStore(s=>s.setParam)
  const solve = useDocStore(s=>s.solve?.revisionId===s.revisionId ? s.solve : null)
  const ready = useDocStore(s=>s.status==='connected' && !s.pendingEdits && !projectBusy(s))
  const error = useDocStore(s=>s.errorMessage)
  const tip = solve?.armPrediction?.tip
  return <>
    <section className="workspace-intro"><div><h1>Three-chamber arm</h1>
      <p>Edit the arm, choose a pressure for each chamber and compare its tip position with a specimen.</p></div></section>
    <nav className="workspace-panel-tabs" aria-label="Arm workflow">{steps.map(name=><button key={name} aria-pressed={step===name} onClick={()=>setStep(name)}>{name}</button>)}</nav>
    <main className="workspace-layout">
      <section className="workspace-preview"><div className="workspace-preview-heading"><h2>{step==='Simulate' && solve ? 'Structural result' : 'Arm geometry'}</h2>
        <button onClick={()=>useDocStore.getState().fitView()}>Fit model</button></div>
        <div className="viewport-wrap"><Viewport nominal={step!=='Simulate'}/></div><p className="workspace-view-hint">Drag to rotate · Scroll to zoom</p>
      </section>
      <section className="workspace-controls arm-controls"><h2>{step}</h2>
        {step==='Geometry' && geom && <PneumaticArmParams node={geom} setParam={(key,value,commit)=>setParam(geom.id,key,value,commit)}/>}
        {step==='Pressure & payload' && <ArmSetupParams guided node={setup} setParam={(key,value,commit)=>setParam(setup.id,key,value,commit)}/>}
        {step==='Simulate' && <><label>Solve tier <select value={quality} onChange={e=>setQuality(e.target.value as Quality)}>
          <option value="preview">Preview</option><option value="tier2">Hyperelastic reference</option><option value="tier2_p2">Quadratic reference</option></select></label>
          {quality==='tier2' && <label>Arm mesh <select value={refinement} onChange={e=>setRefinement(Number(e.target.value) as 1|2)}>
            <option value={1}>Coarse</option><option value={2}>Refined</option></select></label>}
          <button disabled={!ready} onClick={()=>useDocStore.getState().requestSolve(quality,quality==='tier2'?refinement:undefined)}>Run structural solve</button>
          {solve && <p>{solve.quality} · {solve.converged?'converged':'unconverged'} · {solve.steps} iterations</p>}
          {tip?.status==='computed' && <p>Predicted tip X, Y, Z <strong>{tip.predicted_mm.map(x=>x.toFixed(2)).join(', ')} mm</strong></p>}
          {tip?.status==='unavailable' && <p>{tip.reason}</p>}
          {solve?.notes?.length ? <details><summary>Solver warnings ({solve.notes.length})</summary>{solve.notes.map((n,i)=><p key={i}>{n}</p>)}</details> : null}
        </>}
        {step==='Fabricate' && <ArmBench guided/>}
        {step==='Measure & control' && <ArmExperiment guided/>}
        {error && <p role="alert">{error}</p>}
      </section>
    </main>
  </>
}
