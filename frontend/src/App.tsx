import { useEffect, useRef, useState } from 'react'
import './App.css'
import './workspace.css'
import './productTheme.css'
import { createProject, listProjects } from './api'
import { projectBusy, useDocStore } from './store'
import type { ProjectSummary } from './types'
import Toolbar from './components/Toolbar'
import DescribePanel from './components/DescribePanel'
import FeatureTreePanel from './components/FeatureTreePanel'
import ParamPanel from './components/ParamPanel'
import SweepPanel from './components/SweepPanel'
import RodPanel from './components/RodPanel'
import SwimmerPanel from './components/SwimmerPanel'
import Viewport from './components/Viewport'
import { MoldGuideControls } from './components/MoldConstructionGuides'
import StiffnessLegend from './components/StiffnessLegend'
import Transport from './components/Transport'
import GuidedModelPanel from './components/GuidedModelPanel'
import ProjectJobStatus from './components/ProjectJobStatus'
import DesignBriefPanel from './components/DesignBriefPanel'
import RevisionHistoryPanel from './components/RevisionHistoryPanel'
import VariantPanel from './components/VariantPanel'
import MaterialBatchPanel from './components/MaterialBatchPanel'
import NominalObjExport from './components/NominalObjExport'
import ArmWorkspace from './components/ArmWorkspace'
import { SWIMMER_ANALYSES } from './swimmerAnalysis'

const PROJECT_KEY = 'softcad.lastProject'
function rememberedProject() {
  try { return localStorage.getItem(PROJECT_KEY) } catch { return null }
}
function rememberProject(id: string) {
  try { localStorage.setItem(PROJECT_KEY, id) } catch { /* Storage is optional. */ }
}

// Module-level, not component state: React 18 StrictMode dev-mounts every
// effect twice, and both invocations' async work can interleave before
// either sees the other's result — a per-render `cancelled` flag stops a
// discarded invocation from acting on stale data, but doesn't stop two
// invocations from both racing past an empty `listProjects()` and each
// seeding a duplicate project. Caching the bootstrap promise at module
// scope means every invocation (across remounts, not just within one)
// awaits the same in-flight/completed call instead of starting a new one.
let bootstrapPromise: Promise<ProjectSummary[]> | null = null

async function ensureProjectExists(): Promise<ProjectSummary[]> {
  if (!bootstrapPromise) {
    bootstrapPromise = (async () => {
      let list = await listProjects()
      if (list.length === 0) {
        await createProject('pneumatic arm', 'pneumatic_arm')
        list = await listProjects()
      }
      return list
    })().catch((error) => {
      bootstrapPromise = null
      throw error
    })
  }
  return bootstrapPromise
}

export default function App() {
  const [projects, setProjects] = useState<ProjectSummary[]>([])
  const [projectError, setProjectError] = useState<string | null>(null)
  const [creating, setCreating] = useState(false)
  const creationInFlight = useRef(false)
  const [newProjectOpen, setNewProjectOpen] = useState(false)
  const [newProjectName, setNewProjectName] = useState('untitled')
  const [projectNotice, setProjectNotice] = useState<string | null>(null)
  const projectNameInput = useRef<HTMLInputElement>(null)
  const [bootAttempt, setBootAttempt] = useState(0)
  const [workspace, setWorkspace] = useState<'guided' | 'advanced'>('guided')
  const [step, setStep] = useState<'model' | 'setup' | 'results'>('model')
  const [help, setHelp] = useState(false)
  const [advancedTab, setAdvancedTab] = useState<'features' | 'parameters' | 'flotation' | 'sweep' | 'rod' | 'describe'>('features')
  const [selectedProject, setSelectedProject] = useState<string | null>(rememberedProject)
  const bodyRef = useRef<HTMLDivElement>(null)
  const projectId = useDocStore((s) => s.projectId)
  const status = useDocStore((s) => s.status)
  const featureCount = useDocStore((s) => s.order.length)
  const armRoot = useDocStore(s => s.rootId && s.nodes[s.rootId]?.type === 'ArmSetup' ? s.nodes[s.rootId] : null)
  const mesh = useDocStore((s) => s.mesh)
  const analysis = useDocStore((s) => s.analysis)
  const busy = useDocStore(projectBusy)
  const errorMessage = useDocStore((s) => s.errorMessage)
  const undo = useDocStore((s) => s.undo)
  const redo = useDocStore((s) => s.redo)
  const fitView = useDocStore((s) => s.fitView)
  const hasResult = analysis && SWIMMER_ANALYSES.some((item) => item.kind === analysis.kind)
  const connect = useDocStore((s) => s.connect)
  const disconnect = useDocStore((s) => s.disconnect)
  const unavailableProject = projects.find((project) => project.id === selectedProject && project.load_error)

  useEffect(() => { bodyRef.current?.scrollTo({ top: 0 }) }, [step, workspace, projectId])

  useEffect(() => {
    let cancelled = false
    ensureProjectExists().then((list) => {
      if (cancelled) return
      setProjectError(null)
      setProjects(list)
      const saved = rememberedProject()
      const project = list.find((project) => project.id === saved) ?? list.find((project) => !project.load_error) ?? list[0]
      const id = project.id
      rememberProject(id)
      setSelectedProject(id)
      if (project.load_error) disconnect()
      else connect(id)
    }).catch((error) => {
      if (!cancelled) setProjectError(String(error.message ?? error))
    })
    return () => {
      cancelled = true
      disconnect()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bootAttempt])

  useEffect(() => {
    if (newProjectOpen) projectNameInput.current?.focus()
  }, [newProjectOpen])

  function handleNewProject() {
    if (creationInFlight.current) return
    setProjectError(null)
    setProjectNotice(null)
    setNewProjectOpen(true)
  }

  function cancelNewProject() {
    if (creationInFlight.current) return
    setNewProjectOpen(false)
    setNewProjectName('untitled')
    setProjectError(null)
  }

  async function handleCreateProject(name: string, seed?: string) {
    if (creationInFlight.current) return
    creationInFlight.current = true
    setCreating(true)
    setProjectError(null)
    setProjectNotice(null)
    try {
      const project = await createProject(name, seed)
      // Creation has succeeded even if a subsequent list refresh fails.
      setProjects((current) => [...current.filter((item) => item.id !== project.id), project])
      rememberProject(project.id)
      setSelectedProject(project.id)
      if (seed === 'pneumatic_arm') setWorkspace('guided')
      setStep('model')
      connect(project.id)
      setNewProjectOpen(false)
      setNewProjectName('untitled')
      try {
        const refreshed = await listProjects()
        setProjects([...refreshed.filter((item) => item.id !== project.id), project])
      } catch {
        setProjectNotice(`Created ${project.name}. The project list could not refresh; your new design is open. Reload to refresh the other saved projects.`)
      }
    } catch (error) {
      setProjectError(error instanceof Error ? error.message : String(error))
    } finally {
      creationInFlight.current = false
      setCreating(false)
    }
  }

  function handleNewSwimmer() {
    let name = 'swimmer hull'
    for (let suffix = 2; projects.some((project) => project.name === name); suffix++) {
      name = `swimmer hull ${suffix}`
    }
    return handleCreateProject(name, 'swimmer')
  }

  function handleSwitchProject(id: string) {
    if (id) {
      rememberProject(id)
      setSelectedProject(id)
      setStep('model')
      if (projects.find((project) => project.id === id)?.load_error) disconnect()
      else connect(id)
    }
  }

  // Stage 1 hands back a project id, so the list has to be refetched before
  // connecting -- otherwise the new design exists on the server and is missing
  // from the switcher, which reads as the create having failed.
  async function handleDescribed(id: string) {
    setProjects(await listProjects())
    rememberProject(id)
    setSelectedProject(id)
    connect(id)
  }

  return (
    <div className={`app workspace-app workspace-${workspace}`}>
      <header className="workspace-header">
        <a className="workspace-brand" href="#" onClick={(event) => { event.preventDefault(); setWorkspace('guided'); setStep('model') }} aria-label="Softcad home"><span aria-hidden="true">✳</span> softcad</a>
        <label className="workspace-project"><span className="sr-only">Project</span>
          <select aria-label="Project" value={projectId ?? selectedProject ?? ''} disabled={creating || !projects.length} onChange={(event) => handleSwitchProject(event.target.value)}>
            {!projects.length && <option value="">Loading projects…</option>}
            {projects.map((project) => <option key={project.id} value={project.id}>{project.name}{project.load_error ? ' — unavailable' : ''}</option>)}
          </select>
        </label>
        <div className="workspace-history">
          <button onClick={undo} disabled={status !== 'connected' || busy} title="Undo the last model edit">Undo</button>
          <button onClick={redo} disabled={status !== 'connected' || busy} title="Redo a model edit">Redo</button>
        </div>
        <span className={`workspace-connection-label connection-${status}`} role="status"><span aria-hidden="true" />{status === 'connected' ? 'Connected' : status === 'connecting' ? 'Connecting' : 'Disconnected'}</span>
        <button className="workspace-help-toggle" aria-expanded={help} aria-controls="workspace-help" onClick={() => setHelp(!help)}>How to use</button>
        <button className="workspace-mode" onClick={() => setWorkspace(workspace === 'guided' ? 'advanced' : 'guided')}>{workspace === 'guided' ? 'All tools / Advanced CAD' : 'Guided workspace'}</button>
      </header>
      {projectError && <div className="project-error" role="alert">
        Could not load or create the project: {projectError}
        {!projects.length && <button onClick={() => setBootAttempt((attempt) => attempt + 1)}>Retry</button>}
      </div>}
      {projectNotice && <p className="workspace-project-notice" role="status">{projectNotice}</p>}
      {newProjectOpen && <form className="workspace-new-project" aria-label="Create a blank design"
        onSubmit={(event) => { event.preventDefault(); void handleCreateProject(newProjectName.trim() || 'untitled') }}
        onKeyDown={(event) => { if (event.key === 'Escape') { event.preventDefault(); cancelNewProject() } }}>
        <label htmlFor="new-project-name">New design name</label>
        <input ref={projectNameInput} id="new-project-name" value={newProjectName}
          disabled={creating} onChange={(event) => setNewProjectName(event.target.value)} />
        <button type="submit" disabled={creating}>{creating ? 'Creating…' : 'Create blank design'}</button>
        <button type="button" disabled={creating} onClick={cancelNewProject}>Cancel</button>
      </form>}
      {unavailableProject && <div className="workspace-recovery" role="alert">
        <strong>This saved project could not be opened: {unavailableProject.name}</strong>
        <p>{unavailableProject.load_error}</p>
        <p>The saved source has been preserved. Choose another project above, or download the original source for recovery.</p>
        {unavailableProject.recovery_url && <a href={unavailableProject.recovery_url} download>Download original project source</a>}
      </div>}
      {status !== 'connected' && !unavailableProject && <div className="workspace-connection" role="status">
        {status === 'connecting' ? 'Connecting to your design…' : 'The design is disconnected. Reconnect to edit or run a check.'}
        {status !== 'connecting' && selectedProject && <button onClick={() => connect(selectedProject)}>Reconnect</button>}
      </div>}
      <ProjectJobStatus />
      <div className="workspace-arm-start">
        {armRoot && <button disabled={creating || busy || status!=='connected'} onClick={handleNewSwimmer}>+ New swimmer</button>}
        <span>{armRoot ? 'Set chamber pressures, then open Simulate to inspect the structural result.' : 'Build a soft arm with three independent pressure chambers.'}</span>
        {armRoot && <button onClick={() => {
          useDocStore.getState().selectNode(armRoot.id); setWorkspace('advanced'); setAdvancedTab('parameters')
        }}>Set pressures &amp; payload</button>}
        <button disabled={creating || busy || status !== 'connected'} onClick={() => {
          let name = 'pneumatic arm'
          for (let i = 2; projects.some(p => p.name === name); i++) name = `pneumatic arm ${i}`
          void handleCreateProject(name, 'pneumatic_arm')
        }}>+ New three-chamber arm</button>
      </div>
      <div className="workspace-body" ref={bodyRef}>
        {help && <aside className="workspace-help" id="workspace-help">
          <div><strong>{armRoot?'From an arm design to a positioning trial':'From a shape to a flotation estimate'}</strong><button onClick={() => setHelp(false)} aria-label="Close help">×</button></div>
          {armRoot ? <p>Open Geometry to size the arm, then Pressure &amp; payload to load it. Simulate reports the distal tip. Fabricate exports tooling. In Measure &amp; control, try a numerical study or freeze your physical test plan.</p> : <>
          <ol><li><strong>Model:</strong> start a swimmer and adjust its hull, cavity and material. Dimensions are in millimetres.</li><li><strong>Check flotation:</strong> choose a question and water conditions, then run the check.</li><li><strong>Results:</strong> read the estimate and its limits. Edit the model and run again to compare your design choices.</li></ol>
          <p>The guided checks cover static flotation. They do not simulate swimming or predict speed. Use Advanced CAD for custom geometry, loads and structural solves.</p>
          </>}
        </aside>}
        {workspace === 'guided' && armRoot && <ArmWorkspace key={projectId} setup={armRoot}/>}
        {workspace === 'guided' && !armRoot && <>
          <section className="workspace-intro"><div><p className="workspace-eyebrow">SWIMMER DESIGN</p><h1>Build a body. See how it floats.</h1><p>Start with a hollow hull and tail, then check it in water.</p></div><button className="workspace-new-swimmer" disabled={creating || busy || status !== 'connected'} title="Create a separate swimmer project; keep this design saved" onClick={handleNewSwimmer}>{creating ? 'Creating…' : '+ New swimmer'}</button></section>
          <nav className="workspace-steps" aria-label="Design steps">
            <button aria-current={step === 'model' ? 'step' : undefined} onClick={() => setStep('model')}><span>1</span><div>Model<small>Shape & material</small></div></button>
            <button aria-current={step === 'setup' ? 'step' : undefined} onClick={() => setStep('setup')} disabled={!mesh}><span>2</span><div>Check flotation<small>Choose a question</small></div></button>
            <button aria-current={step === 'results' ? 'step' : undefined} onClick={() => setStep('results')} disabled={!hasResult}><span>3</span><div>Results<small>Read the estimate</small></div></button>
          </nav>
          <main className={`workspace-layout workspace-step-${step}`}>
            <section className="workspace-preview" aria-label="3D model preview">
              <div className="workspace-preview-heading"><div><strong>Your model</strong><span>Undeformed geometry · mm</span></div><button onClick={fitView} disabled={!mesh}>Fit model</button></div>
              <MoldGuideControls nominal />
              <div className="viewport-wrap"><Viewport key="guided" nominal />{!mesh && <div className="workspace-empty"><div><p>{status === 'connected' ? 'Your model will appear here.' : 'Waiting for your design…'}</p>{status === 'connected' && <button className="workspace-new-swimmer" disabled={creating || busy} onClick={handleNewSwimmer}>Start a new swimmer</button>}</div></div>}</div>
              <p className="workspace-view-hint">Drag to rotate <span>·</span> Scroll to zoom <span>·</span> Right-drag to pan</p>
            </section>
            <section className="workspace-controls" aria-label="Current design step">
              {step === 'model' ? <GuidedModelPanel key={projectId} creating={creating} onCreateSwimmer={handleNewSwimmer} onContinue={() => setStep('setup')} onAdvanced={() => setWorkspace('advanced')} /> : <SwimmerPanel key={projectId} view={step} creating={creating} onCreateSwimmer={handleNewSwimmer} onResults={() => setStep('results')} onEditModel={() => setStep('model')} />}
              {step === 'results' && <button className="workspace-secondary" onClick={() => setStep('setup')}>Run another check</button>}
              <NominalObjExport />
            </section>
          </main>
        </>}
        <div hidden={workspace !== 'advanced'}>
          <div className="workspace-advanced-heading"><div><h1>All tools / Advanced CAD</h1><p>Custom shapes, materials, loads, solves, animations and exports.</p></div><button onClick={handleNewProject} disabled={creating}>New blank design</button></div>
          <Toolbar embedded projects={projects} onNewProject={handleNewProject} onSwitchProject={handleSwitchProject} />
          <main className="workspace-layout workspace-advanced-layout">
            <section className="workspace-preview" aria-label="CAD viewport"><div className="workspace-preview-heading"><div><strong>Design & simulation</strong><span>{featureCount} features · {status}</span></div><button onClick={fitView} disabled={!mesh}>Fit model</button></div><MoldGuideControls /><div className="viewport-wrap">{workspace === 'advanced' && <Viewport key="advanced" />}<StiffnessLegend /><Transport /></div><p className="workspace-view-hint">Drag to rotate · Scroll to zoom · Right-drag to pan</p></section>
            <section className="workspace-controls workspace-advanced-controls">
              <nav className="workspace-panel-tabs" aria-label="CAD panels">{(['features', 'parameters', 'flotation', 'sweep', 'rod', 'describe'] as const).map((tab) => <button key={tab} aria-pressed={advancedTab === tab} onClick={() => setAdvancedTab(tab)}>{{ features: 'Features', parameters: 'Edit & export', flotation: 'Flotation', sweep: 'Analyses & sweeps', rod: 'Rod analysis', describe: 'Describe a design' }[tab]}</button>)}</nav>
              <div hidden={advancedTab !== 'features'}><p className="workspace-panel-hint">Select a feature to edit it. Shape tools above add new features to the design.</p><FeatureTreePanel /><button className="workspace-secondary" onClick={() => setAdvancedTab('parameters')}>Edit selected feature →</button></div>
              <div hidden={advancedTab !== 'parameters'}><ParamPanel /></div>
              <div hidden={advancedTab !== 'flotation'}><SwimmerPanel key={projectId} creating={creating} onCreateSwimmer={handleNewSwimmer} /></div>
              <div hidden={advancedTab !== 'sweep'}><SweepPanel /></div>
              <div hidden={advancedTab !== 'rod'}><RodPanel key={projectId} onEditModel={() => setAdvancedTab('parameters')} /></div>
              <div hidden={advancedTab !== 'describe'}><DescribePanel onCreated={handleDescribed} /></div>
            </section>
          </main>
        </div>
        {workspace === 'advanced' && errorMessage && <p className="workspace-error" role="alert">{errorMessage}</p>}
        {!unavailableProject && <section className="workspace-records" aria-label="Project records">
          <h2>Project records</h2>
          <div className="workspace-records-grid">
            <DesignBriefPanel key={`brief:${projectId ?? selectedProject ?? 'none'}`} />
            <RevisionHistoryPanel key={`revisions:${projectId ?? selectedProject ?? 'none'}`} />
            <VariantPanel key={`variants:${projectId ?? selectedProject ?? 'none'}`} />
            <MaterialBatchPanel key={`materials:${projectId ?? selectedProject ?? 'none'}`} />
          </div>
        </section>}
      </div>
    </div>
  )
}
