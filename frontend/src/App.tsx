import { useEffect, useState } from 'react'
import './App.css'
import { createProject, listProjects } from './api'
import { useDocStore } from './store'
import type { ProjectSummary } from './types'
import Toolbar from './components/Toolbar'
import DescribePanel from './components/DescribePanel'
import FeatureTreePanel from './components/FeatureTreePanel'
import ParamPanel from './components/ParamPanel'
import SweepPanel from './components/SweepPanel'
import SwimmerPanel from './components/SwimmerPanel'
import Viewport from './components/Viewport'
import StiffnessLegend from './components/StiffnessLegend'
import Transport from './components/Transport'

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
        await createProject('swimmer hull', 'swimmer')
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
  const [bootAttempt, setBootAttempt] = useState(0)
  const projectId = useDocStore((s) => s.projectId)
  const connect = useDocStore((s) => s.connect)
  const disconnect = useDocStore((s) => s.disconnect)

  useEffect(() => {
    let cancelled = false
    ensureProjectExists().then((list) => {
      if (cancelled) return
      setProjectError(null)
      setProjects(list)
      connect(list[0].id)
    }).catch((error) => {
      if (!cancelled) setProjectError(String(error.message ?? error))
    })
    return () => {
      cancelled = true
      disconnect()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bootAttempt])

  async function handleNewProject() {
    const name = window.prompt('Project name?', 'untitled')
    if (name === null) return
    await handleCreateProject(name.trim() || 'untitled')
  }

  async function handleCreateProject(name: string, seed?: string) {
    if (creating) return
    setCreating(true)
    setProjectError(null)
    try {
      const project = await createProject(name, seed)
      setProjects(await listProjects())
      connect(project.id)
    } catch (error) {
      setProjectError(error instanceof Error ? error.message : String(error))
    } finally {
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
    if (id) connect(id)
  }

  // Stage 1 hands back a project id, so the list has to be refetched before
  // connecting -- otherwise the new design exists on the server and is missing
  // from the switcher, which reads as the create having failed.
  async function handleDescribed(id: string) {
    setProjects(await listProjects())
    connect(id)
  }

  return (
    <div className="app">
      <Toolbar projects={projects} onNewProject={handleNewProject} onSwitchProject={handleSwitchProject} />
      {projectError && <div className="project-error" role="alert">
        Could not load or create the project: {projectError}
        {!projects.length && <button onClick={() => setBootAttempt((attempt) => attempt + 1)}>Retry</button>}
      </div>}
      <div className="main">
        <div className="left-column">
          <DescribePanel onCreated={handleDescribed} />
          <FeatureTreePanel />
        </div>
        <div className="viewport-wrap">
          <Viewport />
          <StiffnessLegend />
          <Transport />
        </div>
        <div className="right-rail">
          <SwimmerPanel key={projectId} creating={creating} onCreateSwimmer={handleNewSwimmer} />
          <ParamPanel />
          <SweepPanel />
        </div>
      </div>
    </div>
  )
}
