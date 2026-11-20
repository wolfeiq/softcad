/** Real revision-panel handlers with persistent hooks and controlled HTTP timing. */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { setImmediate as nextTick } from 'node:timers/promises'
import ts from 'typescript'
import { projectBusy } from './src/store.ts'

const require = createRequire(import.meta.url)
const source = readFileSync(new URL('./src/components/RevisionHistoryPanel.tsx', import.meta.url), 'utf8')
const appSource = readFileSync(new URL('./src/App.tsx', import.meta.url), 'utf8')
const revision = (id = 'checkpoint-one', patch = {}) => ({ id, name: `Saved ${id}`, created_at: '2026-10-15T10:00:00Z',
  source_revision_id: `input-for-${id}`, automatic: false, ...patch })
const first = revision(), second = revision('checkpoint-two', { automatic: true })
const state = (patch = {}) => ({ projectId: 'project-A', revisionId: 'input-A', documentEpoch: 1,
  status: 'connected', pendingEdits: 0, projectJob: null, pendingJob: null,
  solving: false, animating: false, analysisRunning: false, errorMessage: null,
  restoreRevision: () => true, ...patch })
const comparison = (base = first.id, target = 'current', patch = {}) => ({ revision_id: 'input-A',
  base: revision(base), target: target === 'current' ? { id: 'current', name: 'Current design', source_revision_id: 'input-A' } : revision(target),
  changes: [{ path: '/brief/depth_m', before_present: true, after_present: true, before: 1, after: 2 }], ...patch })
const deferred = () => { let resolve, reject; const promise = new Promise((yes, no) => { resolve = yes; reject = no }); return { promise, resolve, reject } }

function harness(snapshot = state(), overrides = {}, mutate) {
  const slots = []
  let index = 0, effects = [], tree
  const host = { state: snapshot, latest: null, tree: () => tree }
  const same = (a, b) => a && b && a.length === b.length && a.every((value, i) => Object.is(value, b[i]))
  const react = {
    useState(initial) {
      const at = index++
      if (!(at in slots)) slots[at] = { value: typeof initial === 'function' ? initial() : initial }
      return [slots[at].value, value => { slots[at].value = typeof value === 'function' ? value(slots[at].value) : value }]
    },
    useRef(initial) { const at = index++; if (!(at in slots)) slots[at] = { current: initial }; return slots[at] },
    useEffect(effect, dependencies) {
      const at = index++
      if (!slots[at] || !same(slots[at].dependencies, dependencies)) {
        const previous = slots[at]
        slots[at] = { dependencies }
        effects.push(() => { previous?.cleanup?.(); slots[at].cleanup = effect() })
      }
    },
  }
  const api = {
    listRevisions: async () => ({ revision_id: host.state.revisionId, revisions: [first, second] }),
    saveRevision: async (_pid, name, identity) => revision('new-checkpoint', { name, source_revision_id: identity }),
    compareRevisions: async (_pid, base, target) => comparison(base, target, { revision_id: host.state.revisionId }),
    revisionSourceUrl: (pid, id) => `/projects/${pid}/revisions/${id}/source`,
    ...overrides,
  }
  const useDocStore = Object.assign(selector => selector(host.state), { getState: () => host.latest ?? host.state })
  const dependencies = id => id === 'react' ? react : id === '../store' ? { useDocStore, projectBusy }
    : id === '../api' ? api : require(id)
  const exports = {}
  const changed = mutate ? mutate(source) : source
  if (mutate) assert.notEqual(changed, source, 'mutation must change the actual component source')
  new Function('require', 'exports', ts.transpileModule(changed, { compilerOptions: {
    jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
  } }).outputText)(dependencies, exports)
  host.render = () => { index = 0; effects = []; tree = exports.default(); for (const effect of effects) effect(); return tree }
  host.settle = async () => { for (let i = 0; i < 4; i++) { await nextTick(); host.render() }; return tree }
  host.close = () => { for (const slot of slots) slot?.cleanup?.() }
  host.render()
  return host
}

function elements(tree) {
  if (Array.isArray(tree)) return tree.flatMap(elements)
  if (!tree || typeof tree !== 'object' || !tree.props) return []
  return [tree, ...elements(tree.props.children)]
}
function text(tree) {
  if (Array.isArray(tree)) return tree.map(text).join('')
  if (typeof tree === 'string' || typeof tree === 'number') return String(tree)
  return tree?.props ? text(tree.props.children) : ''
}
function find(tree, type, predicate = () => true) {
  const found = elements(tree).find(element => element.type === type && predicate(element))
  assert.ok(found, `missing ${type}`)
  return found
}
const button = (host, label) => find(host.tree(), 'button', element => text(element) === label)
function control(host, label, type) {
  const row = find(host.tree(), 'label', element => {
    const children = Array.isArray(element.props.children) ? element.props.children : [element.props.children]
    return children.some(child => child?.type === 'span' && text(child) === label)
  })
  return find(row, type)
}
function change(host, label, type, value) { control(host, label, type).props.onChange({ target: { value } }); host.render() }
async function compare(host) { await button(host, 'Compare selected revisions').props.onClick(); await host.settle() }

function appPanelKeys(mutate) {
  const slots = []
  let index = 0
  let snapshot = state({ order: [], mesh: null, analysis: null, undo() {}, redo() {}, fitView() {}, connect() {}, disconnect() {} })
  const react = {
    useState(initial) {
      const at = index++
      if (!(at in slots)) slots[at] = typeof initial === 'function' ? initial() : initial
      return [slots[at], value => { slots[at] = typeof value === 'function' ? value(slots[at]) : value }]
    },
    useRef(initial) { const at = index++; if (!(at in slots)) slots[at] = { current: initial }; return slots[at] },
    // Inspect App's actual element siblings without starting bootstrap HTTP or WebGL children.
    useEffect() {},
  }
  const components = { DesignBriefPanel: () => null, RevisionHistoryPanel: () => null }
  const dependencies = id => id === 'react' ? react : id === './store' ? { useDocStore: selector => selector(snapshot), projectBusy }
    : id === './api' || id.endsWith('.css') ? {} : id === './swimmerAnalysis' ? { SWIMMER_ANALYSES: [] }
      // Preserve an ES module default export under TypeScript's CommonJS import interop.
      : id.startsWith('./components/') ? { __esModule: true, default: components[id.slice('./components/'.length)] ?? (() => null) } : require(id)
  const input = mutate ? mutate(appSource) : appSource
  if (mutate) assert.notEqual(input, appSource, 'mutation must change the actual App source')
  const exports = {}
  new Function('require', 'exports', ts.transpileModule(input, { compilerOptions: {
    jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
  } }).outputText)(dependencies, exports)
  const render = () => { index = 0; return exports.default() }
  const inspect = tree => {
    const records = find(tree, 'div', item => item.props.className === 'workspace-records-grid')
    const siblings = records.props.children.filter(child => child && typeof child === 'object')
    const brief = siblings.filter(child => child.type === components.DesignBriefPanel)
    const history = siblings.filter(child => child.type === components.RevisionHistoryPanel)
    assert.equal(brief.length, 1, 'App must expose one brief panel in the shared workspace')
    assert.equal(history.length, 1, 'App must expose one history panel in the shared workspace')
    const keys = siblings.map(child => child.key).filter(key => key !== null)
    assert.equal(new Set(keys).size, keys.length, 'App siblings have duplicate React keys, which can retain duplicate panels')
    return [brief[0].key, history[0].key]
  }
  let tree = render()
  const initial = inspect(tree)
  snapshot = { ...snapshot, revisionId: 'updated-input-A', documentEpoch: 2 }
  assert.deepEqual(inspect(render()), initial, 'input edits must preserve each panel instance within the same project')
  find(tree, 'button', item => text(item) === 'All tools / Advanced CAD').props.onClick()
  tree = render()
  assert.deepEqual(inspect(tree), initial, 'both panels must remain available with stable keys in the advanced workspace')
  snapshot = { ...snapshot, projectId: 'project-B', revisionId: 'input-B', documentEpoch: 3 }
  const switched = inspect(render())
  assert.ok(switched.every((key, at) => key !== initial[at]), 'project switches must remount both project-bound panels')
  snapshot = { ...snapshot, projectId: null, revisionId: null, status: 'disconnected' }
  inspect(render())
}

let checks = 0
async function check(name, run) { await run(); checks++; console.log('ok    ' + name) }

await check('saving a named checkpoint sends current identity, retains results and refreshes immutable checkpoint metadata', async () => {
  const saves = [], restores = []
  const result = { kind: 'waterline', revision_id: 'input-A' }
  let entries = []
  const host = harness(state({ analysis: result, restoreRevision: (...args) => restores.push(args) }), {
    listRevisions: async () => ({ revision_id: 'input-A', revisions: entries }),
    saveRevision: async (...args) => {
      saves.push(args)
      const saved = revision('new-checkpoint', { name: args[1], source_revision_id: args[2] })
      entries = [saved]
      return saved
    },
  })
  try {
    await host.settle()
    assert.match(text(host.tree()), /No saved checkpoints yet/)
    change(host, 'Checkpoint name', 'input', '  Wider hull  ')
    await button(host, 'Save current as checkpoint').props.onClick()
    await host.settle()
    assert.deepEqual(saves, [['project-A', 'Wider hull', 'input-A']])
    assert.equal(host.state.analysis, result)
    assert.equal(host.state.revisionId, 'input-A')
    assert.deepEqual(restores, [])
    assert.match(text(host.tree()), /current design and its results are unchanged/)
    assert.match(text(host.tree()), /Checkpoint ID: new-checkpoint/)
    assert.match(text(host.tree()), /Saved input revision: input-A/)
    assert.equal(find(host.tree(), 'a', item => text(item) === 'Download selected checkpoint JSON').props.href,
      '/projects/project-A/revisions/new-checkpoint/source')
  } finally { host.close() }
})

await check('save refuses stale identities and names with C0 or C1 control characters', async () => {
  const saves = []
  const host = harness(state(), { saveRevision: async (...args) => { saves.push(args); return revision('wrong', { source_revision_id: 'input-B' }) } })
  try {
    await host.settle()
    change(host, 'Checkpoint name', 'input', 'Save this')
    host.latest = { ...host.state, revisionId: 'input-B', documentEpoch: 2 }
    await button(host, 'Save current as checkpoint').props.onClick()
    assert.deepEqual(saves, [])
    host.latest = null
    await button(host, 'Save current as checkpoint').props.onClick()
    await host.settle()
    assert.equal(saves.length, 1)
    assert.match(text(host.tree()), /does not match the requested input revision/)
    assert.doesNotMatch(text(host.tree()), /Saved “wrong”/)
    for (const name of ['\tAt the edge', 'C0\u001finside', 'Delete\u007f', 'C1\u0080inside', 'C1\u009f']) {
      change(host, 'Checkpoint name', 'input', name)
      await button(host, 'Save current as checkpoint').props.onClick()
      await host.settle()
      assert.equal(saves.length, 1, 'checkpoint names containing control characters must not reach the API')
      assert.match(text(host.tree()), /name without control characters/)
    }
  } finally { host.close() }
})

async function lateList(mutate) {
  const old = deferred()
  const host = harness(state(), { listRevisions: pid => pid === 'project-A' ? old.promise
    : Promise.resolve({ revision_id: 'input-B', revisions: [revision('only-project-B')] }) }, mutate)
  try {
    host.state = { ...host.state, projectId: 'project-B', revisionId: 'input-B', documentEpoch: 2 }
    host.render()
    await host.settle()
    old.resolve({ revision_id: 'input-A', revisions: [revision('only-project-A')] })
    await host.settle()
    assert.match(text(host.tree()), /only-project-B/, 'old project list replaced the current project history')
    assert.doesNotMatch(text(host.tree()), /only-project-A/)
  } finally { host.close() }
}
await check('late history from a previous project cannot replace the current list', () => lateList())

await check('late save completion cannot switch selection or notify in another project', async () => {
  const old = deferred()
  const host = harness(state(), { saveRevision: () => old.promise })
  try {
    await host.settle()
    change(host, 'Checkpoint name', 'input', 'From A')
    const pending = button(host, 'Save current as checkpoint').props.onClick()
    host.state = { ...host.state, projectId: 'project-B', revisionId: 'input-B', documentEpoch: 2 }
    host.render()
    await host.settle()
    old.resolve(revision('old-save', { name: 'From A', source_revision_id: 'input-A' }))
    await pending
    await host.settle()
    assert.doesNotMatch(text(host.tree()), /Saved “From A”|old-save/)
    assert.equal(control(host, 'Checkpoint name', 'input').props.value, '')
  } finally { host.close() }
})

async function lateComparison(mutate) {
  const old = deferred()
  const host = harness(state(), { compareRevisions: () => old.promise }, mutate)
  try {
    await host.settle()
    const pending = button(host, 'Compare selected revisions').props.onClick()
    host.state = { ...host.state, revisionId: 'input-B', documentEpoch: 2 }
    host.render()
    old.resolve(comparison())
    await pending
    await host.settle()
    assert.equal(elements(host.tree()).filter(item => item.props['aria-label'] === 'Revision comparison').length, 0,
      'an obsolete comparison response was accepted')
  } finally { host.close() }
}
await check('comparison finishing after an edit is discarded', () => lateComparison())

await check('changing selection discards an older comparison even when it completes last', async () => {
  const old = deferred()
  const host = harness(state(), { compareRevisions: (_pid, base, target) => base === first.id ? old.promise : Promise.resolve(comparison(base, target)) })
  try {
    await host.settle()
    const pending = button(host, 'Compare selected revisions').props.onClick()
    change(host, 'Saved checkpoint', 'select', second.id)
    await compare(host)
    old.resolve(comparison())
    await pending
    await host.settle()
    assert.equal(text(find(host.tree(), 'h3')), `${second.name} → Current design`)
    assert.match(text(host.tree()), /Automatic backup before a restore/)
  } finally { host.close() }
})

async function staleRestore(mutate, crossProject = false) {
  const writes = []
  const host = harness(state({ restoreRevision: (...args) => { writes.push(args); return true } }), {}, mutate)
  try {
    await host.settle()
    await compare(host)
    const restore = button(host, 'Restore selected checkpoint')
    assert.equal(restore.props.disabled, false)
    host.latest = { ...host.state, projectId: crossProject ? 'project-B' : 'project-A', revisionId: 'input-B', documentEpoch: 2 }
    restore.props.onClick()
    assert.deepEqual(writes, [], 'stale rendered Restore replaced a newer/current foreign design')
  } finally { host.close() }
}
await check('restore checks latest identity at click time and cannot cross projects', async () => { await staleRestore(); await staleRestore(undefined, true) })

await check('a visible comparison becomes stale after edits and restore sends the checkpoint with its reviewed current identity', async () => {
  const writes = []
  let host
  host = harness(state({ restoreRevision: (...args) => {
    writes.push(args)
    host.state = { ...host.state, pendingEdits: 1, documentEpoch: 2 }
    return true
  } }))
  try {
    await host.settle()
    await compare(host)
    assert.match(text(host.tree()), /server saves an automatic checkpoint of the current design inputs/)
    assert.match(text(host.tree()), /original saved checkpoint is kept/)
    button(host, 'Restore selected checkpoint').props.onClick()
    host.render()
    assert.deepEqual(writes, [[first.id, 'input-A']])
    assert.equal(button(host, 'Restoring checkpoint…').props.disabled, true)
    host.state = { ...host.state, pendingEdits: 0, revisionId: 'restored-fresh-input' }
    await host.settle()
    assert.match(text(host.tree()), /comparison is outdated/)
    assert.equal(button(host, 'Restore selected checkpoint').props.disabled, true)
    assert.match(text(host.tree()), /current design has updated/)
  } finally { host.close() }
})

await check('full differences distinguish missing and null, retain long arrays, and require a current-design comparison for restore', async () => {
  const values = Array.from({ length: 160 }, (_, index) => index)
  const host = harness(state(), { compareRevisions: async (_pid, base, target) => comparison(base, target, {
    changes: [
      { path: '/nodes/body/params/points', before_present: true, after_present: true, before: values, after: [...values, 160] },
      { path: '/brief/notes', before_present: false, after_present: true, before: null, after: null },
    ],
  }) })
  try {
    await host.settle()
    change(host, 'Compare with', 'select', second.id)
    await compare(host)
    const rendered = text(host.tree())
    assert.ok(rendered.includes(JSON.stringify(values, null, 2)))
    assert.ok(rendered.includes(JSON.stringify([...values, 160], null, 2)))
    assert.match(rendered, /\/nodes\/body\/params\/points/)
    const valuesInCells = elements(host.tree()).filter(item => item.type === 'pre').map(text)
    assert.ok(valuesInCells.includes('Not present'))
    assert.ok(valuesInCells.includes('null'))
    assert.equal(button(host, 'Restore selected checkpoint').props.disabled, true)
    assert.match(rendered, /Compare with Current design to review what will be replaced/)
  } finally { host.close() }
})

await check('unavailable history offers retry and original source; pending, busy and disconnected states disable writes', async () => {
  let fail = true
  const host = harness(state(), { listRevisions: async () => {
    if (fail) throw new Error('Unsupported saved history schema')
    return { revision_id: 'input-A', revisions: [first] }
  } })
  try {
    await host.settle()
    assert.match(text(host.tree()), /Unsupported saved history schema/)
    assert.equal(find(host.tree(), 'a').props.href, '/projects/project-A/source')
    fail = false
    button(host, 'Refresh history').props.onClick()
    await host.settle()
    change(host, 'Checkpoint name', 'input', 'Ready')
    await compare(host)
    for (const patch of [{ pendingEdits: 1 }, { projectJob: { id: 'foreign', state: 'running' } }, { status: 'disconnected' }]) {
      host.state = { ...state(), ...patch }
      host.render()
      assert.equal(button(host, 'Save current as checkpoint').props.disabled, true)
      assert.equal(button(host, 'Restore selected checkpoint').props.disabled, true)
    }
  } finally { host.close() }
})

await check('actual App gives brief and history distinct sibling keys in both workspaces and across project updates', () => appPanelKeys())

function mutation(from, to) {
  assert.ok(source.includes(from), 'mutation anchor must exist before checking expected failure')
  return input => input.replace(from, to)
}
await check('removing the latest restore guard fails the render-to-click regression', async () => {
  const mutate = mutation('!current(displayed.context) || projectBusy(latest)', 'projectBusy(latest)')
  await assert.rejects(() => staleRestore(mutate), /stale rendered Restore/)
})
await check('accepting an obsolete comparison fails the stale-response regression', async () => {
  const mutate = mutation('if (ticket !== compareRequest.current || !current(captured)) return', 'if (false) return')
  await assert.rejects(() => lateComparison(mutate), /obsolete comparison response/)
})
await check('accepting a prior project list fails project-isolation regression', async () => {
  const mutate = mutation('if (ticket !== listRequest.current || !current(captured)) return', 'if (false) return')
  await assert.rejects(() => lateList(mutate), /old project list/)
})

await check('reusing the brief panel key fails the actual App integration regression', () => {
  const from = "key={`revisions:${projectId ?? selectedProject ?? 'none'}`}"
  const to = "key={`brief:${projectId ?? selectedProject ?? 'none'}`}"
  assert.ok(appSource.includes(from), 'App key mutation anchor must exist')
  assert.throws(() => appPanelKeys(input => input.replace(from, to)), /duplicate React keys/)
})

console.log(`Revision history UI: ${checks} checks passed (including four detected mutations)`)
