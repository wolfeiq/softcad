/** Actual variant-panel handlers and App siblings, with controlled request timing. */
import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { setImmediate as nextTick } from 'node:timers/promises'
import ts from 'typescript'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { projectBusy } from './src/store.ts'

const require = createRequire(import.meta.url)
const source = readFileSync(new URL('./src/components/VariantPanel.tsx', import.meta.url), 'utf8')
const appSource = readFileSync(new URL('./src/App.tsx', import.meta.url), 'utf8')
const variant = (id, head, patch = {}) => ({ id, name: id === 'main' ? 'Main' : `Variant ${id}`, created_at: '2026-10-15T10:00:00Z',
  source_revision_id: 'original-input', source_variant_id: null, source_checkpoint_id: null, head_revision_id: head, ...patch })
const main = variant('main', 'input-A'), alternate = variant('alternate', 'alternate-head', { source_variant_id: 'main' })
const third = variant('third', 'third-head', { source_checkpoint_id: 'checkpoint-one' })
const checkpoint = { id: 'checkpoint-one', name: 'Before widening', created_at: '2026-10-15T09:00:00Z', source_revision_id: 'checkpoint-input', automatic: false }
const state = (patch = {}) => ({ projectId: 'project-A', revisionId: 'input-A', activeVariantId: 'main', variantActivationId: 'activation-A', documentEpoch: 1,
  status: 'connected', pendingEdits: 0, projectJob: null, pendingJob: null, solving: false, animating: false, analysisRunning: false,
  order: [], mesh: null, analysis: null, errorMessage: null, createVariant: () => true, switchVariant: () => true,
  undo() {}, redo() {}, fitView() {}, connect() {}, disconnect() {}, ...patch })
const difference = [{ path: '/brief/depth_m', before_present: true, after_present: true, before: 1, after: 2.5 }]
const comparison = (base = alternate, patch = {}) => ({ revision_id: 'input-A', active_variant_id: 'main', base, target: main, changes: difference, ...patch })
const deferred = () => { let resolve, reject; const promise = new Promise((yes, no) => { resolve = yes; reject = no }); return { promise, resolve, reject } }

function harness(snapshot = state(), overrides = {}, mutate, app = false) {
  const slots = []
  let index = 0, effects = [], tree
  const host = { state: snapshot, latest: null, tree: () => tree, components: {} }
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
    listVariants: async () => ({ revision_id: host.state.revisionId, active_variant_id: host.state.activeVariantId,
      variants: [variant(host.state.activeVariantId, host.state.revisionId), alternate, third].filter((item, at, all) => all.findIndex(other => other.id === item.id) === at) }),
    listRevisions: async () => ({ revision_id: host.state.revisionId, revisions: [checkpoint] }),
    compareVariants: async (_pid, id) => comparison([main, alternate, third].find(item => item.id === id), {
      revision_id: host.state.revisionId, active_variant_id: host.state.activeVariantId, target: variant(host.state.activeVariantId, host.state.revisionId),
    }),
    compareRevisions: async () => ({ revision_id: host.state.revisionId, base: checkpoint,
      target: { id: 'current', name: 'Current design', source_revision_id: host.state.revisionId }, changes: difference }),
    variantSourceUrl: (pid, id, head) => `/projects/${pid}/variants/${id}/source?expected_target_revision_id=${head}`,
    ...overrides,
  }
  const useDocStore = Object.assign(selector => selector(host.state), { getState: () => host.latest ?? host.state })
  const dependencies = id => {
    if (id === 'react') return react
    if (id === '../store' || id === './store') return { useDocStore, projectBusy }
    if (id === '../api' || id === './api') return api
    if (id.endsWith('.css')) return {}
    if (id === './swimmerAnalysis') return { SWIMMER_ANALYSES: [] }
    if (id.startsWith('./components/')) {
      const name = id.slice('./components/'.length)
      host.components[name] ??= () => null
      return { __esModule: true, default: host.components[name] }
    }
    return require(id)
  }
  const original = app ? appSource : source
  const changed = mutate ? mutate(original) : original
  if (mutate) assert.notEqual(changed, original, 'mutation must change the actual source')
  const exports = {}
  new Function('require', 'exports', ts.transpileModule(changed, { compilerOptions: {
    jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
  } }).outputText)(dependencies, exports)
  host.render = () => { index = 0; effects = []; tree = exports.default(); if (!app) for (const effect of effects) effect(); return tree }
  host.settle = async () => { for (let i = 0; i < 4; i++) { await nextTick(); host.render() }; return tree }
  host.close = () => { for (const slot of slots) slot?.cleanup?.() }
  host.render()
  return host
}

function elements(tree) {
  if (Array.isArray(tree)) return tree.flatMap(elements)
  return tree && typeof tree === 'object' && tree.props ? [tree, ...elements(tree.props.children)] : []
}
function text(tree) {
  if (Array.isArray(tree)) return tree.map(text).join('')
  if (typeof tree === 'string' || typeof tree === 'number') return String(tree)
  return tree?.props ? text(tree.props.children) : ''
}
function find(tree, type, predicate = () => true) {
  const found = elements(tree).find(item => item.type === type && predicate(item))
  assert.ok(found, `missing ${type}`)
  return found
}
const button = (host, label) => find(host.tree(), 'button', item => text(item) === label)
function control(host, label, type) {
  const row = find(host.tree(), 'label', item => {
    const children = Array.isArray(item.props.children) ? item.props.children : [item.props.children]
    return children.some(child => child?.type === 'span' && text(child) === label)
  })
  return find(row, type)
}
function change(host, label, type, value) { control(host, label, type).props.onChange({ target: { value } }); host.render() }
async function compare(host) { await button(host, 'Compare selected variant with current design').props.onClick(); await host.settle() }
const hasComparison = host => elements(host.tree()).some(item => item.props['aria-label'] === 'Variant input comparison')
let checks = 0
async function check(name, run) { await run(); checks++; console.log('ok    ' + name) }

await check('saved variants load their active identity, provenance and guarded head download without changing results', async () => {
  const calls = [], result = { kind: 'waterline', revision_id: 'input-A' }
  const host = harness(state({ analysis: result, createVariant: (...args) => calls.push(args), switchVariant: (...args) => calls.push(args) }))
  try {
    await host.settle()
    assert.match(text(host.tree()), /Active variant: Main/)
    assert.match(text(host.tree()), /Current input revision: input-A/)
    assert.match(text(host.tree()), /Saved head input revision: alternate-head/)
    assert.match(text(host.tree()), /Original source input revision: original-input/)
    assert.equal(find(host.tree(), 'a', item => text(item) === 'Download selected variant head JSON').props.href,
      '/projects/project-A/variants/alternate/source?expected_target_revision_id=alternate-head')
    assert.equal(host.state.analysis, result)
    assert.deepEqual(calls, [])
    assert.match(text(host.tree()), /not merged automatically/)
    assert.match(text(host.tree()), /Switching itself is not an Undo step/)
  } finally { host.close() }
})

await check('create from current sends an atomic create-and-switch request and waits for the new document', async () => {
  const writes = []
  let host
  host = harness(state({ createVariant: (...args) => {
    writes.push(args); host.state = { ...host.state, pendingEdits: 1, documentEpoch: 2 }; return true
  } }))
  try {
    await host.settle()
    change(host, 'New variant name', 'input', '  Wider hull  ')
    button(host, 'Create and switch to variant').props.onClick()
    host.render()
    assert.deepEqual(writes, [['Wider hull', 'current', 'input-A']])
    assert.equal(button(host, 'Creating and switching…').props.disabled, true)
    assert.match(text(host.tree()), /outgoing variant is kept/)
    host.state = { ...host.state, pendingEdits: 0, revisionId: 'created-input', activeVariantId: 'created', variantActivationId: 'created-activation' }
    await host.settle()
    assert.match(text(host.tree()), /current design has updated/)
    assert.match(text(host.tree()), /Current input revision: created-input/)
    assert.equal(control(host, 'New variant name', 'input').props.value, '')
  } finally { host.close() }
})

await check('create from checkpoint requires a fresh full comparison and sends the immutable source ID', async () => {
  const writes = [], reads = []
  const host = harness(state({ createVariant: (...args) => { writes.push(args); return true } }), {
    compareRevisions: async (...args) => { reads.push(args); return { revision_id: 'input-A', base: checkpoint,
      target: { id: 'current', name: 'Current design', source_revision_id: 'input-A' }, changes: difference } },
  })
  try {
    await host.settle()
    change(host, 'New variant name', 'input', 'Earlier shape')
    change(host, 'Start variant from', 'select', checkpoint.id)
    assert.equal(button(host, 'Create and switch to variant').props.disabled, true)
    button(host, 'Create and switch to variant').props.onClick()
    assert.deepEqual(writes, [])
    await button(host, 'Review starting checkpoint changes').props.onClick()
    await host.settle()
    assert.deepEqual(reads, [['project-A', checkpoint.id, 'current']])
    assert.match(text(host.tree()), /Before widening → Current design/)
    assert.equal(button(host, 'Create and switch to variant').props.disabled, false)
    button(host, 'Create and switch to variant').props.onClick()
    assert.deepEqual(writes, [['Earlier shape', checkpoint.id, 'input-A']])
  } finally { host.close() }
})

await check('creation rejects control-character names and stale render-to-click input or project identities', async () => {
  const writes = []
  const host = harness(state({ createVariant: (...args) => { writes.push(args); return true } }))
  try {
    await host.settle()
    for (const name of ['\tEdge tab', 'Inside\u001f', 'Delete\u007f', 'C1\u0080', 'C1\u009f']) {
      change(host, 'New variant name', 'input', name)
      button(host, 'Create and switch to variant').props.onClick()
      await host.settle()
      assert.match(text(host.tree()), /name without control characters/)
    }
    change(host, 'New variant name', 'input', 'Valid name')
    for (const patch of [{ revisionId: 'newer-input' }, { projectId: 'project-B' }, { documentEpoch: 2 }, { status: 'disconnected' }]) {
      host.latest = { ...host.state, ...patch }
      button(host, 'Create and switch to variant').props.onClick()
    }
    assert.deepEqual(writes, [])
  } finally { host.close() }
})

await check('switch sends both reviewed identities and preserves outgoing results until the store accepts the mutation', async () => {
  const writes = [], result = { kind: 'gm', revision_id: 'input-A' }
  let host
  host = harness(state({ analysis: result, switchVariant: (...args) => {
    writes.push(args); host.state = { ...host.state, pendingEdits: 1, documentEpoch: 2 }; return true
  } }))
  try {
    await host.settle()
    await compare(host)
    assert.match(text(host.tree()), /outgoing variant is saved first/)
    assert.match(text(host.tree()), /changes the active inputs for every viewer/)
    button(host, 'Save outgoing inputs and switch variant').props.onClick()
    host.render()
    assert.deepEqual(writes, [['alternate', 'input-A', 'alternate-head']])
    assert.equal(host.state.analysis, result)
    assert.equal(button(host, 'Switching variant…').props.disabled, true)
    host.state = { ...host.state, revisionId: 'activated-input', activeVariantId: 'alternate', pendingEdits: 0 }
    await host.settle()
    assert.match(text(host.tree()), /comparison is outdated/)
    assert.equal(button(host, 'Save outgoing inputs and switch variant').props.disabled, true)
  } finally { host.close() }
})

async function staleSwitch(mutate) {
  const writes = []
  const host = harness(state({ switchVariant: (...args) => { writes.push(args); return true } }), {}, mutate)
  try {
    await host.settle(); await compare(host)
    const activate = button(host, 'Save outgoing inputs and switch variant')
    assert.equal(activate.props.disabled, false)
    for (const patch of [{ revisionId: 'new-input' }, { projectId: 'project-B' }, { documentEpoch: 2 }, { activeVariantId: 'third' }]) {
      host.latest = { ...host.state, ...patch }
      activate.props.onClick()
    }
    assert.deepEqual(writes, [], 'stale rendered Switch changed another/current newer design')
  } finally { host.close() }
}
await check('switch rereads latest project, input, active variant and connection epoch at click time', () => staleSwitch())

async function lateList(mutate) {
  const old = deferred()
  const host = harness(state(), { listVariants: pid => pid === 'project-A' ? old.promise : Promise.resolve({
    revision_id: 'input-B', active_variant_id: 'main-B', variants: [variant('main-B', 'input-B', { name: 'Only project B' })],
  }) }, mutate)
  try {
    host.state = { ...host.state, projectId: 'project-B', revisionId: 'input-B', activeVariantId: 'main-B', documentEpoch: 2 }
    await host.settle()
    old.resolve({ revision_id: 'input-A', active_variant_id: 'main', variants: [main, alternate] })
    await host.settle()
    assert.match(text(host.tree()), /Active variant: Only project B/, 'an old project list replaced the current variants')
    assert.doesNotMatch(text(host.tree()), /Variant alternate/)
  } finally { host.close() }
}
await check('late list from another project is discarded', () => lateList())

async function lateComparison(mutate) {
  const old = deferred()
  const host = harness(state(), { compareVariants: () => old.promise }, mutate)
  try {
    await host.settle()
    const pending = button(host, 'Compare selected variant with current design').props.onClick()
    host.state = { ...host.state, revisionId: 'input-B', documentEpoch: 2 }
    host.render()
    old.resolve(comparison())
    await pending; await host.settle()
    assert.equal(hasComparison(host), false, 'an obsolete variant comparison was accepted')
  } finally { host.close() }
}
await check('comparison completed after an input edit is discarded', () => lateComparison())

await check('selection changes invalidate pending comparisons and source reviews', async () => {
  const old = deferred()
  const host = harness(state(), { compareVariants: (_pid, id) => id === 'alternate' ? old.promise : Promise.resolve(comparison(third)) })
  try {
    await host.settle()
    const pending = button(host, 'Compare selected variant with current design').props.onClick()
    change(host, 'Variant to compare', 'select', 'third')
    await compare(host)
    old.resolve(comparison())
    await pending; await host.settle()
    assert.equal(text(find(host.tree(), 'h3')), 'Variant third → Main')
    change(host, 'Start variant from', 'select', checkpoint.id)
    assert.equal(hasComparison(host), false)
  } finally { host.close() }
})

await check('full differences retain long arrays and distinguish missing from null; mismatched heads cannot authorize switching', async () => {
  const values = Array.from({ length: 180 }, (_, index) => index)
  let wrongHead = false
  const host = harness(state(), { compareVariants: async () => comparison(wrongHead ? { ...alternate, head_revision_id: 'unexpected-head' } : alternate, {
    changes: [{ path: '/nodes/body/params/points', before_present: true, after_present: true, before: values, after: [...values, 180] },
      { path: '/brief/notes', before_present: false, after_present: true, before: null, after: null }],
  }) })
  try {
    await host.settle(); await compare(host)
    const rendered = text(host.tree())
    assert.ok(rendered.includes(JSON.stringify(values, null, 2)))
    assert.ok(rendered.includes(JSON.stringify([...values, 180], null, 2)))
    const cells = elements(host.tree()).filter(item => item.type === 'pre').map(text)
    assert.ok(cells.includes('Not present')); assert.ok(cells.includes('null'))
    wrongHead = true
    await compare(host)
    assert.equal(hasComparison(host), false)
    assert.match(text(host.tree()), /selected variant or current inputs changed/)
  } finally { host.close() }
})

await check('disconnected, pending, busy or missing variant identity disables creation and switching', async () => {
  const writes = []
  const host = harness(state({ createVariant: (...args) => writes.push(args), switchVariant: (...args) => writes.push(args) }))
  try {
    await host.settle(); await compare(host)
    change(host, 'New variant name', 'input', 'Ready')
    const connected = host.state
    for (const patch of [{ pendingEdits: 1 }, { projectJob: { id: 'foreign', state: 'running' } }, { status: 'disconnected' }, { activeVariantId: null }]) {
      host.state = { ...connected, ...patch }
      host.render()
      assert.equal(button(host, 'Create and switch to variant').props.disabled, true)
      assert.equal(button(host, 'Save outgoing inputs and switch variant').props.disabled, true)
      button(host, 'Create and switch to variant').props.onClick()
      button(host, 'Save outgoing inputs and switch variant').props.onClick()
    }
    assert.deepEqual(writes, [])
  } finally { host.close() }
})

await check('unavailable history exposes recovery and retry without silently replacing the project', async () => {
  let fail = true
  const host = harness(state(), { listVariants: async () => {
    if (fail) throw new Error('Unsupported variants schema')
    return { revision_id: 'input-A', active_variant_id: 'main', variants: [main, alternate] }
  } })
  try {
    await host.settle()
    assert.match(text(host.tree()), /Unsupported variants schema/)
    assert.equal(find(host.tree(), 'a', item => text(item) === 'download the original project source').props.href, '/projects/project-A/source')
    fail = false
    button(host, 'Refresh variants').props.onClick()
    await host.settle()
    assert.match(text(host.tree()), /Active variant: Main/)
  } finally { host.close() }
})

await check('checkpoint loading failure preserves current-source creation and never substitutes a checkpoint source', async () => {
  const writes = []
  const host = harness(state({ createVariant: (...args) => { writes.push(args); return true } }), { listRevisions: async () => { throw new Error('Unreadable checkpoints') } })
  try {
    await host.settle()
    change(host, 'New variant name', 'input', 'Current copy')
    assert.equal(button(host, 'Create and switch to variant').props.disabled, false)
    assert.match(text(host.tree()), /You can still start from current inputs/)
    change(host, 'Start variant from', 'select', 'missing-checkpoint')
    assert.equal(button(host, 'Create and switch to variant').props.disabled, true)
    button(host, 'Create and switch to variant').props.onClick()
    assert.deepEqual(writes, [])
  } finally { host.close() }
})

await check('server refusal remains visible with current inputs and results intact', async () => {
  const result = { kind: 'waterline', revision_id: 'input-A' }
  let host
  host = harness(state({ analysis: result, switchVariant: () => {
    host.state = { ...host.state, pendingEdits: 1, documentEpoch: 2 }; return true
  } }))
  try {
    await host.settle(); await compare(host)
    button(host, 'Save outgoing inputs and switch variant').props.onClick()
    host.render()
    host.state = { ...host.state, pendingEdits: 0, errorMessage: 'Target head changed; compare again.' }
    await host.settle()
    assert.equal(host.state.analysis, result)
    assert.equal(host.state.revisionId, 'input-A')
    assert.match(text(host.tree()), /Variant change did not finish: Target head changed/)
  } finally { host.close() }
})

async function staleCreationRefusal(mutate) {
  let host
  host = harness(state({ createVariant: () => {
    host.state = { ...host.state, pendingEdits: 1, documentEpoch: 2 }; return true
  } }), {}, mutate)
  try {
    await host.settle()
    change(host, 'New variant name', 'input', 'My attempted branch')
    change(host, 'Start variant from', 'select', checkpoint.id)
    await button(host, 'Review starting checkpoint changes').props.onClick(); await host.settle()
    button(host, 'Create and switch to variant').props.onClick(); host.render()
    // Another viewer's accepted document can arrive before our stale request's refusal.
    host.state = { ...host.state, revisionId: 'foreign-input', activeVariantId: 'third', documentEpoch: 3 }
    host.render()
    host.state = { ...host.state, pendingEdits: 0, errorMessage: 'Design changed before creation; retry with the current revision.' }
    await host.settle()
    assert.match(text(host.tree()), /Variant change did not finish: Design changed before creation/, 'remote update masked our variant refusal')
    assert.equal(control(host, 'New variant name', 'input').props.value, 'My attempted branch')
    assert.equal(control(host, 'Start variant from', 'select').props.value, checkpoint.id)
    assert.doesNotMatch(text(host.tree()), /current design has updated/)
  } finally { host.close() }
}
await check('remote update followed by own stale refusal preserves attempted variant name and source', () => staleCreationRefusal())

const srcDirectory = fileURLToPath(new URL('./src/', import.meta.url))
function renderReportPanel(component, analysis, patch = {}, mutate) {
  const snapshot = state({ analysis, nodes: {}, rootId: null, selectedNodeId: null, analysisProgress: null, ...patch })
  const cache = new Map()
  function load(path) {
    if (path.endsWith('.css')) return {}
    if (path === resolve(srcDirectory, 'store.ts')) return {
      projectBusy, useDocStore: Object.assign(selector => selector(snapshot), { getState: () => snapshot }),
    }
    if (cache.has(path)) return cache.get(path)
    let input = readFileSync(path, 'utf8')
    if (mutate && path.endsWith(component + '.tsx')) {
      const changed = mutate(input)
      assert.notEqual(changed, input, 'report identity mutation must change the actual component')
      input = changed
    }
    const exports = {}
    cache.set(path, exports)
    const dependencies = id => {
      if (!id.startsWith('.')) return require(id)
      const base = resolve(dirname(path), id)
      const resolved = [base, base + '.ts', base + '.tsx'].find(candidate => existsSync(candidate))
      assert.ok(resolved, `unknown component dependency ${id}`)
      return load(resolved)
    }
    new Function('require', 'exports', ts.transpileModule(input, { compilerOptions: {
      jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
    } }).outputText)(dependencies, exports)
    return exports
  }
  return renderToStaticMarkup(React.createElement(load(resolve(srcDirectory, 'components', component + '.tsx')).default,
    { view: 'results', creating: false, onCreateSwimmer() {} }))
}
const report = (kind, patch = {}) => ({ type: 'analysis', kind, revision_id: 'displayed-report-input', request_id: null,
  quantities: [], series: [], overlays: [], envelope: { name: 'Fixture', summary: 'Fixture', low: 0, high: 1, basis: 'Fixture', caveats: [] },
  certifiable: false, notes: [], retained: [kind], ...patch })
function reportUrls(html) {
  return [...html.matchAll(/<a\b[^>]*href="([^"]+)"/g)].map(match => new URL(match[1].replaceAll('&amp;', '&'), 'http://fixture'))
    .filter(url => /\/report\.(?:html|md)$/.test(url.pathname))
}
function checkReportLinks(component, analysis, expectedKinds, mutate) {
  const urls = reportUrls(renderReportPanel(component, analysis, {}, mutate))
  assert.equal(urls.length, expectedKinds.length * 2)
  for (const kind of expectedKinds) for (const format of ['html', 'md']) {
    const url = urls.find(item => item.pathname.endsWith(`/report.${format}`) && item.searchParams.get('kind') === kind)
    assert.ok(url, `${component} must retain ${kind} ${format}`)
    assert.equal(url.searchParams.get('expected_revision_id'), analysis.revision_id,
      `${component} report URL must pin displayed report identity, not current store identity`)
    assert.notEqual(url.searchParams.get('expected_revision_id'), 'input-A')
  }
}
await check('actual rod, swimmer and sweep anchors pin displayed report identity in HTML and Markdown, including retained kinds', () => {
  checkReportLinks('RodPanel', report('rod'), ['rod'])
  checkReportLinks('RodPanel', report('buoyancy', { retained: ['rod', 'buoyancy'] }), ['rod'])
  checkReportLinks('SwimmerPanel', report('mass_properties'), ['mass_properties'])
  checkReportLinks('SweepPanel', report('parameter_sweep', { retained: ['parameter_sweep', 'rod', 'waterline'] }), ['parameter_sweep', 'rod', 'waterline'])
})
await check('modern reports missing input identity require rerun while legacy links remain available', () => {
  for (const [component, kind] of [['RodPanel', 'rod'], ['SwimmerPanel', 'mass_properties'], ['SweepPanel', 'parameter_sweep']]) {
    const older = report(kind, { revision_id: undefined })
    const modern = renderReportPanel(component, older)
    assert.equal(reportUrls(modern).length, 0)
    assert.match(modern, /again to export/)
    const legacy = reportUrls(renderReportPanel(component, older, { revisionId: null, activeVariantId: null }))
    assert.equal(legacy.length, 2)
    assert.ok(legacy.every(url => url.searchParams.get('expected_revision_id') === null))
  }
})

function appPanels(mutate) {
  const host = harness(state(), {}, mutate, true)
  const inspect = () => {
    const records = find(host.tree(), 'div', item => item.props.className === 'workspace-records-grid')
    const siblings = records.props.children.filter(item => item && typeof item === 'object')
    const panels = ['DesignBriefPanel', 'RevisionHistoryPanel', 'VariantPanel', 'MaterialBatchPanel'].map(name => {
      const matches = siblings.filter(item => item.type === host.components[name])
      assert.equal(matches.length, 1, `App must retain one shared ${name}`)
      return matches[0]
    })
    const keys = siblings.map(item => item.key).filter(key => key !== null)
    assert.equal(new Set(keys).size, keys.length, 'App sibling keys must not collide')
    return panels.map(item => item.key)
  }
  try {
    const initial = inspect()
    host.state = { ...host.state, revisionId: 'input-A2', documentEpoch: 2 }; host.render()
    assert.deepEqual(inspect(), initial)
    button(host, 'All tools / Advanced CAD').props.onClick(); host.render()
    assert.deepEqual(inspect(), initial, 'variant controls must remain available in Advanced CAD')
    host.state = { ...host.state, projectId: 'project-B', revisionId: 'input-B', documentEpoch: 3 }; host.render()
    assert.ok(inspect().every((key, at) => key !== initial[at]), 'project switches must remount each project-bound panel')
  } finally { host.close() }
}
await check('actual App exposes all four project panels with distinct stable keys in both workspaces', () => appPanels())

function mutation(from, to) {
  assert.ok(source.includes(from), 'component mutation anchor must exist')
  return input => input.replace(from, to)
}
await check('removing the latest switch guard fails the click-race regression', async () => {
  await assert.rejects(() => staleSwitch(mutation('!current(displayed.context) || projectBusy(useDocStore.getState())', 'projectBusy(useDocStore.getState())')), /stale rendered Switch/)
})
await check('accepting an obsolete variant comparison fails the stale-response regression', async () => {
  await assert.rejects(() => lateComparison(mutation('if (ticket !== compareRequest.current || !current(captured)) return', 'if (false) return')), /obsolete variant comparison/)
})
await check('accepting a foreign project list fails project isolation', async () => {
  await assert.rejects(() => lateList(mutation('if (ticket !== listRequest.current || !current(captured)) return', 'if (false) return')), /old project list/)
})
await check('reusing another panel key fails the actual App integration regression', () => {
  const from = "key={`variants:${projectId ?? selectedProject ?? 'none'}`}"
  assert.ok(appSource.includes(from), 'App mutation anchor must exist')
  assert.throws(() => appPanels(input => input.replace(from, "key={`brief:${projectId ?? selectedProject ?? 'none'}`}")), /sibling keys must not collide/)
})

await check('treating a foreign update as success before our error fails the refusal regression', async () => {
  const mutate = mutation('if (storeError) {', 'if (storeError && revisionId === operation.context.revisionId) {')
  await assert.rejects(() => staleCreationRefusal(mutate), /remote update masked our variant refusal/)
})
await check('removing the report identity query fails the actual rendered-anchor regression', () => {
  const mutate = input => input.replace("if (analysis.revision_id) query.set('expected_revision_id', analysis.revision_id)", '')
  assert.throws(() => checkReportLinks('SwimmerPanel', report('mass_properties'), ['mass_properties'], mutate), /must pin displayed report identity/)
})

console.log(`Design variants UI: ${checks} checks passed (including six detected mutations)`)
