import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import ts from 'typescript'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import * as tierDiff from './src/tierDiff.ts'

// Execute the actual TSX component with controlled store snapshots. This
// checks the branch and rendered endpoint, not just a helper's arithmetic.
const require = createRequire(import.meta.url)
const source = readFileSync(new URL('./src/components/StiffnessLegend.tsx', import.meta.url), 'utf8')
function render(state, code = source) {
  const compiled = ts.transpileModule(code, { compilerOptions: {
    jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
  } }).outputText
  const exports = {}
  const dependencies = (id) => id === '../store' ? { useDocStore: selector => selector(state) }
    : id === '../tierDiff' ? tierDiff : require(id)
  new Function('require', 'exports', compiled)(dependencies, exports)
  return renderToStaticMarkup(React.createElement(exports.default))
}

const solve = (quality, maxDisplacement) => ({ quality, maxDisplacement, vertices: [0, 0, 0, 1, 1, 1] })
const state = {
  viewMode: 'stiffness', mesh: { stiffness: [1] }, showSolved: true,
  solve: solve('accurate', 2), baselineSolve: solve('tier2', 11),
  animation: { peakDisplacement: 3 }, comparison: null,
}
const assertAnimationScale = (code = source) => {
  const html = render(state, code)
  assert.match(html, /displacement, animation scale/)
  assert.match(html, /3\.00 mm/)
  assert.doesNotMatch(html, /shared scale|11\.00 mm|Young/)
}
assertAnimationScale()
assert.match(render({ ...state, showSolved: false }), /3\.00 mm/)
assert.match(render({ ...state, comparison: { peakDisplacement: 7 } }), /7\.00 mm/)
assert.doesNotMatch(render({ ...state, comparison: { peakDisplacement: 7 } }), /animation scale/)
assert.match(render({ ...state, animation: null }), /displacement, shared scale/)
assert.match(render({ ...state, animation: null }), /11\.00 mm/)
assert.match(render({ ...state, animation: null, baselineSolve: null }), /2\.00 mm/)
assert.match(render({ ...state, animation: null, showSolved: false }), /69 kPa/)
assert.equal(render({ ...state, animation: null, showSolved: false, viewMode: 'solid' }), '')

// Removing the animation branch reproduces the historical mislabeled colour
// key and must fail the same rendered-output regression above.
const withoutFix = source.replace('if (animation) {', 'if (false && animation) {')
assert.notEqual(withoutFix, source)
assert.throws(() => assertAnimationScale(withoutFix), assert.AssertionError)
console.log('Viewport legend precedence and animation-scale regression: passed (including mutation check)')
