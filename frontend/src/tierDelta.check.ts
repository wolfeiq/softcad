/** Executable checks for `tierDelta.ts`. Run with `npm run check`.
 *
 * The frontend has no test runner, and adding one for a 90-line module would
 * be the larger change. `tierDelta.ts` deliberately imports nothing, which
 * keeps it to pure arithmetic a check can call without standing anything up.
 *
 * That is a separate thing from WHY node can run it, which this comment got
 * wrong until #55's audit. `tierDiff.ts`'s header has the rule, the reason
 * and the measurements; this file does not restate them.
 *
 * The rule worth executing is `retainBaseline`. "Keep the other QUALITY"
 * reads obviously correct and has a silent failure mode: if a repeat solve
 * moved the current result into the baseline slot, both slots would hold the
 * same quality, `solveDelta` would return null, and the readout would stop
 * rendering with nothing on screen to indicate that it ever should have.
 *
 * QUALITY, NOT TIER, and this file said tier until #57 while the code it
 * executes said quality. `preview` and `accurate` are one tier and two
 * qualities; retaining across them is the case A5 was built for.
 *
 * `.ts` extensions on the import because node resolves them literally;
 * `allowImportingTsExtensions` in tsconfig.app.json is what lets tsc agree.
 */
import { retainBaseline, solveDelta, tierLabel, type SolveData } from './tierDelta.ts'

let failures = 0
function check(name: string, cond: boolean, detail = '') {
  console.log(`${cond ? 'ok  ' : 'FAIL'}  ${name}${detail ? '   ' + detail : ''}`)
  if (!cond) failures++
}

function solved(quality: string, maxDisplacement: number, converged = true): SolveData {
  return {
    vertices: new Float32Array(),
    faces: new Uint32Array(),
    displacementNormalized: new Float32Array(),
    maxDisplacement,
    converged,
    steps: 10,
    quality,
    notes: [],
  }
}

interface Slots {
  solve: SolveData | null
  baseline: SolveData | null
}

/** One `solve` message, applied exactly as the store's reducer applies it. */
function apply(slots: Slots, quality: string, max: number): Slots {
  const next = solved(quality, max)
  return { solve: next, baseline: retainBaseline(slots.solve, slots.baseline, next) }
}

// --- the retention rule, driven through a realistic sequence ---

let s: Slots = { solve: null, baseline: null }

s = apply(s, 'preview', 1.0)
check('first solve leaves no baseline', s.baseline === null)
check('first solve has no delta', solveDelta(s.solve, s.baseline) === null)

// THE PAIR THAT SEPARATES QUALITY FROM TIER, and it goes first because every
// other sequence below uses tier2, where the two readings coincide. `preview`
// and `accurate` are one TIER and two QUALITIES; retaining across them is the
// case A5 was built for, and a tier comparison would silently drop it: the
// baseline slot would stay NULL through both solves -- `retainBaseline`
// returns the existing baseline when it judges the pair a repeat -- so there
// would be no delta to render and nothing on screen to say why.
{
  let one: Slots = { solve: null, baseline: null }
  one = apply(one, 'preview', 1.0)
  one = apply(one, 'accurate', 1.2)
  check('one tier, two qualities: the preview is retained',
        one.baseline?.quality === 'preview', `baseline=${one.baseline?.quality}`)
  check('...and the pair renders a delta',
        solveDelta(one.solve, one.baseline) !== null)
}

s = apply(s, 'tier2', 2.5)
check('a different quality is retained', s.baseline?.quality === 'preview', `baseline=${s.baseline?.quality}`)
const d = solveDelta(s.solve, s.baseline)
check('delta exists', d !== null)
check('ratio = current/baseline', !!d && Math.abs(d.ratio - 2.5) < 1e-12, `ratio=${d?.ratio}`)
check('fraction = +150%', !!d && Math.abs(d.fraction - 1.5) < 1e-12, `fraction=${d?.fraction}`)

s = apply(s, 'tier2', 2.6)
check('re-running the SAME quality keeps the other one',
      s.baseline?.quality === 'preview', `baseline=${s.baseline?.quality}`)
check('...and still renders a delta', solveDelta(s.solve, s.baseline) !== null)

s = apply(s, 'preview', 1.1)
check('switching back retains tier2', s.baseline?.quality === 'tier2', `baseline=${s.baseline?.quality}`)
const back = solveDelta(s.solve, s.baseline)
check('a quality that under-predicts reads negative', !!back && back.fraction < 0,
      `fraction=${back?.fraction.toFixed(3)}`)

// --- guards ---

check('an edit clearing both yields no delta', solveDelta(null, null) === null)
check('a lone current yields no delta', solveDelta(solved('tier2', 2), null) === null)
check('same QUALITY in both slots yields no delta',
      solveDelta(solved('tier2', 2), solved('tier2', 1)) === null)
// Same blind spot as `tierDiff.check.ts`: tier2/tier2 is the pair where the
// two readings agree, so it guards `solveDelta` against nothing. The pair that
// distinguishes them is one tier and two qualities, and it must yield a DELTA.
check('preview against accurate yields a delta -- one tier, two qualities',
      solveDelta(solved('accurate', 2), solved('preview', 1)) !== null)
check('a zero baseline yields null, not Infinity',
      solveDelta(solved('tier2', 2), solved('preview', 0)) === null)
check('a negative baseline yields null', solveDelta(solved('tier2', 2), solved('preview', -1)) === null)
check('a NaN baseline yields null', solveDelta(solved('tier2', 2), solved('preview', NaN)) === null)

check('tierLabel maps a known tier', tierLabel('tier2_p2') === 'Tier 2 quadratic')
check('tierLabel passes an unknown one through', tierLabel('mystery') === 'mystery')

if (failures) {
  // Thrown rather than `process.exit`, so the file needs no node types and
  // stays inside the app's tsconfig (`types: ["vite/client"]`).
  throw new Error(`${failures} check(s) FAILED`)
}
console.log('\nall passed')
