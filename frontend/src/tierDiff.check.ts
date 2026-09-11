/** Executable checks for `tierDiff.ts`. Run with `npm run check`.
 *
 * The frontend has no test runner and no browser driver, so the RENDERING
 * cannot be checked at all. What can be checked is every decision the drawing
 * depends on — where each surface sits, what scale they share, and when the
 * view refuses — which is why that logic lives in an import-free module rather
 * than inside the component.
 *
 * This does not amount to end-to-end coverage of the feature and the commit
 * says so.
 */
import {
  diffLayout, rescaleToSharedPeak, shouldDrawDiff, spanOf, type DiffSurface,
} from './tierDiff.ts'

let failures = 0
function check(name: string, cond: boolean, detail = '') {
  console.log(`${cond ? 'ok  ' : 'FAIL'}  ${name}${detail ? '   ' + detail : ''}`)
  if (!cond) failures++
}

/** A surface spanning x in [lo, hi], with the given peak. */
function surface(quality: string, lo: number, hi: number, peak: number): DiffSurface {
  return {
    quality,
    maxDisplacement: peak,
    vertices: new Float32Array([lo, 0, 0, hi, 1, 1, (lo + hi) / 2, 2, 2]),
  }
}

// --- the shared scale, which is the whole point -------------------------------

const tier1 = surface('accurate', 0, 20, 4.82)
const tier2 = surface('tier2', 0, 20, 11.40)

const layout = diffLayout(tier1, tier2)
check('the two surfaces share one peak', layout.sharedPeak === 11.4,
      `sharedPeak=${layout.sharedPeak}`)
check('the shared peak is the larger of the two',
      layout.sharedPeak === Math.max(tier1.maxDisplacement, tier2.maxDisplacement))

// Tier 1 under-predicts — 0.36-0.56 of closed form against Tier 2's 0.58-0.73 —
// so per-surface normalisation paints both identically and hides the exact gap
// the toolbar readout quantifies. A vertex at its own surface's peak must NOT
// come out at the top of the scale unless that surface owns the shared peak.
const softerAtItsOwnPeak = rescaleToSharedPeak(1.0, tier1.maxDisplacement, layout.sharedPeak)
check('the under-predicting tier does not reach the top of the shared scale',
      softerAtItsOwnPeak < 0.5, `${softerAtItsOwnPeak.toFixed(3)} of full scale`)
check('the stiffer tier does reach it',
      rescaleToSharedPeak(1.0, tier2.maxDisplacement, layout.sharedPeak) === 1.0)
check('the ratio is the readout ratio',
      Math.abs(softerAtItsOwnPeak - 4.82 / 11.4) < 1e-9)

// --- layout -------------------------------------------------------------------

check('the surfaces are offset apart, not stacked',
      layout.offsets[0] < layout.offsets[1])
check('they are centred about the origin',
      Math.abs(layout.offsets[0] + layout.offsets[1]) < 1e-9)
check('the gap clears the widest surface',
      layout.offsets[1] - layout.offsets[0] > spanOf([tier1, tier2]))

// Measured across BOTH, never per surface: spacing each by its own deformed
// width would put the wider one in a wider slot and read as a tier difference,
// which is the thing being compared.
const wide = surface('tier2', -50, 50, 9.0)
check('the span is taken across both surfaces',
      spanOf([tier1, wide]) === 100, `${spanOf([tier1, wide])}`)

// --- when it refuses ----------------------------------------------------------

check('two surfaces of the same tier are refused',
      !shouldDrawDiff(surface('tier2', 0, 1, 1), surface('tier2', 0, 1, 1)))
check('a missing baseline is refused', !shouldDrawDiff(null, tier2))
check('a missing current is refused', !shouldDrawDiff(tier1, null))
check('an empty surface is refused',
      !shouldDrawDiff({ quality: 'accurate', maxDisplacement: 1,
                        vertices: new Float32Array() }, tier2))
check('a real pair is drawn', shouldDrawDiff(tier1, tier2))

// --- guards -------------------------------------------------------------------

check('a zero shared peak does not divide', rescaleToSharedPeak(1, 0, 0) === 0)
check('a degenerate span still yields a usable gap',
      diffLayout(surface('a', 0, 0, 1), surface('b', 0, 0, 1)).offsets[1] > 0)

if (failures) {
  throw new Error(`${failures} check(s) FAILED`)
}
console.log('\nall passed')
