/** Executable checks for `tierDiff.ts`. Run with `npm run check`.
 *
 * The frontend has no test runner and no browser driver, so the RENDERING
 * cannot be checked at all. What can be checked is every decision the drawing
 * depends on — where each surface sits, what scale they share, and when the
 * view refuses — which is why that logic lives in a plain `.ts` module rather
 * than inside the component. (This said "an import-free module" until #55,
 * which is not what makes a module runnable. It then said the split "is about
 * the extension", which is also incomplete. `tierDiff.ts`'s header states the
 * rule and the measurements; this file does not restate it, because every
 * paraphrase of it so far has drifted from it.)
 *
 * This does not amount to end-to-end coverage of the feature and the commit
 * says so.
 */
import {
  diffLayout, labelAnchor, laidOutBounds, legendScale, rescaleToSharedPeak, sharedPeakOf,
  shouldDrawDiff, spanOf, type DiffSurface,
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

check('two surfaces of the same QUALITY are refused',
      !shouldDrawDiff(surface('tier2', 0, 1, 1), surface('tier2', 0, 1, 1)))
// THE FIXTURE ABOVE CANNOT CATCH #57's DEFECT, which is why this one exists.
// A quality against ITSELF -- `tier2`/`tier2` here, `accurate`/`accurate` at
// the legend check below -- reads the same whichever of the two the code
// compares, so no repeated-quality fixture can separate them. `preview` against
// `accurate` is one TIER and two QUALITIES -- (16 substeps, 12 iterations)
// against (32, 25), reaching measurably different growth on identical geometry
// under pressure -- so it is a real comparison and must be DRAWN.
// `PRESSURISED_PRESET_ERROR` is deliberately NOT quoted here as a distance
// from a closed form: its own annotation retracts that reading, and only the
// relative difference between the two settings survives it (#266). A check that only ever tested the coinciding
// pair is how three docstrings came to say "tier" while the code said quality.
check('preview against accurate is drawn -- one tier, two qualities',
      shouldDrawDiff(surface('preview', 0, 1, 1), surface('accurate', 0, 1, 1)))
check('a missing baseline is refused', !shouldDrawDiff(null, tier2))
check('a missing current is refused', !shouldDrawDiff(tier1, null))
check('an empty surface is refused',
      !shouldDrawDiff({ quality: 'accurate', maxDisplacement: 1,
                        vertices: new Float32Array() }, tier2))
check('a real pair is drawn', shouldDrawDiff(tier1, tier2))

// --- what the legend prints ---------------------------------------------------
//
// The viewport colours every vertex against the shared peak; the legend names
// the top of that ramp. They were computed in two places and disagreed, so a
// user reading millimetres off the colour key under-read them by the ratio
// between the tiers. These pin the two together.

const pairScale = legendScale(tier2, tier1)   // retained tier2, current accurate
check('a drawn pair labels the ramp with the shared peak, not the current solve',
      pairScale.peak === 11.4, `peak=${pairScale.peak}, current=${tier1.maxDisplacement}`)
check('the shared peak the legend names is the one the viewport colours by',
      pairScale.peak === diffLayout(tier2, tier1).sharedPeak)
check('a drawn pair says the scale is shared', pairScale.shared)

// The bug was silent in this ordering, because the two numbers coincide. That
// is why the assertion above fixtures the OTHER one.
const otherOrder = legendScale(tier1, tier2)
check('the ordering that hid the bug still labels correctly',
      otherOrder.peak === 11.4 && otherOrder.shared)

// A refused pair is drawn as the current solve alone, so the legend must name
// that surface's own peak — naming a retained tier that is not on screen would
// be the same defect pointed the other way.
const soloScale = legendScale(surface('tier2', 0, 1, 99.0), null)
check('with no current solve the legend claims nothing', soloScale.peak === 0)
check('and does not call that a shared scale', !soloScale.shared)

const refused = legendScale(surface('accurate', 0, 20, 99.0), tier1)
check('a repeated-QUALITY pair is refused, so the legend names the current solve alone',
      refused.peak === tier1.maxDisplacement, `peak=${refused.peak}`)
check('and does not call that a shared scale', !refused.shared)

const noBaseline = legendScale(null, tier1)
check('with no retained tier the legend names the current solve',
      noBaseline.peak === 4.82 && !noBaseline.shared)

check('sharedPeakOf is what diffLayout uses, so the two cannot drift',
      sharedPeakOf(tier1, tier2) === diffLayout(tier1, tier2).sharedPeak)

// --- guards -------------------------------------------------------------------

check('a zero shared peak does not divide', rescaleToSharedPeak(1, 0, 0) === 0)
check('a degenerate span still yields a usable gap',
      diffLayout(surface('a', 0, 0, 1), surface('b', 0, 0, 1)).offsets[1] > 0)

// --- laidOutBounds: what the camera must frame ---------------------------
//
// #55. FitCamera framed one copy while TierDiffView drew two, so pressing
// Fit view pushed half the pair off screen. These check the arithmetic the
// camera now uses; the rendering itself still cannot be checked here.

{
  // a 10-wide surface, drawn twice with the 1.35 spacing
  const a = surface('tier1', -5, 5, 1)
  const b = surface('tier2', -5, 5, 2)
  const bounds = laidOutBounds(a, b)
  const width = bounds.max[0] - bounds.min[0]

  check('the framed row is wider than one copy',
        width > 10, `width=${width}`)
  // spacing = 10 * 1.35 = 13.5, offsets +/-6.75, so the row spans
  // 13.5 + 10 = 23.5 = 2.35x one copy
  check('and it is the whole laid-out row, 2.35x one copy',
        Math.abs(width - 23.5) < 1e-9, `width=${width}`)
  check('the framed row is centred on the model centre',
        Math.abs(bounds.min[0] + bounds.max[0]) < 1e-9,
        `min=${bounds.min[0]} max=${bounds.max[0]}`)
  // UNEQUAL spans, deliberately. With two surfaces of the same width this
  // check passes whether `laidOutBounds` pairs the baseline with offsets[0] or
  // with offsets[1], so the one property its name asserts is the one it cannot
  // fail on — and a swapped pairing would frame a real box that is not the
  // drawn one, silently. The first version of this check used the equal-span
  // pair above.
  const wide = surface('tier1', -5, 5, 1)
  const narrow = surface('tier2', -1, 1, 2)
  const pairing = laidOutBounds(wide, narrow)
  const offsets = diffLayout(wide, narrow).offsets
  check('the offsets it frames are the offsets diffLayout draws at',
        Math.abs(pairing.min[0] - (offsets[0] - 5)) < 1e-9 &&
        Math.abs(pairing.max[0] - (offsets[1] + 1)) < 1e-9,
        `min=${pairing.min[0]} max=${pairing.max[0]}`)
  // y and z are untouched by the layout, so neither must be inflated. BOTH
  // are asserted: an earlier version checked y alone, so an offset leaking
  // into z only would have passed a check named for the cross-axes.
  check('the cross-axes are not widened by the side-by-side layout',
        bounds.min[1] === 0 && bounds.max[1] === 2 &&
        bounds.min[2] === 0 && bounds.max[2] === 2,
        `y=[${bounds.min[1]},${bounds.max[1]}] z=[${bounds.min[2]},${bounds.max[2]}]`)
}

{
  // The same 2.35x width ratio, at the seed part's x-extent. It does NOT
  // reproduce the 36.5% half-diagonal figure -- that depends on the seed's y
  // and z, which this fixture does not have, and its own diagonal ratio is
  // +133%. An earlier comment here claimed the 36% reproduced.
  const a = surface('tier1', -11.09, 11.09, 1)
  const b = surface('tier2', -11.09, 11.09, 2)
  const one = 11.09 - -11.09
  const row = laidOutBounds(a, b)
  const framed = row.max[0] - row.min[0]
  check('a camera fitted to one copy under-frames the pair',
        framed / one > 2.3, `ratio=${(framed / one).toFixed(3)}`)
}

{
  // a degenerate pair must not produce an empty or inverted box
  const flat = surface('tier1', 0, 0, 0)
  const bounds = laidOutBounds(flat, surface('tier2', 0, 0, 0))
  check('a zero-width pair still yields a usable box',
        bounds.max[0] > bounds.min[0] &&
        Number.isFinite(bounds.min[0]) && Number.isFinite(bounds.max[0]),
        `min=${bounds.min[0]} max=${bounds.max[0]}`)
}

{
  // #56: the caption hangs at the top of the part, centred in plan -- NOT at
  // the group origin, which for anything extruded up from z = 0 is inside the
  // geometry and hides the label in the mesh.
  const vertices = new Float32Array([
    0, 0, 0,
    4, 0, 0,
    4, 6, 0,
    0, 6, 0,
    0, 0, 10,
    4, 0, 10,
    4, 6, 10,
    0, 6, 10,
  ])
  const [x, y, z] = labelAnchor(vertices)
  check('the caption centres in plan and sits at the top',
        Math.abs(x - 2) < 1e-9 && Math.abs(y - 3) < 1e-9 && z === 10,
        `anchor=(${x}, ${y}, ${z})`)
  check('the anchor is at the TOP of the part, not the origin it was authored around',
        z === 10, `z=${z}`)
}

{
  // A part authored entirely below z = 0 -- the case a hardcoded origin gets
  // wrong in the other direction, putting the caption above a part that is
  // nowhere near it.
  const below = new Float32Array([0, 0, -20, 2, 0, -20, 2, 2, -5])
  const [, , z] = labelAnchor(below)
  check('the top of a part below the origin is its own top, not zero',
        z === -5, `z=${z}`)
}

{
  // An empty surface draws no mesh either, so the position is moot -- but a
  // a non-finite value propagates into a matrix rather than staying in one
  // label, which is why this returns the origin rather than its reduction.
  // Defensive: `TierSurface` returns null on an empty surface before any
  // caption renders, and nothing here can exercise three.js to prove it.
  const [x, y, z] = labelAnchor(new Float32Array([]))
  check('an empty surface yields a finite anchor, not -Infinity',
        Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z),
        `anchor=(${x}, ${y}, ${z})`)
}

if (failures) {
  throw new Error(`${failures} check(s) FAILED`)
}
console.log('\nall passed')
