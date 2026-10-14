/** Laying the retained tier beside the current one.
 *
 * Split out of `Viewport.tsx` for the reason `tierDelta.ts` was: the frontend
 * has no test runner, so logic left inside a component is reachable only by
 * `tsc`, while `npm run check` can EXECUTE a module it can load.
 *
 * **What `npm run check` can actually load.** It runs
 * `node --experimental-strip-types`. Measured under node v24.19.0:
 *
 *     .ts importing 'zustand'           runs
 *     .ts importing './pure.ts'         runs
 *     .ts importing './comp.tsx'        ERR_UNKNOWN_FILE_EXTENSION
 *     .ts importing './pure'            ERR_MODULE_NOT_FOUND
 *     .ts containing `enum E {}`        ERR_UNSUPPORTED_TYPESCRIPT_SYNTAX
 *     .ts with a parameter property     ERR_UNSUPPORTED_TYPESCRIPT_SYNTAX
 *     .ts importing './plain.js'        runs
 *     .ts `import type` from a `.tsx`   runs (the import is ERASED)
 *
 * And the same questions asked of an IMPORTED module, which is a different
 * question — entry imports `./mid.ts`, and `mid.ts` is what offends:
 *
 *     mid.ts containing `enum E {}`     ERR_UNSUPPORTED_TYPESCRIPT_SYNTAX
 *     mid.ts value-importing a `.tsx`   ERR_UNKNOWN_FILE_EXTENSION
 *     mid.ts importing './leaf'         ERR_MODULE_NOT_FOUND
 *
 * In each case the ENTRY dies. Node reports the nested module's fault against
 * the process, not as a failed import the entry could survive.
 *
 * THREE CONDITIONS, ALL GRAPH-WIDE. Each applies to EVERY module node
 * actually loads, entry and import alike, because each is the same question
 * ("can node load this file") asked once per load:
 *
 *   1. no `.tsx` anywhere in the loaded graph — as an entry or as a VALUE
 *      import it is refused. `import type` from a `.tsx` never becomes a load
 *      at all, because the import is erased, so type-only is fine.
 *   2. relative specifiers carry explicit extensions, in every module and not
 *      only the entry.
 *   3. only ERASABLE TypeScript, in every module: an `enum` in an imported
 *      helper kills the ENTRY, not merely itself.
 *
 * `enum`, `namespace` and parameter properties are what strip-only mode refuses;
 * no file here uses any of them today.
 *
 * WHAT IS NOT A CONDITION: the extension being `.ts`. Measured, `.mts`,
 * `.cts`, `.mjs`, `.cjs` and `.js` entries all run; among source extensions
 * only `.tsx` is refused. (Non-source ones are refused too — `.txt` is
 * ERR_UNKNOWN_FILE_EXTENSION and `.json` wants an import attribute — which is
 * why this says "among source extensions" rather than "only `.tsx`".) And for
 * `npm run check` the entries are fixed anyway — `frontend/package.json` names
 * `src/tierDelta.check.ts` and `src/tierDiff.check.ts` literally — so nothing
 * done to a module under test can make an entry-extension rule fail.
 *
 * TWO EXPLANATIONS GIVEN HERE BEFORE, BOTH FALSE. IMPORT-FREENESS: a `.ts`
 * importing `three` runs fine, and `store.ts` keeps every import it has when
 * explicit extensions are added to its specifiers and then runs — so imports
 * are not what stops it. THE `.tsx` EXTENSION ALONE: `store.ts` is a `.ts`
 * file that still cannot run, which is what points at condition 2 as the
 * cause. Nor is condition 1 sufficient by itself: a `.ts` module with a
 * parameter property and no imports satisfies it and is still refused, on
 * condition 3.
 *
 * ONE NARROW PROPERTY IS HELD RATHER THAN ASSERTED.
 * `tests/test_sweep_ui.py` carries
 * `test_only_this_header_states_the_node_error_codes`, in class
 * `TestTheTierDiffViewIsBoundToTheStore` — pytest needs the class in the node
 * id. It fails if any tracked file it can read, other than this one, names
 * one of the node error codes it lists, so a second file EXPLAINING the
 * mechanism is caught. It does NOT catch a paraphrase that names no code, and it exempts
 * `.claude/queue.json`, where findings quote measured error text as evidence.
 *
 * Why a test and not a sentence claiming the other sites defer: two such
 * sentences were written here and both were false within a round. The rest of
 * that history is in `git log` and in #179 rather than here, because a
 * narrative about past corrections is one more thing to keep true.
 *
 * This file additionally keeps NO imports at all. That is a separate and
 * stricter rule than runnability requires, kept because it holds the layout to
 * pure arithmetic: no renderer, no store, nothing to stand up before a check
 * can call it.
 *
 * **Why side by side rather than superimposed.** `Viewport.tsx` settled this
 * before this file existed: "Two surfaces in the same place overlap closely
 * enough to z-fight, which reads as rendering corruption rather than as a
 * comparison — which is why the material comparison lays its copies out side
 * by side instead of superimposing them."
 *
 * **And why not a coloured per-vertex difference.** It is not merely unchosen,
 * it is undefined for the pair `baselineSolve` exists to hold. Both Tier 1
 * qualities mesh the same part identically — 191 nodes and 358 faces on
 * `loaded_finger`, bit-for-bit, since the client sends no resolution override —
 * but Tier 2 routes through tetgen and produced 42705 elements on that same
 * part, and `tier2` and `tier2_p2` differ from each other again. Five of the
 * six QUALITY pairs have no vertex correspondence at all, and `retainBaseline`
 * keeps only a *different* QUALITY — which is not the same rule, since
 * `preview` and `accurate` are two qualities of one tier — so the pair a user
 * actually produces is usually the incomparable one. The exception is exactly
 * that Tier 1 pair, which corresponds bit-for-bit at 191 nodes.
 */

export interface DiffSurface {
  /** Which tier produced it. Rendered by `TierSurface` through `tierLabel`,
   *  beside the peak — this promised a label from 3d2d1d0 (2026-09-11) until
   *  #56, through three repairs of this file and sixty-eight task commits,
   *  while nothing drew one. */
  quality: string
  /** Peak displacement in mm — the number the toolbar readout quotes. */
  maxDisplacement: number
  /** Flat xyz triples of the deformed surface. */
  vertices: ArrayLike<number>
}

export interface DiffLayout {
  /** x-offset for the baseline surface and for the current one. */
  offsets: [number, number]
  /** Peak across BOTH surfaces, so one colour means one millimetre count. */
  sharedPeak: number
}

/** Widest x-extent across both surfaces.
 *
 * Measured across both rather than per surface, for the reason the material
 * comparison already gives: spacing each by its own deformed width "would put
 * the softest part in a wider slot and read as a layout difference rather than
 * a material one". Here it would read as a tier difference, which is worse —
 * that is the thing being compared.
 */
export function spanOf(surfaces: DiffSurface[]): number {
  let lo = Infinity
  let hi = -Infinity
  for (const surface of surfaces) {
    for (let i = 0; i < surface.vertices.length; i += 3) {
      const x = surface.vertices[i]
      if (x < lo) lo = x
      if (x > hi) hi = x
    }
  }
  const width = hi - lo
  return Number.isFinite(width) && width > 0 ? width : 1
}

/** Where to draw each surface, and the scale they share.
 *
 * `sharedPeak` is the crux and it is not a detail. Tier 1 under-predicts
 * deflection — 0.36–0.56 of closed form against Tier 2's 0.58–0.73 — so
 * normalising each surface against its own peak paints them identically and
 * hides the exact gap the toolbar readout quantifies. One scale across both
 * means one colour is one millimetre count, and the softer-looking surface is
 * softer.
 */
export function diffLayout(baseline: DiffSurface, current: DiffSurface): DiffLayout {
  const spacing = Math.max(spanOf([baseline, current]) * 1.35, 1)
  return {
    offsets: [-spacing / 2, spacing / 2],
    sharedPeak: sharedPeakOf(baseline, current),
  }
}

/** Where a surface's caption hangs: centred in plan, at the top of the part.
 *
 * IN THIS MODULE RATHER THAN IN THE COMPONENT, for the reason the header
 * gives: `npm run check` can execute a `.ts` module and cannot execute a
 * `.tsx` component, so anything with an answer that can be wrong lives here
 * and `Viewport.tsx` only renders it. Three lines of mean-and-max is small,
 * and it is exactly the size of thing that ships subtly wrong — a label
 * pinned to the group origin lands wherever the model happens to be authored
 * around, which for anything extruded up from z = 0 is inside the geometry.
 *
 * FROM THE DEFORMED VERTICES, and there is no alternative here. The material
 * comparison takes its anchor from the REST frame (`Viewport.tsx`'s
 * `labelAt`) so the caption stays put while the part animates under it. A
 * retained tier has no rest frame — it is a finished solve, one set of
 * vertices — and the diff view does not animate, so the anchor is static per
 * solve and the rest-frame trick is neither available nor needed.
 *
 * The empty case returns the origin rather than the `-Infinity` its own
 * reduction would produce. DEFENSIVE, NOT OBSERVED: `TierSurface` returns
 * `null` when `vertices.length === 0`, before any caption renders, so nothing
 * in the app reaches this branch today and nothing here can measure what
 * three.js would do with a non-finite transform -- `npm run check` executes
 * this module with no renderer, and 3d2d1d0 recorded the repo's position that
 * "there is no browser driver and no frontend test runner". The reason to
 * return a finite triple anyway is that a non-finite one propagates into a
 * matrix rather than staying in one label, and the cost of being wrong about
 * that is a blank scene against three lines of guard.
 */
export function labelAnchor(vertices: Float32Array): [number, number, number] {
  if (vertices.length === 0) return [0, 0, 0]
  let sumX = 0
  let sumY = 0
  let top = -Infinity
  const n = vertices.length / 3
  for (let i = 0; i < vertices.length; i += 3) {
    sumX += vertices[i]
    sumY += vertices[i + 1]
    if (vertices[i + 2] > top) top = vertices[i + 2]
  }
  return [sumX / n, sumY / n, top]
}

/** The corners of the box enclosing BOTH surfaces where they are drawn.
 *
 * The camera has to frame what is drawn, and what is drawn is the laid-out
 * row: the pair spans 2.35x one copy's width, so a view fitted to one copy's
 * extent sits on the gap between them and clips both. Computed from the seed
 * part's bounding box, the pair's half-diagonal is 34.65mm against 25.38mm for
 * a single copy — 36.5% larger, and worse for any part whose long axis is x.
 * Computed, not measured: it is 2.35x the rest bbox's x with the rest y and z,
 * while the drawn pair is two deformed surfaces, so the real gap is larger.
 *
 * Here rather than inside the component for the reason the rest of this module
 * is: `FitCamera` cannot be executed by `npm run check`, and the offsets it
 * frames must be the offsets `diffLayout` draws at. Two places deriving one
 * layout is how they drift.
 */
export function laidOutBounds(
  baseline: DiffSurface,
  current: DiffSurface,
): { min: [number, number, number]; max: [number, number, number] } {
  const layout = diffLayout(baseline, current)
  const min: [number, number, number] = [Infinity, Infinity, Infinity]
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity]
  for (const [index, surface] of [baseline, current].entries()) {
    const dx = layout.offsets[index]
    const buf = surface.vertices
    for (let i = 0; i + 2 < buf.length; i += 3) {
      const point = [buf[i] + dx, buf[i + 1], buf[i + 2]]
      for (let axis = 0; axis < 3; axis++) {
        if (point[axis] < min[axis]) min[axis] = point[axis]
        if (point[axis] > max[axis]) max[axis] = point[axis]
      }
    }
  }
  return { min, max }
}


/** The millimetre count the top of the colour ramp represents.
 *
 * Extracted from `diffLayout` rather than left inline because two places need
 * the same answer: the viewport, which colours by it, and the legend, which
 * names it. They disagreed — the legend printed the current solve's own peak
 * while the surfaces were drawn against this one — and a reader taking
 * millimetres off the colour key under-read them by the ratio between the two
 * tiers, 2.365x on the pair the checks below fixture. One function so they
 * cannot drift apart again.
 */
export function sharedPeakOf(baseline: DiffSurface, current: DiffSurface): number {
  return Math.max(baseline.maxDisplacement, current.maxDisplacement, 0)
}

/** Whether a side-by-side is worth drawing at all.
 *
 * REFUSES A REPEATED QUALITY, NOT A REPEATED TIER, and the distinction is the
 * whole of #57. `preview` and `accurate` are both Tier 1 and are NOT the same
 * answer twice: `xpbd.py`'s `QUALITY_LEVELS` gives them (16 substeps, 12
 * iterations) against (32, 25), and `PRESSURISED_PRESET_ERROR` records that
 * they reach measurably different growth on IDENTICAL geometry under pressure.
 *
 * THAT CONSTANT IS NOT QUOTED AS AN ACCURACY HERE, AND MUST NOT BE. Its own
 * annotation retracts exactly that reading -- "RETRACTED as a distance from a
 * closed form ... But '45% from the closed form' does not" -- because the
 * figures were taken with a `FixedSupport` box clamping one side of the
 * sphere, which is not the symmetric problem Lame describes. What the
 * retraction explicitly preserves is the RELATIVE comparison between solver
 * settings on the same part, and that relative difference is the whole of what
 * this paragraph needs. #266 is filed against a draft of this sentence that
 * revived the retracted framing, and added "the solver lands ABOVE it" on top
 * -- which the same module contradicts twice, recording Tier 1 UNDER-predicting
 * growth by 8-17% and re-anchored ratios of 0.4516 and 0.4818.
 *
 * On comparability: `xpbd.py` states that two solves are comparable only at
 * equal substeps, and preview and accurate differ in substeps -- so that rule
 * says this pair is NOT interchangeable as answers, and `compare_materials`
 * enforces it WHEN RANKING TWO OR MORE MATERIALS, raising on a non-accurate
 * quality there. (Only then: one material at `preview` solves fine, because
 * the guard is about a RANKING being decided by a speed dial, not about the
 * quality being unusable.) THIS VIEW IS THE
 * OTHER USE: it exists to show HOW FAR APART the two are on one part, which is
 * the gap the rule warns about made visible rather than relied upon. Drawing
 * them is not a claim that either is right. (#268 is filed for the earlier
 * version of this paragraph, which cited that rule as support for its own
 * conclusion.)
 *
 * They are also the only pair in the matrix with vertex
 * correspondence — see the header — and comparing them is the case A5 was
 * built for ("keep the tier you were reading, so the accurate one can be
 * checked against it").
 *
 * So a tier comparison here would blank a view that draws correctly today.
 * What IS the same answer twice is the same QUALITY at the same settings, and
 * that is what this refuses. `retainBaseline` keeps only a different quality,
 * so it should not arise.
 */
export function shouldDrawDiff(
  baseline: DiffSurface | null,
  current: DiffSurface | null,
): boolean {
  if (!baseline || !current) return false
  if (baseline.quality === current.quality) return false
  return baseline.vertices.length > 0 && current.vertices.length > 0
}

/** Normalised colour scalar for one vertex against the shared peak.
 *
 * The stored `displacementNormalized` is each surface's own peak, so it cannot
 * be used directly — that is precisely the per-surface normalisation this view
 * exists to avoid. Rescaled by the ratio of peaks instead.
 */
export function rescaleToSharedPeak(
  normalized: number,
  ownPeak: number,
  sharedPeak: number,
): number {
  if (!(sharedPeak > 0)) return 0
  return (normalized * ownPeak) / sharedPeak
}

export interface LegendScale {
  /** Millimetres at the top of the ramp — what the top colour actually means. */
  peak: number
  /** True when one scale spans both tiers, which the legend has to say. */
  shared: boolean
}

/** Scale for a current solve or a pair of retained solves.
 * Animation and material-comparison views choose their own scales before
 * calling this helper, in the same precedence as the viewport.
 *
 * Gated on `shouldDrawDiff` and not on a re-derived `baseline && current`:
 * that predicate is what the viewport switches on, so the legend follows it
 * automatically rather than needing a matching edit every time the rule for
 * drawing a pair changes. Re-deriving the condition here is how the legend
 * came to disagree with the viewport in the first place.
 *
 * The fallback is the current solve's own peak when the pair is refused and
 * the viewport draws that solve by itself.
 */
export function legendScale(
  baseline: DiffSurface | null,
  current: DiffSurface | null,
): LegendScale {
  if (baseline && current && shouldDrawDiff(baseline, current)) {
    return { peak: sharedPeakOf(baseline, current), shared: true }
  }
  return { peak: current ? current.maxDisplacement : 0, shared: false }
}
