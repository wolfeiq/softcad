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
 *
 * So a module runs if it is `.ts`, pulls nothing from a `.tsx`, writes explicit
 * extensions on relative imports, and uses only ERASABLE TypeScript — strip-only
 * mode refuses `enum`, `namespace` and parameter properties, which no file here
 * uses today. The first three conditions apply TRANSITIVELY: an imported
 * `./x.ts` must satisfy them too, or the import fails rather than the importer.
 *
 * Three things that were given as the reason and are not. IMPORT-FREENESS: a
 * `.ts` importing `three` runs fine. The `.tsx` EXTENSION ALONE: `store.ts` is a
 * `.ts` file that still cannot run, and adding explicit extensions to its
 * specifiers makes it run, which is what identifies the real cause. And any of
 * the first three conditions taken as SUFFICIENT: the last row is a module that
 * satisfies all of them and is still refused.
 *
 * Corrected across #55 after three audits. This comment is the one place that
 * states the rule; every other site points here rather than restating it,
 * because eight paraphrases are how the wrong reason survived four
 * corrections — including two corrections that each missed a copy.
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
 * six tier pairs have no vertex correspondence at all, and `retainBaseline`
 * keeps only a *different* tier, so the pair a user actually produces is
 * usually the incomparable one.
 */

export interface DiffSurface {
  /** Which tier produced it, for the label. */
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
 * Refuses a pair from the same tier. `retainBaseline` already keeps only a
 * different tier, so this should not arise — but two surfaces of the same tier
 * at the same settings are the same answer twice, and drawing them side by side
 * would invite the reader to find a difference that is not there.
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

/** What the displacement legend must print, for whichever view is on screen.
 *
 * Gated on `shouldDrawDiff` and not on a re-derived `baseline && current`:
 * that predicate is what the viewport switches on, so the legend follows it
 * automatically rather than needing a matching edit every time the rule for
 * drawing a pair changes. Re-deriving the condition here is how the legend
 * came to disagree with the viewport in the first place.
 *
 * The fallback is the current solve's own peak, which is correct whenever one
 * surface is drawn alone — and also whenever the pair is refused, since then
 * the viewport draws the current solve by itself.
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
