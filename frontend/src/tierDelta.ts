/** Comparing one solve tier against another, on the same part.
 *
 * Split out of `store.ts` with no imports of its own, which keeps it to pure
 * arithmetic a check can call directly rather than only typecheck. (That is
 * not why node CAN run it -- a `.ts` importing `zustand` runs fine, measured.
 * What puts `store.ts` out of reach is its extensionless specifiers. See
 * `tierDiff.ts`'s header for the full rule.) The frontend has no test runner, and
 * the rule below — which of two results to keep — is the kind that reads
 * correct and behaves wrong.
 *
 * The problem it exists for: `requestSolve('tier2')` used to overwrite the
 * Tier 1 result outright. The approximate picture the user had been reading
 * disappeared at the exact moment there was something to check it against,
 * which is what allows a preview tier to be quietly authoritative.
 */

export interface SolveData {
  vertices: Float32Array
  faces: Uint32Array
  displacementNormalized: Float32Array
  maxDisplacement: number
  converged: boolean
  steps: number
  quality: string
  /** What the mesher and solver said while producing this result. Empty is
   *  the common case; a non-empty list is the tool telling the user something
   *  about the number it just gave them. */
  notes: string[]
}

/** Tier labels for the comparison readout, matching the quality selector. */
const TIER_LABELS: Record<string, string> = {
  preview: 'Tier 1 preview',
  accurate: 'Tier 1 refined',
  tier2: 'Tier 2',
  tier2_p2: 'Tier 2 quadratic',
}

export function tierLabel(quality: string): string {
  return TIER_LABELS[quality] ?? quality
}

/** Which result to keep as the baseline when `next` arrives.
 *
 * Only a *different* tier is worth holding: re-running the same one is a
 * repeat, not a comparison, so it keeps whichever other tier is already
 * held. Without that clause a second click of Solve would move the current
 * tier into the baseline slot, leave both slots on the same tier, and erase
 * the contrast — silently, since the readout would simply stop rendering.
 */
export function retainBaseline(
  current: SolveData | null,
  baseline: SolveData | null,
  next: SolveData,
): SolveData | null {
  if (current && current.quality !== next.quality) return current
  return baseline
}

export interface SolveDelta {
  current: SolveData
  baseline: SolveData
  /** `current / baseline`, so 1.6 reads "the accurate tier found 1.6x". */
  ratio: number
  /** Signed fraction, for the sign and the percentage in the readout. */
  fraction: number
}

/** The two retained results as a comparison, or null if there is no pair.
 *
 * Refuses a baseline whose `maxDisplacement` is zero rather than reporting an
 * infinite ratio. An undeflected baseline is a real outcome — nothing loaded,
 * or a solve that never moved — and dividing by it would print `Infinity%`
 * under a number the user is being asked to distrust.
 */
export function solveDelta(
  current: SolveData | null,
  baseline: SolveData | null,
): SolveDelta | null {
  if (!current || !baseline) return null
  if (current.quality === baseline.quality) return null
  if (!(baseline.maxDisplacement > 0)) return null
  const ratio = current.maxDisplacement / baseline.maxDisplacement
  return { current, baseline, ratio, fraction: ratio - 1 }
}
