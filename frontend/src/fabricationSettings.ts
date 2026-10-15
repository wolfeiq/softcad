import type { DraftSettings, FabricationSettings, FabricationSettingsWithDraft, MoldRecipe } from './types'

/** Merge only against the editor's captured revision, then use the atomic store save. */
export function withDraftSettings(current: FabricationSettings | null, draft: DraftSettings): FabricationSettingsWithDraft {
  if (current?.schema_version === 4) return { schema_version: 4, draft: structuredClone(draft), ...(current.mold ? { mold: structuredClone(current.mold) } : {}) }
  if (current?.schema_version === 3) return { schema_version: 3, draft: structuredClone(draft), ...(current.mold ? { mold: structuredClone(current.mold) } : {}) }
  return current?.schema_version === 2
    ? { schema_version: 2, draft: structuredClone(draft), ...(current.mold ? { mold: structuredClone(current.mold) } : {}) }
    : { schema_version: 1, draft: structuredClone(draft) }
}

export function withMoldRecipe(current: FabricationSettings | null, mold: MoldRecipe): FabricationSettings {
  return { schema_version: 4, mold: { ...structuredClone(mold), channels: structuredClone(mold.channels ?? []), compensation: structuredClone(mold.compensation ?? null) }, ...(current?.draft ? { draft: structuredClone(current.draft) } : {}) }
}
