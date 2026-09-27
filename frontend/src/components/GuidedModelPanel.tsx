import { useCallback, useEffect, useId, useState } from 'react'
import { listMaterials } from '../api'
import { dimensionEdit, recognizeGuidedSwimmer, wallThicknesses, type DimensionGroup, type GuidedSwimmer } from '../guidedModel'
import { useDocStore } from '../store'
import type { MaterialPreset } from '../types'
import './guidedModel.css'

interface Props {
  onCreateSwimmer: () => void
  creating: boolean
  onContinue: () => void
  onAdvanced: () => void
}

const DIMENSIONS = ['length', 'width', 'height']
const format = (value: number) => Number(value.toPrecision(5)).toString()

function HullDiagram() {
  return (
    <svg className="guided-hull-diagram" viewBox="0 0 320 138" role="img" aria-label="Cutaway illustration: a solid hull surrounds a sealed air cavity, with a tail at one end. Illustration is not to scale.">
      <path d="M25 67 L73 55 L73 106 L25 111 Z" fill="#294e56" stroke="#83e3c0" strokeWidth="1.5" />
      <rect x="72" y="36" width="198" height="77" rx="8" fill="#28444b" stroke="#83e3c0" strokeWidth="2" />
      <rect x="89" y="51" width="164" height="47" rx="5" fill="#132333" stroke="#83e3c0" strokeWidth="1.3" strokeDasharray="5 4" />
      <path d="M167 51 V20 H225 M81 103 V126 H130" fill="none" stroke="#a6b9c9" strokeWidth="1" />
      <text x="229" y="24">Air cavity</text>
      <text x="135" y="131">Solid wall</text>
      <text x="21" y="45">Tail</text>
      <path d="M37 48 V68" fill="none" stroke="#a6b9c9" strokeWidth="1" />
    </svg>
  )
}

function DimensionInput({ model, group, axis, disabled, onValidity }: {
  model: GuidedSwimmer
  group: DimensionGroup
  axis: number
  disabled: boolean
  onValidity: (key: string, invalid: boolean) => void
}) {
  const value = (group === 'hull' ? model.hullSize : model.cavitySize)[axis]
  const [draft, setDraft] = useState(String(value))
  const id = useId()
  const key = group + '-' + axis
  const edit = dimensionEdit(model, group, axis, draft)
  const setParam = useDocStore((state) => state.setParam)

  useEffect(() => { setDraft(String(value)) }, [value])
  useEffect(() => { onValidity(key, !!edit.error) }, [key, edit.error, onValidity])

  const commit = () => {
    if (disabled || edit.error || !edit.size || edit.size[axis] === value) return
    setParam((group === 'hull' ? model.hull : model.cavity).id, 'size', edit.size, true)
  }

  return (
    <div className="guided-dimension">
      <label htmlFor={id}>{group === 'hull' ? 'Hull' : 'Air cavity'} {DIMENSIONS[axis]}</label>
      <div className="guided-input-unit">
        <input id={id} type="number" step="any" inputMode="decimal" value={draft} disabled={disabled}
          aria-invalid={!!edit.error} aria-describedby={edit.error ? id + '-error' : undefined}
          onChange={(event) => setDraft(event.target.value)} onBlur={commit}
          onKeyDown={(event) => {
            if (event.key === 'Enter') {
              event.preventDefault()
              event.currentTarget.blur()
            }
          }} />
        <span aria-hidden="true">mm</span>
      </div>
      {edit.error && <p className="guided-field-error" id={id + '-error'} role="alert">{edit.error} This edit has not been applied.</p>}
    </div>
  )
}

function StarterCard({ creating, disabled, primary, onCreate }: {
  creating: boolean; disabled: boolean; primary: boolean; onCreate: () => void
}) {
  return (
    <section className="guided-starter-card" aria-label="Start a swimmer model">
      <HullDiagram />
      <h3>A simple starting shape</h3>
      <p>A hollow body holds a sealed air pocket. A tail is attached at one end. Start here, adjust its dimensions, then check whether it floats.</p>
      <button type="button" className={primary ? 'guided-model-primary' : 'guided-model-secondary'} disabled={disabled} onClick={onCreate}>
        {creating ? 'Creating swimmer…' : 'Start a new swimmer'}
      </button>
      <p className="guided-model-note">Creates a separate project and keeps this design.</p>
    </section>
  )
}

export default function GuidedModelPanel({ onCreateSwimmer, creating, onContinue, onAdvanced }: Props) {
  const nodes = useDocStore((state) => state.nodes)
  const order = useDocStore((state) => state.order)
  const rootId = useDocStore((state) => state.rootId)
  const status = useDocStore((state) => state.status)
  const projectName = useDocStore((state) => state.projectName)
  const solving = useDocStore((state) => state.solving)
  const animating = useDocStore((state) => state.animating)
  const analysisRunning = useDocStore((state) => state.analysisRunning)
  const setParam = useDocStore((state) => state.setParam)
  const errorMessage = useDocStore((state) => state.errorMessage)
  const [materials, setMaterials] = useState<MaterialPreset[]>([])
  const [materialError, setMaterialError] = useState(false)
  const [materialAttempt, setMaterialAttempt] = useState(0)
  const [invalidFields, setInvalidFields] = useState<Record<string, boolean>>({})
  const onValidity = useCallback((key: string, invalid: boolean) => {
    setInvalidFields((previous) => previous[key] === invalid ? previous : { ...previous, [key]: invalid })
  }, [])

  useEffect(() => {
    let cancelled = false
    setMaterialError(false)
    listMaterials().then((value) => { if (!cancelled) setMaterials(value) })
      .catch(() => { if (!cancelled) setMaterialError(true) })
    return () => { cancelled = true }
  }, [materialAttempt])

  const { model, reason } = recognizeGuidedSwimmer(nodes, order, rootId)
  const connected = status === 'connected'
  const busy = creating || solving || animating || analysisRunning
  const disabled = !connected || busy
  const hasBody = !!rootId && order.length > 0
  const invalid = model !== null && Object.values(invalidFields).some(Boolean)
  const walls = model ? wallThicknesses(model) : null
  const chosenMaterial = model ? materials.find((material) => material.key === model.material.params.preset) : null

  return (
    <section className="guided-model-panel" aria-labelledby="guided-model-heading">
      <header className="guided-model-header">
        <span className="guided-model-eyebrow">1 · Model</span>
        <h2 id="guided-model-heading">Build your swimmer</h2>
        <p>The 3D model is your current design. It updates when you finish an edit. Next, you will check how it sits in water.</p>
      </header>

      {!connected && <p className="guided-model-status" role="status">{status === 'connecting' ? 'Loading your project…' : 'Connect to a project to create or edit a model.'}</p>}
      {busy && <p className="guided-model-status" role="status">{creating ? 'Creating your swimmer…' : 'A calculation is running. Model editing will be available when it finishes.'}</p>}

      {model ? (
        <>
          <div className="guided-current-model"><span>Current model</span><strong>{projectName || 'Swimmer'}</strong></div>
          <fieldset className="guided-dimensions" disabled={disabled}>
            <legend>Outer body</legend>
            <p>The outside dimensions of the hollow hull. The tail keeps its current position.</p>
            <div className="guided-dimension-grid">{DIMENSIONS.map((name, axis) => (
              <DimensionInput key={name} model={model} group="hull" axis={axis} disabled={disabled} onValidity={onValidity} />
            ))}</div>
          </fieldset>
          <fieldset className="guided-dimensions" disabled={disabled}>
            <legend>Sealed air pocket</legend>
            <p>The empty space inside the hull. Keep it smaller than the body in every direction so the walls stay closed.</p>
            <div className="guided-dimension-grid">{DIMENSIONS.map((name, axis) => (
              <DimensionInput key={name} model={model} group="cavity" axis={axis} disabled={disabled} onValidity={onValidity} />
            ))}</div>
          </fieldset>
          {walls && <div className="guided-wall-summary" aria-label="Remaining hull wall thickness">
            <strong>Wall thickness left around the air pocket</strong>
            <dl><div><dt>Ends</dt><dd>{format(walls[0])} mm</dd></div><div><dt>Sides</dt><dd>{format(walls[1])} mm</dd></div><div><dt>Top / bottom</dt><dd>{format(walls[2])} mm</dd></div></dl>
            <p>These are geometric gaps. Flotation and wall strength still need their own checks.</p>
          </div>}
          <div className="guided-material-field">
            <label htmlFor="guided-hull-material">Body material</label>
            <select id="guided-hull-material" value={String(model.material.params.preset)} disabled={disabled || !materials.length}
              onChange={(event) => {
                if (materials.some((material) => material.key === event.target.value)) {
                  setParam(model.material.id, 'preset', event.target.value, true)
                }
              }}>
              {!chosenMaterial && <option value={String(model.material.params.preset)}>{materialError ? 'Current material · choices unavailable' : materials.length ? 'Current material · not in preset list' : 'Loading materials…'}</option>}
              {materials.map((material) => <option key={material.key} value={material.key}>{material.name} · {format(material.rho)} kg/m³</option>)}
            </select>
            <p>Material density changes how heavy the body is. These presets use reference values, not measurements of your material.</p>
            {materialError && <p className="guided-field-error">Could not load material choices. <button type="button" className="guided-inline-button" onClick={() => setMaterialAttempt((attempt) => attempt + 1)}>Retry</button></p>}
          </div>
          <p className="guided-save-note">Press Enter or leave a dimension field to apply it. Every applied change clears previous analysis results, so you can check the updated shape.</p>
        </>
      ) : hasBody ? (
        <div className="guided-other-model">
          <span className="guided-model-eyebrow">Current model</span>
          <h3>{projectName || 'Your design'}</h3>
          <p>{reason}</p>
          <button type="button" className="guided-model-secondary" disabled={disabled} onClick={onAdvanced}>Open Advanced CAD</button>
        </div>
      ) : null}

      {errorMessage && <p className="guided-field-error" role="alert">{errorMessage}</p>}
      {hasBody && <div className="guided-model-next">
        <button type="button" className="guided-model-primary" disabled={disabled || invalid} onClick={onContinue}>Next: check flotation <span aria-hidden="true">→</span></button>
        <p>{invalid ? 'Fix the highlighted dimension before continuing.' : 'The next step checks this model. It does not change your design.'}</p>
        {model && <button type="button" className="guided-inline-button" disabled={disabled} onClick={onAdvanced}>Open Advanced CAD</button>}
      </div>}
      <StarterCard creating={creating} disabled={disabled} primary={!hasBody} onCreate={onCreateSwimmer} />
    </section>
  )
}
