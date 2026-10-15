import * as THREE from 'three'
import { useDocStore } from '../store'
import { isNominalMoldView, moldGuides, type MoldCylinderGuide } from '../moldGuides'

const axes = { x: new THREE.Vector3(1, 0, 0), y: new THREE.Vector3(0, 1, 0), z: new THREE.Vector3(0, 0, 1) }
const colors = { pin: '#63b9ff', socket: '#c4ddf0', sprue: '#ffb854', vent: '#da8aff' }
/** Transparency does not disable picking. Every guide explicitly bypasses raycasting. */
const ignoreRaycast = () => {}

function CylinderGuide({ guide }: { guide: MoldCylinderGuide }) {
  const quaternion = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), axes[guide.axis])
  return <mesh name={guide.label} position={guide.center} quaternion={quaternion} scale={[guide.radius, guide.length, guide.radius]} raycast={ignoreRaycast}>
    <cylinderGeometry args={[1, 1, 1, 24]} />
    <meshBasicMaterial color={colors[guide.kind]} transparent opacity={guide.kind === 'socket' ? 0.45 : 0.28} wireframe={guide.kind === 'socket'} depthWrite={false} side={THREE.DoubleSide} />
  </mesh>
}

export default function MoldConstructionGuides({ nominal = false }: { nominal?: boolean }) {
  const state = useDocStore(state => state)
  const recipe = state.fabricationSettings?.mold
  if (!state.showMoldGuides || !recipe || !state.mesh || state.pendingEdits || state.status !== 'connected' || !isNominalMoldView(nominal, state)) return null
  const guides = moldGuides(recipe, state.mesh.vertices)
  return <group name="Saved nominal mold construction guides">
    {guides.plane && <mesh name="Parting-plane guide" position={guides.plane.center}
      quaternion={new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), axes[guides.plane.axis])}
      raycast={ignoreRaycast}>
      {/* x/y plane rotations swap the transverse order for the x normal. */}
      <planeGeometry args={guides.plane.axis === 'x' ? [guides.plane.size[1], guides.plane.size[0]] : guides.plane.size} />
      <meshBasicMaterial color="#82d5bb" transparent opacity={0.1} depthWrite={false} side={THREE.DoubleSide} />
    </mesh>}
    {guides.cylinders.map(guide => <CylinderGuide key={guide.id} guide={guide} />)}
  </group>
}

export function MoldGuideControls({ nominal = false }: { nominal?: boolean }) {
  const state = useDocStore(state => state)
  const recipe = state.fabricationSettings?.mold
  const available = state.status === 'connected' && !!recipe && !!state.mesh && state.pendingEdits === 0
  const visible = available && isNominalMoldView(nominal, state)
  const notes = available ? moldGuides(recipe!, state.mesh!.vertices).notes : []
  return <div className="mold-guide-controls">
    <label><input type="checkbox" checked={state.showMoldGuides} disabled={!available} onChange={event => state.setShowMoldGuides(event.target.checked)} /> Mold construction guides</label>
    {state.showMoldGuides && <div role="status">
      {!available ? <p>Waiting for a connected, saved recipe and current model.</p> : !visible ? <p>Guides are hidden in deformed, playback and comparison views. Close playback/comparison and turn off Deformed to see them on the undeformed design.</p> : <>
        <p>Saved nominal intent only · mm · input <code>{state.revisionId}</code>. Unsaved recipe text does not move these guides. Fit model includes the visible guides.</p>
        <p>Green: parting plane (visual extent only). Blue: full centred pins; wire outlines: socket extents. Orange: sprue cuts; purple: vent cuts. Cylinders show full construction volumes, not the resulting mold mesh or simulated geometry. Connection, flow and manufacturing fit are unverified.</p>
        {recipe?.compensation && <p>Percentage compensation is saved for the mold export. These nominal guides and the part preview do not show the enlarged cavity. The parting plane, pins and channels remain fixed in world coordinates; physical calibration and their connection to the compensated cavity are unverified.</p>}
        {!!recipe?.channels?.length && <details><summary>Saved channel positions ({recipe.channels.length})</summary><ul>{recipe.channels.map((channel, index) => <li key={channel.id}>Channel {index + 1}{channel.label ? `: ${channel.label}` : ''} · {channel.role} · {channel.axis} axis · centre [{channel.center_xyz_mm.join(', ')}] mm · radius {channel.radius_mm} mm · total length {channel.total_length_mm} mm</li>)}</ul></details>}
        {notes.map(note => <p key={note}>{note}</p>)}
      </>}
    </div>}
    {!recipe && <span> Save a mold recipe in the export tools to show its guides.</span>}
  </div>
}
