import { useEffect, useMemo, useRef } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { OrbitControls, GizmoHelper, GizmoViewport, Grid, Html } from '@react-three/drei'
import * as THREE from 'three'
import { tierLabel, useDocStore } from '../store'
import MoldConstructionGuides from './MoldConstructionGuides'
import { isNominalMoldView, moldGuides } from '../moldGuides'
import {
  diffLayout, labelAnchor, laidOutBounds, rescaleToSharedPeak, shouldDrawDiff,
} from '../tierDiff'

/** What `TierSurface` needs from a solve, which is less than a `SolveData`. */
interface SolveLike {
  quality: string
  maxDisplacement: number
  vertices: Float32Array
  faces: Uint32Array
  displacementNormalized: Float32Array
}

// Viridis stops: perceptually uniform and colorblind-safe, so a stiffness
// ramp reads correctly as an ordered scale rather than as arbitrary hues.
const VIRIDIS: [number, number, number][] = [
  [0.267, 0.005, 0.329],
  [0.283, 0.141, 0.458],
  [0.254, 0.265, 0.53],
  [0.207, 0.372, 0.553],
  [0.164, 0.471, 0.558],
  [0.128, 0.567, 0.551],
  [0.135, 0.659, 0.518],
  [0.267, 0.749, 0.441],
  [0.478, 0.821, 0.318],
  [0.741, 0.873, 0.15],
  [0.993, 0.906, 0.144],
]

function viridis(t: number): [number, number, number] {
  const x = Math.min(Math.max(t, 0), 1) * (VIRIDIS.length - 1)
  const i = Math.min(Math.floor(x), VIRIDIS.length - 2)
  const f = x - i
  const a = VIRIDIS[i]
  const b = VIRIDIS[i + 1]
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f]
}

// Deformation ramp: calm blue at rest through to warm red at peak
// displacement. Distinct from the stiffness ramp on purpose — the two modes
// answer different questions and should never be confused for each other.
function deformationColor(t: number): [number, number, number] {
  const x = Math.min(Math.max(t, 0), 1)
  const stops: [number, number, number][] = [
    [0.23, 0.37, 0.65],
    [0.35, 0.68, 0.78],
    [0.72, 0.84, 0.55],
    [0.93, 0.7, 0.32],
    [0.83, 0.29, 0.24],
  ]
  const s = x * (stops.length - 1)
  const i = Math.min(Math.floor(s), stops.length - 2)
  const f = s - i
  const a = stops[i]
  const b = stops[i + 1]
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f]
}

/** One solved surface, drawn at an x-offset and coloured against a shared peak.
 *
 * The shared peak is the point. `displacementNormalized` is each surface's own
 * peak, so drawing both straight from it paints the under-predicting tier
 * exactly like the stiffer one — Tier 1 reaches 0.36-0.56 of closed form and
 * Tier 2 0.58-0.73, and per-surface normalisation hides precisely the gap the
 * toolbar readout quantifies.
 */
function TierSurface({
  surface, offsetX, sharedPeak,
}: {
  surface: SolveLike
  offsetX: number
  sharedPeak: number
}) {
  const geometry = useMemo(() => {
    if (surface.vertices.length === 0) return null
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.BufferAttribute(surface.vertices, 3))
    geo.setIndex(new THREE.BufferAttribute(surface.faces, 1))

    const colors = new Float32Array(surface.displacementNormalized.length * 3)
    const c = new THREE.Color()
    for (let i = 0; i < surface.displacementNormalized.length; i++) {
      const scalar = rescaleToSharedPeak(
        surface.displacementNormalized[i], surface.maxDisplacement, sharedPeak)
      const [r, g, b] = deformationColor(scalar)
      c.setRGB(r, g, b, THREE.SRGBColorSpace)
      colors[i * 3] = c.r
      colors[i * 3 + 1] = c.g
      colors[i * 3 + 2] = c.b
    }
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3))
    geo.computeVertexNormals()
    return geo
  }, [surface, sharedPeak])

  // WHICH SURFACE IS WHICH, ON SCREEN. `diffLayout` places the pair
  // symmetrically about the origin, so before this the only thing telling a
  // reader which side held the retained tier was left/right ordering — and
  // the toolbar readout names both tiers without naming a side. The same
  // `Html` caption the material comparison already uses, so this adds no
  // dependency and no new CSS.
  const labelAt = useMemo(() => labelAnchor(surface.vertices), [surface.vertices])

  if (!geometry) return null
  return (
    <group position={[offsetX, 0, 0]}>
      <mesh geometry={geometry}>
        <meshStandardMaterial vertexColors side={THREE.DoubleSide} roughness={0.55} metalness={0.05} />
      </mesh>
      <Html position={labelAt} center distanceFactor={140} className="compare-label">
        <div className="compare-label-name">{tierLabel(surface.quality)}</div>
        <div className="compare-label-meta">
          peak {surface.maxDisplacement.toFixed(2)} mm
        </div>
      </Html>
    </group>
  )
}

/** The retained tier beside the current one, on one scale.
 *
 * **Side by side, not superimposed**, for the reason recorded above: two
 * surfaces in the same place z-fight and read as rendering corruption. And not
 * a coloured per-vertex difference either — that is undefined for the pair
 * `baselineSolve` holds. Both Tier 1 qualities mesh the part identically (191
 * nodes on `loaded_finger`), but Tier 2 goes through tetgen and produced 42705
 * elements on that same part, so there is no vertex correspondence to difference
 * across five of the six QUALITY pairs.
 */
function TierDiffView() {
  const solve = useDocStore((s) => s.solve)
  const baseline = useDocStore((s) => s.baselineSolve)

  const layout = useMemo(
    () => (solve && baseline ? diffLayout(baseline, solve) : null),
    [solve, baseline])

  if (!solve || !baseline || !layout) return null
  return (
    <>
      <TierSurface surface={baseline} offsetX={layout.offsets[0]}
                   sharedPeak={layout.sharedPeak} />
      <TierSurface surface={solve} offsetX={layout.offsets[1]}
                   sharedPeak={layout.sharedPeak} />
    </>
  )
}

function SolvedView() {
  const solve = useDocStore((s) => s.solve)

  const geometry = useMemo(() => {
    if (!solve || solve.vertices.length === 0) return null
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.BufferAttribute(solve.vertices, 3))
    geo.setIndex(new THREE.BufferAttribute(solve.faces, 1))

    const colors = new Float32Array(solve.displacementNormalized.length * 3)
    const c = new THREE.Color()
    for (let i = 0; i < solve.displacementNormalized.length; i++) {
      const [r, g, b] = deformationColor(solve.displacementNormalized[i])
      c.setRGB(r, g, b, THREE.SRGBColorSpace)
      colors[i * 3] = c.r
      colors[i * 3 + 1] = c.g
      colors[i * 3 + 2] = c.b
    }
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3))
    geo.computeVertexNormals()
    return geo
  }, [solve])

  if (!geometry) return null

  return (
    <mesh geometry={geometry}>
      <meshStandardMaterial vertexColors side={THREE.DoubleSide} roughness={0.55} metalness={0.05} />
    </mesh>
  )
}

function MeshView({ nominal = false }: { nominal?: boolean }) {
  const mesh = useDocStore((s) => s.mesh)
  const nodes = useDocStore((s) => s.nodes)
  const selectedNodeId = useDocStore((s) => s.selectedNodeId)
  const pickFeatureInto = useDocStore((s) => s.pickFeatureInto)

  // Click-to-pick is armed only while a provenance selector is selected.
  // Otherwise a stray click on the model would silently re-anchor whatever
  // boundary condition happened to be highlighted, which is an edit the user
  // did not ask for and cannot see they made.
  const selected = selectedNodeId ? nodes[selectedNodeId] : null
  const picking =
    !nominal && !!selected && (selected.params.selector_kind as string) === 'provenance'
  const viewMode = useDocStore((s) => s.viewMode)
  const showStiffness = !nominal && viewMode === 'stiffness' && !!mesh?.stiffness

  const geometry = useMemo(() => {
    if (!mesh || mesh.vertices.length === 0) return null
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.BufferAttribute(mesh.vertices, 3))
    geo.setIndex(new THREE.BufferAttribute(mesh.faces, 1))

    if (showStiffness && mesh.stiffness) {
      const colors = new Float32Array(mesh.stiffness.length * 3)
      const c = new THREE.Color()
      for (let i = 0; i < mesh.stiffness.length; i++) {
        const [r, g, b] = viridis(mesh.stiffness[i])
        // viridis stops are sRGB; three.js reads buffer colors as already
        // being in the linear working space, so convert or the ramp renders
        // washed out.
        c.setRGB(r, g, b, THREE.SRGBColorSpace)
        colors[i * 3] = c.r
        colors[i * 3 + 1] = c.g
        colors[i * 3 + 2] = c.b
      }
      geo.setAttribute('color', new THREE.BufferAttribute(colors, 3))
    }

    geo.computeVertexNormals()
    return geo
  }, [mesh, showStiffness])

  if (!geometry) return null

  return (
    <mesh
      geometry={geometry}
      // Picking is on the REST mesh on purpose. A solved view is displaced,
      // so a click on it names a point the geometry no longer occupies —
      // the kernel would resolve it against the undeformed field and answer
      // about the wrong place.
      onClick={(event) => {
        if (!picking || !selectedNodeId) return
        event.stopPropagation()
        const p = event.point
        pickFeatureInto(selectedNodeId, [p.x, p.y, p.z])
      }}
    >
      {/* `vertexColors` is compiled into the shader, so flipping it on an
          existing material needs a recompile. Keying the material forces a
          fresh instance instead, which is what actually makes the toggle
          take effect. */}
      <meshStandardMaterial
        key={showStiffness ? 'stiffness' : 'solid'}
        color={showStiffness ? '#ffffff' : '#e7a36b'}
        vertexColors={showStiffness}
        side={THREE.DoubleSide}
        roughness={0.5}
        metalness={0.05}
      />
    </mesh>
  )
}

/** Frame the model in view.
 *
 * Parts here span two orders of magnitude — a 10mm hinge web and a 130mm
 * gripper — so a fixed camera either buries the small ones in the grid or
 * puts the viewer inside the large ones. Fitting runs when a project's first
 * mesh arrives and whenever the user asks, but not on every mesh: refitting
 * mid-drag would swim the camera around while the user is trying to judge a
 * parameter change.
 *
 * The side-by-side views — a material comparison, and a retained
 * different-QUALITY result — are framed over the whole laid-out row rather than
 * one copy. Neither is in the dependency list, deliberately: adding them would
 * refit on every solve, which is the swimming this rule exists to prevent, so
 * a pair appearing does not by itself move the camera and pressing Fit view
 * frames what is drawn.
 *
 * Not quite never, and the exception is worth knowing rather than denying: a
 * dep that IS listed can re-run the effect in a render where a pair has just
 * become current. Clearing an animation does that — `animation` is a dep, and
 * dropping it can reveal a retained different-quality pair in the same render, so
 * the camera jumps to frame it. That is the same mechanism as the older
 * `!comparison` term and is probably what a user wants there; it is recorded
 * here so the next reader does not take the general rule as absolute.
 */
function FitCamera({ nominal = false }: { nominal?: boolean }) {
  const mesh = useDocStore((s) => s.mesh)
  const animation = useDocStore((s) => s.animation)
  const comparison = useDocStore((s) => s.comparison)
  const solve = useDocStore((s) => s.solve)
  const baselineSolve = useDocStore((s) => s.baselineSolve)
  const showSolved = useDocStore((s) => s.showSolved)
  const fitToken = useDocStore((s) => s.fitToken)
  const projectId = useDocStore((s) => s.projectId)
  const showMoldGuides = useDocStore((s) => s.showMoldGuides)
  const fabricationSettings = useDocStore((s) => s.fabricationSettings)
  const pendingEdits = useDocStore((s) => s.pendingEdits)
  const status = useDocStore((s) => s.status)
  const { camera, controls } = useThree()
  const fittedFor = useRef<string | null>(null)
  // `fitToken` is a monotonic counter that is never reset — not by `connect`,
  // not by a project change. Testing `fitToken === 0` therefore disabled this
  // whole guard permanently the first time the user pressed Fit view, and
  // every mesh message refitted from then on. Dragging a slider sends an
  // uncommitted `set_param` per tick and the server answers each with a mesh,
  // so that is exactly the swimming the rule above forbids. Held in a ref, the
  // same shape `fittedFor` already uses for the project.
  const fittedToken = useRef(0)

  // The SAME predicate the view switch uses, in the same precedence: a
  // comparison or an animation wins, and only then does a retained
  // different-quality result turn the solved view into a side-by-side pair.
  // Asking `shouldDrawDiff` rather than re-testing the qualities here is the
  // point — a camera that decided for itself when a pair is drawn would frame
  // the wrong thing exactly when the two rules disagreed.
  const diffPair =
    !nominal && !comparison && !animation && showSolved && shouldDrawDiff(baselineSolve, solve)

  useEffect(() => {
    if (!mesh || mesh.vertices.length === 0) return
    const isNewProject = fittedFor.current !== projectId
    const asked = fitToken !== fittedToken.current
    if (!isNewProject && !asked && (nominal || (!animation && !comparison && !diffPair))) return
    fittedFor.current = projectId
    fittedToken.current = fitToken

    const box = new THREE.Box3()
    const point = new THREE.Vector3()
    const expand = (buf: Float32Array) => {
      for (let i = 0; i < buf.length; i += 3) {
        box.expandByPoint(point.set(buf[i], buf[i + 1], buf[i + 2]))
      }
    }

    // Frame the *whole animation*, not just the rest shape. A soft part can
    // deform by more than its own length, so a view fitted to the undeformed
    // geometry loses the tip exactly when it becomes the interesting part —
    // and refitting per frame would swim the camera while it plays.
    if (!nominal && comparison) {
      // the parts are laid out side by side, so the framed span is the whole
      // row — fitting to one copy would push the others off screen
      const n = comparison.materials.length
      let lo = Infinity
      let hi = -Infinity
      for (const material of comparison.materials) {
        for (const frame of material.frames) {
          for (let i = 0; i < frame.length; i += 3) {
            if (frame[i] < lo) lo = frame[i]
            if (frame[i] > hi) hi = frame[i]
          }
        }
      }
      const spacing = Math.max((Number.isFinite(hi - lo) ? hi - lo : 1) * 1.35, 1)
      for (const [index, material] of comparison.materials.entries()) {
        const dx = (index - (n - 1) / 2) * spacing
        for (const frame of material.frames) {
          for (let i = 0; i < frame.length; i += 3) {
            box.expandByPoint(point.set(frame[i] + dx, frame[i + 1], frame[i + 2]))
          }
        }
      }
    } else if (!nominal && animation) {
      for (const frame of animation.frames) expand(frame)
    } else if (diffPair && baselineSolve && solve) {
      // Same reason as the comparison branch above: the pair is laid out side
      // by side, so the framed span is the whole row. Fitting to one copy's
      // extent is worse than it sounds for a TWO-item row -- the box lands on
      // the gap between the copies and clips both, rather than framing one of
      // them. Computed from the seed part's bbox, the pair's half-diagonal is
      // 34.65 against the single copy's 25.38, 36.5% larger, and worse for any
      // part whose long axis is x.
      //
      // `laidOutBounds` rather than a second copy of the 1.35 spacing
      // constant. The offsets the camera frames and the offsets the surfaces
      // are drawn at have to be the same numbers, and this project's history
      // is that two places computing one answer drift apart. It also lives in
      // a plain `.ts` module so `npm run check` can execute it, which it
      // cannot do to anything in this `.tsx` file. `tierDiff.ts`'s header
      // has the measured rule; this comment does not restate it.
      const bounds = laidOutBounds(baselineSolve, solve)
      box.expandByPoint(point.set(...bounds.min))
      box.expandByPoint(point.set(...bounds.max))
    } else {
      expand(mesh.vertices)
    }
    if (showMoldGuides && fabricationSettings?.mold && status === 'connected' && !pendingEdits &&
      isNominalMoldView(nominal, { comparison, animation, showSolved, solve })) {
      const bounds = moldGuides(fabricationSettings.mold, mesh.vertices).bounds
      if (bounds) for (const corner of bounds) box.expandByPoint(point.set(...corner))
    }
    const centre = box.getCenter(new THREE.Vector3())
    const radius = box.getSize(new THREE.Vector3()).length() / 2 || 1

    const perspective = camera as THREE.PerspectiveCamera
    const distance = (radius / Math.sin((perspective.fov * Math.PI) / 360)) * 1.15
    const direction = new THREE.Vector3(0.75, -0.75, 0.5).normalize()
    perspective.position.copy(centre).addScaledVector(direction, distance)
    perspective.near = Math.max(distance / 1000, 0.01)
    perspective.far = distance * 100
    perspective.updateProjectionMatrix()

    const orbit = controls as unknown as { target: THREE.Vector3; update: () => void } | null
    if (orbit?.target) {
      orbit.target.copy(centre)
      orbit.update()
    } else {
      perspective.lookAt(centre)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mesh, animation, fitToken, projectId, nominal])

  return null
}

function AnimationView() {
  const animation = useDocStore((s) => s.animation)
  const frameIndex = useDocStore((s) => s.frameIndex)
  const playing = useDocStore((s) => s.playing)
  const setFrame = useDocStore((s) => s.setFrame)

  const meshRef = useRef<THREE.Mesh>(null)
  const elapsed = useRef(0)

  // One geometry reused across frames, with its buffers rewritten in place.
  // Rebuilding it every frame would allocate and upload a fresh mesh 24 times
  // a second and stutter exactly where smoothness is the whole point.
  const geometry = useMemo(() => {
    if (!animation || animation.frames.length === 0) return null
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.BufferAttribute(animation.frames[0].slice(), 3))
    geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(animation.frames[0].length), 3))
    geo.setIndex(new THREE.BufferAttribute(animation.faces, 1))
    return geo
  }, [animation])

  useFrame((_, delta) => {
    if (!animation || !geometry) return

    if (playing) {
      elapsed.current += delta
      const perFrame = 1 / 24
      if (elapsed.current >= perFrame) {
        elapsed.current = 0
        setFrame((frameIndex + 1) % animation.frames.length)
      }
    }

    const index = Math.min(frameIndex, animation.frames.length - 1)
    const positions = animation.frames[index]
    const magnitudes = animation.displacement[index]

    const posAttr = geometry.getAttribute('position') as THREE.BufferAttribute
    const colAttr = geometry.getAttribute('color') as THREE.BufferAttribute
    ;(posAttr.array as Float32Array).set(positions)
    posAttr.needsUpdate = true

    const colours = colAttr.array as Float32Array
    const c = new THREE.Color()
    for (let i = 0; i < magnitudes.length; i++) {
      const [r, g, b] = deformationColor(magnitudes[i])
      c.setRGB(r, g, b, THREE.SRGBColorSpace)
      colours[i * 3] = c.r
      colours[i * 3 + 1] = c.g
      colours[i * 3 + 2] = c.b
    }
    colAttr.needsUpdate = true
    geometry.computeVertexNormals()
  })

  if (!geometry) return null

  return (
    <mesh ref={meshRef} geometry={geometry}>
      <meshStandardMaterial vertexColors side={THREE.DoubleSide} roughness={0.55} metalness={0.05} />
    </mesh>
  )
}

/** One material's deforming surface, drawn at an x-offset from the others. */
function ComparedMaterialView({
  material,
  faces,
  offsetX,
}: {
  material: { name: string; youngsModulus: number; peak: number; frames: Float32Array[]; displacement: Float32Array[] }
  faces: Uint32Array
  offsetX: number
}) {
  const frameIndex = useDocStore((s) => s.frameIndex)

  const geometry = useMemo(() => {
    if (material.frames.length === 0) return null
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.BufferAttribute(material.frames[0].slice(), 3))
    geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(material.frames[0].length), 3))
    // the index buffer is shared with every other material by construction,
    // so it is set rather than copied
    geo.setIndex(new THREE.BufferAttribute(faces, 1))
    return geo
  }, [material, faces])

  // Sit the caption above the part's own top, taken from the rest shape so
  // it stays put while the part moves. A label pinned to the group origin
  // lands wherever the model happens to be authored around — usually inside
  // the geometry for anything extruded up from z = 0.
  const labelAt = useMemo<[number, number, number]>(() => {
    const rest = material.frames[0]
    if (!rest || rest.length === 0) return [0, 0, 0]
    let top = -Infinity
    let sumX = 0
    let sumY = 0
    const n = rest.length / 3
    for (let i = 0; i < rest.length; i += 3) {
      sumX += rest[i]
      sumY += rest[i + 1]
      if (rest[i + 2] > top) top = rest[i + 2]
    }
    return [sumX / n, sumY / n, top]
  }, [material])

  useFrame(() => {
    if (!geometry) return
    const index = Math.min(frameIndex, material.frames.length - 1)
    const positions = material.frames[index]
    const magnitudes = material.displacement[index]

    const posAttr = geometry.getAttribute('position') as THREE.BufferAttribute
    const colAttr = geometry.getAttribute('color') as THREE.BufferAttribute
    ;(posAttr.array as Float32Array).set(positions)
    posAttr.needsUpdate = true

    const colours = colAttr.array as Float32Array
    const c = new THREE.Color()
    for (let i = 0; i < magnitudes.length; i++) {
      // `magnitudes` is already normalized against the peak across ALL
      // materials, so the same colour means the same millimetres in every
      // part on screen. That shared scale is the entire point: normalizing
      // each material to its own peak would paint them identically.
      const [r, g, b] = deformationColor(magnitudes[i])
      c.setRGB(r, g, b, THREE.SRGBColorSpace)
      colours[i * 3] = c.r
      colours[i * 3 + 1] = c.g
      colours[i * 3 + 2] = c.b
    }
    colAttr.needsUpdate = true
    geometry.computeVertexNormals()
  })

  if (!geometry) return null

  const modulus =
    material.youngsModulus >= 1e6
      ? `${(material.youngsModulus / 1e6).toFixed(1)} MPa`
      : `${(material.youngsModulus / 1e3).toFixed(0)} kPa`

  return (
    <group position={[offsetX, 0, 0]}>
      <mesh geometry={geometry}>
        <meshStandardMaterial vertexColors side={THREE.DoubleSide} roughness={0.55} metalness={0.05} />
      </mesh>
      <Html position={labelAt} center distanceFactor={140} className="compare-label">
        <div className="compare-label-name">{material.name}</div>
        <div className="compare-label-meta">
          {modulus} · peak {material.peak.toFixed(2)} mm
        </div>
      </Html>
    </group>
  )
}

function ComparisonView() {
  const comparison = useDocStore((s) => s.comparison)
  const frameIndex = useDocStore((s) => s.frameIndex)
  const playing = useDocStore((s) => s.playing)
  const setFrame = useDocStore((s) => s.setFrame)
  const elapsed = useRef(0)

  // Every material is laid out against the same span, measured across all of
  // them: spacing them by their own deformed widths would put the softest
  // part in a wider slot and read as a layout difference rather than a
  // material one.
  const { spacing, count } = useMemo(() => {
    if (!comparison || comparison.materials.length === 0) return { spacing: 0, count: 0 }
    let lo = Infinity
    let hi = -Infinity
    for (const material of comparison.materials) {
      for (const frame of material.frames) {
        for (let i = 0; i < frame.length; i += 3) {
          if (frame[i] < lo) lo = frame[i]
          if (frame[i] > hi) hi = frame[i]
        }
      }
    }
    const width = Number.isFinite(hi - lo) ? hi - lo : 1
    return { spacing: Math.max(width * 1.35, 1), count: comparison.materials.length }
  }, [comparison])

  const frames = comparison?.materials[0]?.frames.length ?? 0

  useFrame((_, delta) => {
    if (!playing || frames === 0) return
    elapsed.current += delta
    if (elapsed.current >= 1 / 24) {
      elapsed.current = 0
      setFrame((frameIndex + 1) % frames)
    }
  })

  if (!comparison) return null

  // softest first, left to right: the eye reads the extreme of the range
  // first and the ordering carries the answer
  const ordered = [...comparison.materials].sort((a, b) => a.youngsModulus - b.youngsModulus)

  return (
    <>
      {ordered.map((material, index) => (
        <ComparedMaterialView
          key={material.name}
          material={material}
          faces={comparison.faces}
          offsetX={(index - (count - 1) / 2) * spacing}
        />
      ))}
    </>
  )
}

/** Draw the obstacles an ObstacleContact node holds the part against.
 *
 * Without this a part resting on a floor looks like a part that stopped
 * deforming for no reason, and one configured to miss the floor entirely
 * looks identical to one the solver ignored. Both read as a broken solve.
 *
 * Drawn from the node's own parameter description rather than from kernel
 * geometry: the obstacle is rigid and is never meshed, so there is nothing to
 * fetch — and drawing it from the same numbers the solver decodes means the
 * picture cannot disagree with the physics.
 *
 * Kinds must stay in step with `tree.nodes.OBSTACLE_KINDS`; a kind decoded by
 * the kernel and missing here is an invisible wall. `tests/test_tree.py`
 * enforces that.
 */
const OBSTACLE_KINDS_DRAWN = ['plane', 'sphere', 'box'] as const

function ObstacleView() {
  const nodes = useDocStore((s) => s.nodes)
  const order = useDocStore((s) => s.order)

  const obstacles = useMemo(
    () =>
      order
        .filter((id) => nodes[id]?.type === 'ObstacleContact')
        .map((id) => ({ id, obstacle: (nodes[id].params.obstacle ?? {}) as Record<string, unknown> })),
    [nodes, order],
  )

  if (!obstacles.length) return null

  return (
    <>
      {obstacles.map(({ id, obstacle }) => {
        const declared = (obstacle.kind as string) ?? 'plane'
        // An unrecognised kind must not silently fall through to a floor: an
        // obstacle drawn in the wrong place is worse than one not drawn, so
        // it is skipped and left visibly absent.
        if (!(OBSTACLE_KINDS_DRAWN as readonly string[]).includes(declared)) return null
        const kind = declared
        // Translucent and unlit-ish, and never writing depth: the obstacle is
        // context, not the subject, and a solid one would hide the very
        // contact the user added it to see.
        const material = (
          <meshStandardMaterial
            color="#c98f5a"
            transparent
            opacity={0.22}
            depthWrite={false}
            side={THREE.DoubleSide}
            roughness={0.8}
          />
        )

        if (kind === 'sphere') {
          const c = (obstacle.center as number[]) ?? [0, 0, 0]
          return (
            <mesh key={id} position={[c[0], c[1], c[2]]}>
              <sphereGeometry args={[(obstacle.radius as number) ?? 10, 48, 32]} />
              {material}
            </mesh>
          )
        }

        if (kind === 'box') {
          const c = (obstacle.center as number[]) ?? [0, 0, 0]
          const s = (obstacle.size as number[]) ?? [40, 40, 10]
          return (
            <mesh key={id} position={[c[0], c[1], c[2]]}>
              <boxGeometry args={[s[0], s[1], s[2]]} />
              {material}
            </mesh>
          )
        }

        // plane: a quad large enough to read as unbounded. The kernel's
        // half_space is solid on the -normal side, so the drawn surface is
        // the boundary and the solid half is below it for normal +z.
        const p = (obstacle.point as number[]) ?? [0, 0, 0]
        const n = (obstacle.normal as number[]) ?? [0, 0, 1]
        // Only axis-aligned normals are offered by the editor; a general
        // normal still orients correctly via the default +Z quad normal.
        const quat = new THREE.Quaternion().setFromUnitVectors(
          new THREE.Vector3(0, 0, 1),
          new THREE.Vector3(n[0], n[1], n[2]).normalize(),
        )
        return (
          <mesh key={id} position={[p[0], p[1], p[2]]} quaternion={quat}>
            <planeGeometry args={[400, 400]} />
            {material}
          </mesh>
        )
      })}
    </>
  )
}

function Scene() {
  const solve = useDocStore((s) => s.solve)
  const showSolved = useDocStore((s) => s.showSolved)
  const animation = useDocStore((s) => s.animation)
  const comparison = useDocStore((s) => s.comparison)
  const baselineSolve = useDocStore((s) => s.baselineSolve)

  // Only one *kind* of view is drawn at a time. Two surfaces in the same
  // place overlap closely enough to z-fight, which reads as rendering
  // corruption rather than as a comparison — which is why the material
  // comparison lays its copies out side by side instead of superimposing
  // them.
  if (comparison) return <ComparisonView />
  if (animation) return <AnimationView />
  // A retained result of a DIFFERENT QUALITY turns the solved view into a
  // comparison. `shouldDrawDiff` refuses a repeated QUALITY: that is the same
  // answer twice, and drawing it side by side invites the reader to find a
  // difference that is not there.
  if (showSolved && shouldDrawDiff(baselineSolve, solve)) return <TierDiffView />
  return isNominalMoldView(false, { comparison, animation, showSolved, solve }) ? <MeshView /> : <SolvedView />
}

export default function Viewport({ nominal = false, studio = false }: { nominal?: boolean; studio?: boolean }) {
  return (
    <Canvas
      camera={{ position: [70, -70, 55], up: [0, 0, 1], fov: 45, near: 0.1, far: 2000 }}
      // Z-up, matching the kernel and every parametric CAD tool's
      // convention. Three.js defaults to Y-up, which silently laid every
      // part on its side: a finger extruded along +z read as lying flat on
      // the ground plane instead of standing up, and gravity's default
      // (0, 0, -1) pointed sideways on screen.
      onCreated={({ camera }) => {
        camera.up.set(0, 0, 1)
        camera.lookAt(0, 0, 10)
      }}
    >
      <color attach="background" args={[studio ? '#163e34' : '#eeede7']} />
      <ambientLight intensity={0.6} />
      <directionalLight position={[50, -30, 80]} intensity={1.0} castShadow />
      <directionalLight position={[-40, 30, 20]} intensity={0.3} />
      {/* Grid is authored in the XZ plane, so rotate it onto XY to become
          the Z-up ground plane. */}
      <Grid
        args={[200, 200]}
        cellSize={studio ? 10 : 1}
        sectionSize={studio ? 50 : 10}
        cellColor={studio ? '#245346' : '#dedcd3'}
        sectionColor={studio ? '#3b6c5c' : '#bdbab0'}
        fadeDistance={250}
        infiniteGrid
        rotation={[Math.PI / 2, 0, 0]}
        position={[0, 0, -0.01]}
      />
      {nominal ? <MeshView nominal /> : <Scene />}
      <MoldConstructionGuides nominal={nominal} />
      {/* Outside `Scene` on purpose: an obstacle is world geometry, not one
          of the mutually exclusive part views, so it stays visible whether
          the rest pose, the solved pose or an animation is showing. */}
      {!nominal && <ObstacleView />}
      <FitCamera nominal={nominal} />
      <OrbitControls makeDefault target={[0, 0, 10]} />
      <GizmoHelper alignment="bottom-right" margin={[70, 70]}>
        <GizmoViewport axisColors={['#e05a5a', '#5ac25a', '#5a8ce0']} labelColor="white" />
      </GizmoHelper>
    </Canvas>
  )
}
