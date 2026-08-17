import { useEffect, useMemo, useRef } from 'react'
import { Canvas, useThree } from '@react-three/fiber'
import { OrbitControls, GizmoHelper, GizmoViewport, Grid } from '@react-three/drei'
import * as THREE from 'three'
import { useDocStore } from '../store'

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

function MeshView() {
  const mesh = useDocStore((s) => s.mesh)
  const viewMode = useDocStore((s) => s.viewMode)
  const showStiffness = viewMode === 'stiffness' && !!mesh?.stiffness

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
    <mesh geometry={geometry}>
      {/* `vertexColors` is compiled into the shader, so flipping it on an
          existing material needs a recompile. Keying the material forces a
          fresh instance instead, which is what actually makes the toggle
          take effect. */}
      <meshStandardMaterial
        key={showStiffness ? 'stiffness' : 'solid'}
        color={showStiffness ? '#ffffff' : '#7fa8c9'}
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
 */
function FitCamera() {
  const mesh = useDocStore((s) => s.mesh)
  const fitToken = useDocStore((s) => s.fitToken)
  const projectId = useDocStore((s) => s.projectId)
  const { camera, controls } = useThree()
  const fittedFor = useRef<string | null>(null)

  useEffect(() => {
    if (!mesh || mesh.vertices.length === 0) return
    const isNewProject = fittedFor.current !== projectId
    if (!isNewProject && fitToken === 0) return
    fittedFor.current = projectId

    const box = new THREE.Box3()
    const point = new THREE.Vector3()
    for (let i = 0; i < mesh.vertices.length; i += 3) {
      box.expandByPoint(point.set(mesh.vertices[i], mesh.vertices[i + 1], mesh.vertices[i + 2]))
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
  }, [mesh, fitToken, projectId])

  return null
}

function Scene() {
  const solve = useDocStore((s) => s.solve)
  const showSolved = useDocStore((s) => s.showSolved)
  const solved = showSolved && solve

  // When a solved result is displayed the undeformed surface is hidden
  // rather than drawn alongside it: the two overlap closely and z-fight,
  // which reads as rendering corruption rather than as a comparison.
  return solved ? <SolvedView /> : <MeshView />
}

export default function Viewport() {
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
      <color attach="background" args={['#1b1e24']} />
      <ambientLight intensity={0.6} />
      <directionalLight position={[50, -30, 80]} intensity={1.0} castShadow />
      <directionalLight position={[-40, 30, 20]} intensity={0.3} />
      {/* Grid is authored in the XZ plane, so rotate it onto XY to become
          the Z-up ground plane. */}
      <Grid
        args={[200, 200]}
        cellColor="#3a3f4a"
        sectionColor="#565d6b"
        fadeDistance={250}
        infiniteGrid
        rotation={[Math.PI / 2, 0, 0]}
        position={[0, 0, -0.01]}
      />
      <Scene />
      <FitCamera />
      <OrbitControls makeDefault target={[0, 0, 10]} />
      <GizmoHelper alignment="bottom-right" margin={[70, 70]}>
        <GizmoViewport axisColors={['#e05a5a', '#5ac25a', '#5a8ce0']} labelColor="white" />
      </GizmoHelper>
    </Canvas>
  )
}
