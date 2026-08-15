import { useMemo } from 'react'
import { Canvas } from '@react-three/fiber'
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

export default function Viewport() {
  return (
    <Canvas camera={{ position: [60, 45, 60], fov: 45, near: 0.1, far: 2000 }}>
      <color attach="background" args={['#1b1e24']} />
      <ambientLight intensity={0.6} />
      <directionalLight position={[50, 80, 30]} intensity={1.0} castShadow />
      <directionalLight position={[-40, 20, -30]} intensity={0.3} />
      <Grid
        args={[200, 200]}
        cellColor="#3a3f4a"
        sectionColor="#565d6b"
        fadeDistance={250}
        infiniteGrid
        position={[0, -0.01, 0]}
      />
      <MeshView />
      <OrbitControls makeDefault />
      <GizmoHelper alignment="bottom-right" margin={[70, 70]}>
        <GizmoViewport axisColors={['#e05a5a', '#5ac25a', '#5a8ce0']} labelColor="white" />
      </GizmoHelper>
    </Canvas>
  )
}
