import { useMemo } from 'react'
import { Canvas } from '@react-three/fiber'
import { OrbitControls, GizmoHelper, GizmoViewport, Grid } from '@react-three/drei'
import * as THREE from 'three'
import { useDocStore } from '../store'

function MeshView() {
  const mesh = useDocStore((s) => s.mesh)

  const geometry = useMemo(() => {
    if (!mesh || mesh.vertices.length === 0) return null
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.BufferAttribute(mesh.vertices, 3))
    geo.setIndex(new THREE.BufferAttribute(mesh.faces, 1))
    geo.computeVertexNormals()
    return geo
  }, [mesh])

  if (!geometry) return null

  return (
    <mesh geometry={geometry}>
      <meshStandardMaterial color="#7fa8c9" side={THREE.DoubleSide} roughness={0.5} metalness={0.05} />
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
