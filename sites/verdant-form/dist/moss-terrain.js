// A stationary 3D woodland floor. The photo supplies surface detail; the
// displaced mesh, hummocks, stones and thousands of sprigs supply depth.
export function createMossTerrain(THREE, scene, onTextureReady) {
  let seed = 73491;
  const random = () => ((seed = (1664525 * seed + 1013904223) >>> 0) / 4294967296);
  const smooth = value => value * value * (3 - 2 * value);
  const hash = (x, z) => {
    const value = Math.sin(x * 127.1 + z * 311.7) * 43758.5453;
    return (value - Math.floor(value)) * 2 - 1;
  };
  const noise = (x, z) => {
    const ix = Math.floor(x), iz = Math.floor(z);
    const tx = smooth(x - ix), tz = smooth(z - iz);
    const a = hash(ix, iz) * (1 - tx) + hash(ix + 1, iz) * tx;
    const b = hash(ix, iz + 1) * (1 - tx) + hash(ix + 1, iz + 1) * tx;
    return a * (1 - tz) + b * tz;
  };
  const heightAt = (x, z) =>
    .18 * noise(x * .58, z * .58) + .08 * noise(x * 1.7, z * 1.7) + .025 * noise(x * 5, z * 5);

  const groundMaterial = new THREE.MeshStandardMaterial({ color: '#304b31', roughness: 1, metalness: 0, side: THREE.DoubleSide });
  new THREE.TextureLoader().load('./assets/moss_floor_texture.png', photo => {
    photo.colorSpace = THREE.SRGBColorSpace;
    photo.wrapS = photo.wrapT = THREE.MirroredRepeatWrapping;
    photo.repeat.set(5, 2.2);
    photo.anisotropy = 4;
    groundMaterial.color.set('#d1dec9');
    groundMaterial.map = photo;
    groundMaterial.bumpMap = photo;
    groundMaterial.bumpScale = .13;
    groundMaterial.needsUpdate = true;
    onTextureReady();
  });

  const terrain = new THREE.Group();
  const geometry = new THREE.PlaneGeometry(24, 9, 144, 60);
  geometry.rotateX(-Math.PI / 2);
  const positions = geometry.attributes.position;
  for (let i = 0; i < positions.count; i++) {
    const x = positions.getX(i), z = positions.getZ(i);
    const farEdge = Math.max(0, Math.min(1, (-z - 3.5) / 1));
    positions.setXYZ(i, x, heightAt(x, z), z + farEdge * (.38 * noise(x * .5, 12) + .16 * noise(x * 1.7, 24)));
  }
  geometry.computeVertexNormals();
  terrain.add(new THREE.Mesh(geometry, groundMaterial));

  const dummy = new THREE.Object3D();
  const hues = ['#1c3422', '#294936', '#365b3d', '#466a42', '#526d45', '#66764b'];
  const hummocks = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 20, 12), groundMaterial, 34);
  for (let i = 0; i < hummocks.count; i++) {
    const x = (random() - .5) * 23;
    const z = (random() - .5) * 8;
    const rise = .12 + random() * .24;
    dummy.position.set(x, heightAt(x, z) + rise * .3, z);
    dummy.rotation.set(0, random() * Math.PI * 2, 0);
    dummy.scale.set(.45 + random() * 1.15, rise, .38 + random() * .72);
    dummy.updateMatrix();
    hummocks.setMatrixAt(i, dummy.matrix);
  }
  hummocks.instanceMatrix.needsUpdate = true;
  hummocks.frustumCulled = false;
  terrain.add(hummocks);

  const sprigs = new THREE.InstancedMesh(new THREE.ConeGeometry(1, 1, 3),
    new THREE.MeshStandardMaterial({ color: '#ffffff', roughness: 1, side: THREE.DoubleSide }), 9800);
  for (let i = 0; i < sprigs.count; i++) {
    const x = (random() - .5) * 24;
    const z = (random() - .5) * 9;
    const length = .035 + random() * .1;
    dummy.position.set(x, heightAt(x, z) + length * .45, z);
    dummy.rotation.set((random() - .5) * .8, random() * Math.PI * 2, (random() - .5) * .8);
    const radius = .004 + random() * .007;
    dummy.scale.set(radius, length, radius);
    dummy.updateMatrix();
    sprigs.setMatrixAt(i, dummy.matrix);
    sprigs.setColorAt(i, new THREE.Color(hues[Math.floor(random() * hues.length)]));
  }
  sprigs.instanceMatrix.needsUpdate = true;
  sprigs.frustumCulled = false;
  terrain.add(sprigs);

  scene.add(terrain);
  return terrain;
}
