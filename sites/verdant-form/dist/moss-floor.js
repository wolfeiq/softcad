// A low, irregular moss bed that stays behind the turning crystal.
export function createMossFloor(THREE, scene, onTextureReady) {
  let seed = 48761;
  const random = () => ((seed = (1664525 * seed + 1013904223) >>> 0) / 4294967296);
  const size = 128;
  const pixels = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const i = (y * size + x) * 4;
    const wave = Math.sin(x * .13 + Math.sin(y * .09)) * 17 + Math.sin(y * .21 - x * .07) * 13;
    const shade = wave + (random() - .5) * 65;
    pixels[i] = Math.max(0, Math.min(255, 47 + shade * .75));
    pixels[i + 1] = Math.max(0, Math.min(255, 91 + shade * 1.15));
    pixels[i + 2] = Math.max(0, Math.min(255, 52 + shade * .72));
    pixels[i + 3] = 255;
  }
  const texture = new THREE.DataTexture(pixels, size, size, THREE.RGBAFormat);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(3, 2);
  texture.needsUpdate = true;

  const warpedSphere = () => {
    const geometry = new THREE.SphereGeometry(1, 44, 20);
    const positions = geometry.attributes.position;
    for (let i = 0; i < positions.count; i++) {
      const x = positions.getX(i), y = positions.getY(i), z = positions.getZ(i);
      const wobble = 1 + .045 * Math.sin(x * 17 + z * 13) + .028 * Math.sin(z * 29 - y * 11);
      positions.setXYZ(i, x * wobble, y * (1 + .08 * Math.sin(x * 19 + z * 23)), z * wobble);
    }
    geometry.computeVertexNormals();
    return geometry;
  };

  const floor = new THREE.Group();
  floor.position.set(0, -1.7, -1.7);
  const soil = new THREE.Mesh(warpedSphere(), new THREE.MeshStandardMaterial({ color: '#263126', roughness: 1 }));
  soil.scale.set(2.98, .18, 1.32);
  soil.position.y = -.11;
  floor.add(soil);
  const mossMaterial = new THREE.MeshStandardMaterial({ color: '#ffffff', map: texture, bumpMap: texture, bumpScale: .13, roughness: 1 });
  new THREE.TextureLoader().load('./assets/moss_floor_texture.png', photo => {
    photo.colorSpace = THREE.SRGBColorSpace;
    photo.wrapS = photo.wrapT = THREE.RepeatWrapping;
    photo.repeat.set(1.2, 1);
    photo.anisotropy = 4;
    mossMaterial.map = photo;
    mossMaterial.bumpMap = photo;
    mossMaterial.bumpScale = .1;
    mossMaterial.needsUpdate = true;
    onTextureReady();
  });
  const moss = new THREE.Mesh(warpedSphere(), mossMaterial);
  moss.scale.set(3, .32, 1.36);
  moss.position.y = .04;
  floor.add(moss);

  const banks = [
    { x: -2.05, y: .32, z: -.43, rx: 1.08, ry: .56, rz: .7 },
    { x: 2.08, y: .28, z: -.53, rx: 1.16, ry: .62, rz: .74 },
  ];
  const rearBanks = [
    { x: -1.55, y: .78, z: -1.65, rx: 1.55, ry: .94, rz: .72 },
    { x: .42, y: .72, z: -1.95, rx: 2.02, ry: 1.1, rz: .76 },
    { x: 2.08, y: .55, z: -1.7, rx: 1.22, ry: .82, rz: .66 },
  ];
  for (const bank of [...rearBanks, ...banks]) {
    const mound = new THREE.Mesh(warpedSphere(), mossMaterial);
    mound.position.set(bank.x, bank.y, bank.z);
    mound.scale.set(bank.rx, bank.ry, bank.rz);
    floor.add(mound);
  }

  const sample = () => {
    const angle = random() * Math.PI * 2;
    const radius = Math.sqrt(random()) * .94;
    if (random() < .68) {
      const bank = random() < .56
        ? rearBanks[Math.floor(random() * rearBanks.length)]
        : banks[Math.floor(random() * banks.length)];
      if (random() < .65) {
        const u = (random() - .5) * 1.55;
        const v = (random() - .5) * 1.25;
        return {
          x: bank.x + u * bank.rx,
          y: bank.y + v * bank.ry,
          z: bank.z + bank.rz * Math.sqrt(Math.max(.08, 1 - u * u - v * v)),
        };
      }
      return {
        x: bank.x + Math.cos(angle) * radius * bank.rx * .9,
        z: bank.z + Math.sin(angle) * radius * bank.rz * .9,
        y: bank.y + bank.ry * Math.sqrt(1 - radius * radius),
      };
    }
    return {
      x: Math.cos(angle) * radius * 2.8,
      z: Math.sin(angle) * radius * 1.26,
      y: .04 + .32 * Math.sqrt(1 - radius * radius),
    };
  };
  const dummy = new THREE.Object3D();
  const colors = ['#1b3322', '#285039', '#356348', '#416b43', '#4a6743', '#566e4a'];
  const clumps = new THREE.InstancedMesh(
    new THREE.IcosahedronGeometry(1, 1),
    new THREE.MeshStandardMaterial({ color: '#ffffff', roughness: 1 }), 2000);
  for (let i = 0; i < clumps.count; i++) {
    const p = sample();
    dummy.position.set(p.x, p.y + .018, p.z);
    dummy.rotation.set(random() * .3, random() * Math.PI * 2, random() * .3);
    const radius = .025 + random() * .045;
    dummy.scale.set(radius * (1 + random() * .6), .012 + random() * .035, radius);
    dummy.updateMatrix();
    clumps.setMatrixAt(i, dummy.matrix);
    clumps.setColorAt(i, new THREE.Color(colors[Math.floor(random() * colors.length)]));
  }
  clumps.instanceMatrix.needsUpdate = true;
  clumps.frustumCulled = false;
  floor.add(clumps);

  const sprigs = new THREE.InstancedMesh(
    new THREE.ConeGeometry(1, 1, 3),
    new THREE.MeshStandardMaterial({ color: '#ffffff', roughness: 1, side: THREE.DoubleSide }), 3600);
  for (let i = 0; i < sprigs.count; i++) {
    const p = sample();
    const height = .025 + random() * .07;
    dummy.position.set(p.x, p.y + height * .45, p.z);
    dummy.rotation.set((random() - .5) * .7, random() * Math.PI * 2, (random() - .5) * .7);
    const radius = .004 + random() * .006;
    dummy.scale.set(radius, height, radius);
    dummy.updateMatrix();
    sprigs.setMatrixAt(i, dummy.matrix);
    sprigs.setColorAt(i, new THREE.Color(colors[Math.floor(random() * colors.length)]));
  }
  sprigs.instanceMatrix.needsUpdate = true;
  sprigs.frustumCulled = false;
  floor.add(sprigs);

  const stones = new THREE.InstancedMesh(
    new THREE.DodecahedronGeometry(1),
    new THREE.MeshStandardMaterial({ color: '#ffffff', roughness: 1 }), 18);
  for (let i = 0; i < stones.count; i++) {
    const p = sample();
    dummy.position.set(p.x, p.y - .04, p.z);
    dummy.rotation.set(random(), random() * Math.PI * 2, random());
    const radius = .04 + random() * .08;
    dummy.scale.set(radius * 1.4, radius * .55, radius);
    dummy.updateMatrix();
    stones.setMatrixAt(i, dummy.matrix);
    stones.setColorAt(i, new THREE.Color(random() > .5 ? '#585747' : '#6b6851'));
  }
  stones.instanceMatrix.needsUpdate = true;
  stones.frustumCulled = false;
  floor.add(stones);
  scene.add(floor);
  return floor;
}
