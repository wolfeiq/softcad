import * as THREE from 'three';
import { GLTFLoader } from './assets/vendor/loaders/GLTFLoader.js';
import { DRACOLoader } from './assets/vendor/loaders/DRACOLoader.js';
import { createMossTerrain } from './moss-terrain.js?v=3';

const form = document.querySelector('#pilot-form');
if (form && ['localhost', '127.0.0.1'].includes(location.hostname)) {
  form.addEventListener('submit', event => {
    event.preventDefault();
    document.querySelector('#form-status').textContent =
      'this local preview cannot send pilot requests. deploy the site to vercel to enable the form.';
  });
}
{
  const signup = new URLSearchParams(location.search).get('signup');
  const messages = {
    success: 'thanks, we received your request.',
    invalid: 'please check your email address and try again.',
    limit: 'too many requests from this connection. please try again in a few minutes.',
    error: 'something went wrong sending your request. please try again, or email info@eiq-mail.com.',
  };
  const status = document.querySelector('#form-status');
  if (signup && messages[signup] && status) status.textContent = messages[signup];
}

const canvas = document.querySelector('#model-canvas');
const stage = document.querySelector('.crystal-stage');
const status = document.querySelector('#model-status');
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 1.5));
renderer.setClearColor(0x000000, 0);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 1, .1, 100);
const pivot = new THREE.Group();
scene.add(pivot);
scene.add(new THREE.HemisphereLight(0xe1f4e1, 0x25332b, 1.35));
const key = new THREE.DirectionalLight(0xfff5e4, 2.4);
key.position.set(-4, 7, 7);
scene.add(key);
const fill = new THREE.DirectionalLight(0x8fc3b2, .9);
fill.position.set(5, 2, 1);
scene.add(fill);
const rim = new THREE.DirectionalLight(0xb5d9a9, 1.1);
rim.position.set(1, 5, -6);
scene.add(rim);

const mossCanvas = document.querySelector('#moss-background');
const mossRenderer = new THREE.WebGLRenderer({ canvas: mossCanvas, alpha: true, antialias: true, powerPreference: 'low-power' });
mossRenderer.setPixelRatio(Math.min(devicePixelRatio || 1, 1.2));
mossRenderer.setClearColor(0x000000, 0);
mossRenderer.outputColorSpace = THREE.SRGBColorSpace;
mossRenderer.toneMapping = THREE.ACESFilmicToneMapping;
mossRenderer.toneMappingExposure = 1.05;
const mossScene = new THREE.Scene();
const mossCamera = new THREE.PerspectiveCamera(35, 1, .1, 100);
mossScene.add(new THREE.HemisphereLight(0xd5e8d5, 0x17271d, 1.7));
const mossKey = new THREE.DirectionalLight(0xe5efdb, 1.8);
mossKey.position.set(-3, 6, 6);
mossScene.add(mossKey);
const mossFill = new THREE.DirectionalLight(0x96bea0, .55);
mossFill.position.set(4, 2, -4);
mossScene.add(mossFill);
const mossFloor = createMossTerrain(THREE, mossScene, renderMoss);
function renderMoss() { mossRenderer.render(mossScene, mossCamera); }
function resizeMoss() {
  const width = Math.max(1, Math.round(mossCanvas.clientWidth));
  const height = Math.max(1, Math.round(mossCanvas.clientHeight));
  mossRenderer.setSize(width, height, false);
  mossCamera.aspect = width / height;
  mossCamera.position.set(0, 3.5, 11);
  mossCamera.lookAt(0, .4, -1.7);
  mossCamera.updateProjectionMatrix();
  mossFloor.position.set(0, innerWidth <= 680 ? -2.65 : -2.4, 0);
  mossFloor.scale.setScalar(1);
  renderMoss();
}
addEventListener('resize', resizeMoss);
resizeMoss();

let modelSize = null;
let ready = false;
let frame = 0;
let points = [];
let range = 1;
let targetProgress = 0;
let renderedProgress = 0;
let lastFrameTime = 0;
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const mix = (a, b, amount) => a + (b - a) * amount;

function updateWaypoints() {
  range = Math.max(1, document.documentElement.scrollHeight - innerHeight);
  const mobile = innerWidth <= 1000;
  const positions = mobile
    ? [[52, 80, 1], [52, 70, .6], [52, 70, .6], [52, 70, .6], [52, 70, .6], [52, 70, .6]]
    : [[76, 51, 1], [50, 73, .62], [85, 50, .7], [84, 84, .5], [76, 54, .9], [76, 52, 1]];
  const ids = ['top', 'cards', 'journey', 'product', 'pilot'];
  const at = [0, ...ids.slice(1).map(id => {
    const section = document.getElementById(id);
    return clamp((section.offsetTop - innerHeight * .35) / range, 0, 1);
  }), clamp((document.querySelector('footer').offsetTop - innerHeight * .55) / range, 0, 1)];
  points = positions.map((values, index) => ({ at: at[index], x: values[0], y: values[1], scale: values[2] }));
}

function stateFor(progress) {
  let i = 0;
  for (let index = 0; index < points.length - 2; index++) {
    if (progress >= points[index + 1].at) i = index + 1;
  }
  const start = points[i];
  const end = points[i + 1];
  const amount = clamp((progress - start.at) / Math.max(end.at - start.at, .0001), 0, 1);
  return {
    x: mix(start.x, end.x, amount),
    y: mix(start.y, end.y, amount),
    scale: mix(start.scale, end.scale, amount),
  };
}

function draw(time = performance.now()) {
  frame = 0;
  const elapsed = lastFrameTime ? Math.min(64, time - lastFrameTime) : 16;
  lastFrameTime = time;
  if (reducedMotion.matches) {
    renderedProgress = 0;
  } else {
    const smoothing = 1 - Math.exp(-elapsed / 85);
    renderedProgress = mix(renderedProgress, targetProgress, smoothing);
    if (Math.abs(targetProgress - renderedProgress) < .00005) renderedProgress = targetProgress;
  }
  const state = stateFor(renderedProgress);
  stage.style.setProperty('--crystal-dx', ((state.x - 50) * innerWidth / 100).toFixed(1) + 'px');
  stage.style.setProperty('--crystal-dy', ((state.y - 50) * innerHeight / 100).toFixed(1) + 'px');
  stage.style.setProperty('--crystal-scale', state.scale.toFixed(3));
  stage.style.setProperty('--crystal-opacity', '1');
  if (ready && !document.hidden) {
    pivot.rotation.y = .38 + (reducedMotion.matches ? 0 : renderedProgress * Math.PI * 4);
    renderer.render(scene, camera);
  }
  if (!reducedMotion.matches && Math.abs(targetProgress - renderedProgress) >= .00005) requestDraw();
}
function requestDraw() {
  targetProgress = clamp(scrollY / range, 0, 1);
  if (!frame) frame = requestAnimationFrame(draw);
}
function resize() {
  const width = Math.max(1, Math.round(canvas.clientWidth));
  renderer.setSize(width, width, false);
  camera.aspect = 1;
  camera.position.set(0, .1, 9.2);
  camera.updateProjectionMatrix();
  if (modelSize) {
    const viewWidth = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * camera.position.z * 2;
    pivot.scale.setScalar(Math.min(4.8 / modelSize.y, viewWidth * .78 / modelSize.x));
  }
  updateWaypoints();
  requestDraw();
}
addEventListener('scroll', requestDraw, { passive: true });
addEventListener('resize', resize);
addEventListener('load', () => { updateWaypoints(); requestDraw(); });
addEventListener('visibilitychange', requestDraw);
canvas.addEventListener('webglcontextlost', event => {
  event.preventDefault();
  ready = false;
  document.body.classList.remove('model-ready');
  status.textContent = 'showing still preview';
});
resize();

const draco = new DRACOLoader();
draco.setDecoderPath('./assets/vendor/draco/');
const loader = new GLTFLoader();
loader.setDRACOLoader(draco);
loader.load('./assets/mint_fluorite_textured.glb', async gltf => {
  gltf.scene.traverse(object => {
    if (!object.isMesh) return;
    if (object.name.startsWith('crystal__')) object.material.side = THREE.DoubleSide;
    if (object.name.startsWith('rock__')) object.material.color.set('#544d3f');
    if (object.name.startsWith('grit__')) object.material.color.set('#303a2f');
    if (object.name.startsWith('moss__')) {
      object.material = object.material.clone();
      object.material.color.set(object.name.includes('filaments') ? '#5d8b47' : '#365c30');
      object.material.side = THREE.DoubleSide;
    }
  });
  const box = new THREE.Box3().setFromObject(gltf.scene);
  modelSize = box.getSize(new THREE.Vector3());
  gltf.scene.position.sub(box.getCenter(new THREE.Vector3()));
  pivot.add(gltf.scene);
  resize();
  try { await renderer.compileAsync(scene, camera); } catch { /* first draw still works */ }
  ready = true;
  document.body.classList.add('model-ready');
  status.textContent = '';
  requestDraw();
}, event => {
  if (event.lengthComputable) status.textContent = 'loading 3d form… ' + Math.round(event.loaded / event.total * 100) + '%';
}, () => { status.textContent = 'showing still preview'; });
