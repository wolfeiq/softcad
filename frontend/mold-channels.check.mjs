/** Real editor/store and R3F component trees; no geometry jobs or WebGL required. */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { setImmediate as tick } from 'node:timers/promises'
import ts from 'typescript'
import * as THREE from 'three'
import * as store from './src/store.ts'
import * as recipe from './src/moldRecipe.ts'
import * as settings from './src/fabricationSettings.ts'
import * as guides from './src/moldGuides.ts'
import * as requests from './src/projectRequests.ts'
import * as fabrication from './src/fabricationInputs.ts'
import * as tierDiff from './src/tierDiff.ts'
const require = createRequire(import.meta.url)
const source = name => readFileSync(new URL(`./src/${name}`, import.meta.url), 'utf8')
const editorSource = source('components/MoldRecipeEditor.tsx')
const guideSource = source('components/MoldConstructionGuides.tsx')
const viewportSource = source('components/Viewport.tsx')
const channel = (patch = {}) => ({ id: 'a'.repeat(32), label: 'Feed', role: 'sprue', axis: 'x', center_xyz_mm: [30, 7, 4], radius_mm: 2, total_length_mm: 12, ...patch })
const mold = (patch = {}) => ({ axis: 'y', position_mm: 3, wall_mm: 8, cavity_offset_mm: .2, resolution: 32, seat_clearance_mm: .15,
  pins: { centres_uv_mm: [[14,-2]], radius_mm: 2, height_mm: 8, clearance_mm: .15 }, ...patch })
const draft = { axis: 'z', position_mm: 0, required_degrees: 1, resolution: 32, bounds_mm: null }
const saved = (channels = [channel()]) => ({ schema_version: 3, draft, mold: mold({ channels }) })
const body = { id: 'part', type: 'Box', name: 'Part', inputs: [], params: { size: [20,20,20] } }
const mesh = { vertices: new Float32Array([-10,-10,-10,10,10,10,0,0,10]), faces: new Uint32Array([0,1,2]), stiffness: null }
const snapshot = patch => ({ ...store.useDocStore.getState(), projectId: 'fixture', revisionId: 'A', documentEpoch: 1, documentRevision: 0,
  status: 'connected', pendingEdits: 0, projectJob: null, pendingJob: null, solving: false, animating: false, analysisRunning: false,
  fabricationSettings: saved(), mesh, nodes: { part: body }, rootId: 'part', order: ['part'], errorMessage: null,
  showMoldGuides: true, showSolved: true, solve: null, baselineSolve: null, animation: null, comparison: null,
  setFabricationSettings() { return true }, ...patch })
function compile(code, modules) {
  const exports = {}; new Function('require', 'exports', ts.transpileModule(code, { compilerOptions: {
    jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
  } }).outputText)(id => id.endsWith('.css') ? {} : modules[id] ?? require(id), exports)
  return exports
}
const elements = tree => Array.isArray(tree) ? tree.flatMap(elements) : tree?.props ? [tree, ...elements(tree.props.children)] : []
const text = tree => Array.isArray(tree) ? tree.map(text).join('') : typeof tree === 'string' || typeof tree === 'number' ? String(tree) : tree?.props ? text(tree.props.children) : ''
function hooks() {
  const slots = []; let index = 0, effects = []
  const same = (a,b) => a && b && a.length === b.length && a.every((value,i) => Object.is(value,b[i]))
  return { reset() { index = 0; effects = [] }, flush() { for (const effect of effects) effect() }, close() { for (const slot of slots) slot?.cleanup?.() },
    react: {
      useState(initial) { const at=index++; if (!(at in slots)) slots[at]={value:typeof initial==='function'?initial():initial};return [slots[at].value,value=>{slots[at].value=typeof value==='function'?value(slots[at].value):value}] },
      useRef(initial) { const at=index++; if (!(at in slots)) slots[at]={current:initial}; return slots[at] },
      useMemo(fn) { return fn() },
      useEffect(effect,deps) { const at=index++; if (!slots[at] || !same(slots[at].deps,deps)) {const old=slots[at];slots[at]={deps};effects.push(()=>{old?.cleanup?.();slots[at].cleanup=effect()})} },
    },
  }
}
function editor(initial = snapshot(), mutation) {
  const host = { state: initial, latest: null }, hook = hooks(), listeners = new Set()
  const useDocStore = Object.assign(selector=>selector(host.state), { getState:()=>host.latest??host.state, subscribe:listener=>(listeners.add(listener),()=>listeners.delete(listener)) })
  const code = mutation ? mutation(editorSource) : editorSource
  if (mutation) assert.notEqual(code,editorSource)
  const component = compile(code, { react: hook.react, '../store': {...store,useDocStore}, '../moldRecipe': recipe,
    '../fabricationSettings':settings, '../projectRequests':requests, '../fabricationInputs':fabrication }).default
  host.render=()=>{hook.reset();host.tree=component({});hook.flush();return host.tree}
  host.update=patch=>{const old=host.state;host.state={...host.state,...patch};for(const listener of listeners)listener(host.state,old);host.render()}
  host.close=()=>hook.close();host.render();return host
}
function find(host,type,label) {const result=elements(host.tree).find(item=>item.type===type&&(type==='button'?text(item)===label:item.props['aria-label']===label));assert.ok(result,`${type} ${label}`);return result}
const button=(host,label)=>find(host,'button',label)
function change(host,label,value,type='input'){find(host,type,label).props.onChange({target:{value}});host.render()}
function fillChannel(host,index=1) { for (const [label,value,type] of [['label','Outlet'],['purpose','vent','select'],['axis','y','select'],['centre x (mm)','40'],['centre y (mm)','-3'],['centre z (mm)','8'],['radius (mm)','1.5'],['total length (mm)','20']]) change(host,`Channel ${index} ${label}`,value,type) }
function scene(state, { guideMutation, viewportMutation, guideModule=guides } = {}) {
  const hook=hooks(), camera=new THREE.PerspectiveCamera(45), controls={target:new THREE.Vector3(), update(){}}
  const modules={react:hook.react, three:THREE, '../store':{...store,useDocStore:Object.assign(selector=>selector(state),{getState:()=>state})},
    '../moldGuides':guideModule, '../tierDiff':tierDiff, '@react-three/fiber':{Canvas:'Canvas',useFrame(){},useThree:()=>({camera,controls})},
    '@react-three/drei':Object.fromEntries(['OrbitControls','GizmoHelper','GizmoViewport','Grid','Html'].map(name=>[name,name]))}
  let code=guideMutation?guideMutation(guideSource):guideSource;if(guideMutation)assert.notEqual(code,guideSource)
  const overlay=compile(code,modules);modules['./MoldConstructionGuides']=overlay
  let viewCode=viewportMutation?viewportMutation(viewportSource):viewportSource;if(viewportMutation)assert.notEqual(viewCode,viewportSource)
  const viewport=compile(viewCode+'\nexport { MeshView, Scene, FitCamera };',modules)
  const expand=tree=>Array.isArray(tree)?tree.map(expand):tree?.props?typeof tree.type==='function'?expand(tree.type(tree.props)):{...tree,props:{...tree.props,children:expand(tree.props.children)}}:tree
  return { overlay, viewport, camera, controls, renderGuides:(nominal=false)=>expand(overlay.default({nominal})),
    renderControls:(nominal=false)=>overlay.MoldGuideControls({nominal}), fit(nominal=false){hook.reset();viewport.FitCamera({nominal});hook.flush()}, close:()=>hook.close() }
}
let checks=0
async function check(name,fn){await fn();checks++;console.log('ok   ',name)}

await check('version-1/2/3 draft sibling saves remain exact; explicit mold saves promote to version 4',()=>{
  assert.equal(settings.withDraftSettings(null,draft).schema_version,1)
  const old={schema_version:2,mold:mold()}, serialized=JSON.stringify(old)
  const kept=settings.withDraftSettings(old,draft);assert.equal(kept.schema_version,2);assert.equal('channels' in kept.mold,false);assert.equal(JSON.stringify(old),serialized)
  const promoted=settings.withMoldRecipe(old,mold());assert.equal(promoted.schema_version,4);assert.deepEqual(promoted.mold.channels,[]);assert.equal(promoted.mold.compensation,null);assert.equal('draft' in promoted,false)
  const current=saved(), updated=settings.withDraftSettings(current,{...draft,required_degrees:4})
  assert.equal(updated.schema_version,3);assert.deepEqual(updated.mold,current.mold);updated.mold.channels[0].center_xyz_mm[0]=999
  assert.equal(current.mold.channels[0].center_xyz_mm[0],30)
})
await check('actual Add starts blank geometry, stable identities survive edits and only explicit Save publishes',()=>{
  const writes=[],host=editor(snapshot({fabricationSettings:{schema_version:2,draft,mold:mold()},setFabricationSettings:(...args)=>(writes.push(args),true)}))
  button(host,'Add manual channel').props.onClick();host.render();assert.equal(button(host,'Save mold recipe').props.disabled,true)
  button(host,'Save mold recipe').props.onClick();assert.deepEqual(writes,[])
  fillChannel(host);change(host,'Mold parting axis','x','select');button(host,'Save mold recipe').props.onClick()
  const first=writes[0][0];assert.equal(first.schema_version,4);assert.deepEqual(first.draft,draft);assert.deepEqual(first.mold.channels[0].center_xyz_mm,[40,-3,8]);assert.equal(first.mold.channels[0].axis,'y')
  assert.match(first.mold.channels[0].id,/^[0-9a-f]{32}$/);change(host,'Channel 1 radius (mm)','2');button(host,'Save mold recipe').props.onClick()
  assert.equal(writes[1][0].mold.channels[0].id,first.mold.channels[0].id);assert.equal('channels' in host.state.fabricationSettings.mold,false)
  button(host,'Add manual channel').props.onClick();host.render();fillChannel(host,2);button(host,'Save mold recipe').props.onClick();const second=writes[2][0].mold.channels[1].id
  assert.notEqual(second,first.mold.channels[0].id);button(host,'Remove channel 1').props.onClick();host.render();button(host,'Save mold recipe').props.onClick()
  assert.equal(writes[3][0].mold.channels[0].id,second);host.close()
})
await check('channel numeric/label/resource validation refuses before publication without arbitrary CAD caps',()=>{
  const fields=recipe.moldFields(saved().mold), original=fields.channels[0]
  const bad=[{radius:'0'},{radius:'-1'},{radius:'1e40'},{length:'1.1754943508222875e-38'},{center:['','','']},{center:['NaN','0','0']},{center:['1e20','0','0']},{label:'a'.repeat(81)},{label:'bad\nlabel'},{label:'hidden\u200blabel'},{label:'surrogate\ud800'},{id:'bad'},{axis:'q'},{role:'feed'}]
  for(const patch of bad)assert.throws(()=>recipe.buildMoldRecipe({...fields,channels:[{...original,...patch}]}),undefined,JSON.stringify(patch))
  assert.throws(()=>recipe.buildMoldRecipe({...fields,channels:[original,original]}),/duplicate/)
  assert.throws(()=>recipe.buildMoldRecipe({...fields,channels:Array.from({length:33},(_,i)=>({...original,id:i.toString(16).padStart(32,'0')}))}),/32 manual channels/)
  assert.equal(recipe.buildMoldRecipe({...fields,channels:[{...original,label:'😀'.repeat(80)}]}).channels[0].label.length,160)
  const writes=[],host=editor(snapshot({setFabricationSettings:(...args)=>(writes.push(args),true)}));change(host,'Channel 1 radius (mm)','0');button(host,'Save mold recipe').props.onClick();assert.deepEqual(writes,[]);host.close()
})
function staleSave(mutation){const writes=[],host=editor(snapshot({setFabricationSettings:(...args)=>(writes.push(args),true)}),mutation)
  change(host,'Channel 1 centre x (mm)','44');host.latest={...host.state,documentEpoch:2};button(host,'Save mold recipe').props.onClick();assert.deepEqual(writes,[],'late channel Save must be refused');host.close()}
await check('channel edits retain stale text and require reload after project/revision/variant changes',()=>{
  staleSave();const host=editor();change(host,'Channel 1 centre x (mm)','44');host.update({revisionId:'B',documentEpoch:2,activeVariantId:'other',fabricationSettings:saved([channel({center_xyz_mm:[60,1,2]})])})
  assert.equal(button(host,'Save mold recipe').props.disabled,true);assert.equal(find(host,'input','Channel 1 centre x (mm)').props.value,'44')
  assert.match(text(host.tree),/Your text is retained/);button(host,'Reload saved mold recipe').props.onClick();host.render();assert.equal(find(host,'input','Channel 1 centre x (mm)').props.value,'60')
  host.update({projectId:'other',revisionId:'C',documentEpoch:3,fabricationSettings:null});assert.doesNotMatch(text(host.tree),/Channel 1/);host.close()
})
await check('saved guides ignore local draft edits and update only to the accepted saved recipe',()=>{
  const host=editor();change(host,'Channel 1 centre x (mm)','44');let view=scene(host.state)
  let channelMesh=elements(view.renderGuides()).find(item=>item.type==='mesh'&&item.props.name==='Channel 1: Feed');assert.deepEqual(channelMesh.props.position,[30,7,4])
  host.update({revisionId:'B',documentEpoch:2,fabricationSettings:saved([channel({center_xyz_mm:[44,7,4]})])});view=scene(host.state)
  channelMesh=elements(view.renderGuides()).find(item=>item.type==='mesh'&&item.props.name==='Channel 1: Feed');assert.deepEqual(channelMesh.props.position,[44,7,4]);host.close()
})
await check('compensated recipes keep nominal construction positions and disclose the missing cavity preview',()=>{
  const state=snapshot({fabricationSettings:{schema_version:4,draft,mold:mold({channels:[channel()],
    compensation:{kind:'linear',shrinkage:.02,about_xyz_mm:[50,-3,7]}})}}),view=scene(state)
  const channelMesh=elements(view.renderGuides()).find(item=>item.type==='mesh'&&item.props.name==='Channel 1: Feed')
  assert.deepEqual(channelMesh.props.position,[30,7,4]);assert.deepEqual(channelMesh.props.scale,[2,12,2])
  assert.match(text(view.renderControls()),/do not show the enlarged cavity/)
  assert.match(text(view.renderControls()),/pins and channels remain fixed in world coordinates/)
  view.close()
})
function orientedGuide(guideMutation){
  for(const axis of ['x','y','z']){
    const state=snapshot({fabricationSettings:{schema_version:3,mold:mold({axis,channels:[channel({axis})]})}}),view=scene(state,{guideMutation})
    const tree=view.renderGuides(),meshes=elements(tree).filter(item=>item.type==='mesh'),channelMesh=meshes.find(item=>item.props.name==='Channel 1: Feed')
    const geometry=new THREE.CylinderGeometry(1,1,1,24),object=new THREE.Mesh(geometry)
    object.position.set(...channelMesh.props.position);object.scale.set(...channelMesh.props.scale);object.quaternion.copy(channelMesh.props.quaternion);object.updateMatrixWorld()
    const bounds=new THREE.Box3().setFromObject(object),axisIndex='xyz'.indexOf(axis)
    for(let coordinate=0;coordinate<3;coordinate++){
      const extent=coordinate===axisIndex?6:2;assert.ok(Math.abs(bounds.min.getComponent(coordinate)-(channel().center_xyz_mm[coordinate]-extent))<1e-5,'axis-oriented cylinder lower extent')
      assert.ok(Math.abs(bounds.max.getComponent(coordinate)-(channel().center_xyz_mm[coordinate]+extent))<1e-5,'axis-oriented cylinder upper extent')
    }
    const pin=meshes.find(item=>item.props.name==='Pin 1'),expected=axis==='x'?[3,14,-2]:axis==='y'?[14,3,-2]:[14,-2,3]
    assert.deepEqual(pin.props.position,expected);assert.equal(pin.props.scale[1],8)
    const plane=meshes.find(item=>item.props.name==='Parting-plane guide'),normal=new THREE.Vector3(0,0,1).applyQuaternion(plane.props.quaternion)
    assert.ok(normal.distanceTo(new THREE.Vector3(...[0,1,2].map(index=>index===axisIndex?1:0)))<1e-12)
    geometry.dispose()
  }
}
await check('actual R3F cylinder transforms match independent world-axis endpoints and pin plane mapping',()=>orientedGuide())
function pickSafety(guideMutation){
  const view=scene(snapshot(),{guideMutation}),meshes=elements(view.renderGuides()).filter(item=>item.type==='mesh')
  assert.ok(meshes.length>=4)
  for(const element of meshes){assert.equal(typeof element.props.raycast,'function','every guide must bypass raycasting');const intersections=[];element.props.raycast(new THREE.Raycaster(),intersections);assert.deepEqual(intersections,[])}
}
await check('every construction object bypasses raycasting; actual nominal mesh picking retains world coordinates',()=>{
  pickSafety();const picked=[],state=snapshot({selectedNodeId:'bc',nodes:{part:body,bc:{id:'bc',params:{selector_kind:'provenance'}}},pickFeatureInto:(...args)=>picked.push(args)}),view=scene(state)
  const element=view.viewport.MeshView({}),event={point:new THREE.Vector3(4,-2,8),stopped:false,stopPropagation(){this.stopped=true}}
  element.props.onClick(event);assert.equal(event.stopped,true);assert.deepEqual(picked,[['bc',[4,-2,8]]])
  view.viewport.MeshView({nominal:true}).props.onClick(event);assert.equal(picked.length,1)
})
function sceneGating(guideModule=guides){
  for(const patch of [{animation:{}},{comparison:{}},{solve:{quality:'standard',vertices:mesh.vertices},showSolved:true},{solve:{quality:'accurate',vertices:mesh.vertices},baselineSolve:{quality:'standard',vertices:mesh.vertices},showSolved:true}]){
    const view=scene(snapshot(patch),{guideModule});assert.equal(view.renderGuides(),null,'deformed or laid-out result must hide construction guides')
    assert.match(text(view.renderControls()),/Guides are hidden/);assert.notEqual(view.renderGuides(true),null)
    assert.notEqual(view.viewport.Scene().type.name,'MeshView')
  }
  const view=scene(snapshot({solve:{},showSolved:false}));assert.notEqual(view.renderGuides(),null);assert.equal(view.viewport.Scene().type.name,'MeshView')
}
await check('the real scene and overlay agree on rest coordinates; all playback/solve views remain available',()=>sceneGating())
await check('guide controls disclose saved identity, intent limits and world coordinates without mutating input',()=>{
  const toggles=[],state=snapshot({setShowMoldGuides:value=>toggles.push(value)}),view=scene(state),tree=view.renderControls()
  assert.match(text(tree),/input A/);assert.match(text(tree),/Unsaved recipe text does not move/);assert.match(text(tree),/not the resulting mold mesh or simulated geometry/);assert.match(text(tree),/Connection, flow and manufacturing fit are unverified/)
  assert.match(text(tree),/centre \[30, 7, 4\] mm/);elements(tree).find(item=>item.type==='input').props.onChange({target:{checked:false}});assert.deepEqual(toggles,[false])
  for(const patch of [{status:'disconnected'},{pendingEdits:1},{fabricationSettings:null}]){const blocked=scene(snapshot(patch));assert.equal(blocked.renderGuides(),null);assert.equal(elements(blocked.renderControls()).find(item=>item.type==='input').props.disabled,true)}
  const canvas=view.viewport.default({});assert.deepEqual(canvas.props.camera.up,[0,0,1]);assert.equal(elements(canvas).filter(item=>item.type==='OrbitControls').length,1);assert.equal(elements(canvas).filter(item=>item.type==='GizmoHelper').length,1)
})
await check('explicit Fit includes shown saved guides and does not reframe during a guide edit or toggle',()=>{
  const state=snapshot({fitToken:0,fabricationSettings:saved([channel({center_xyz_mm:[100,0,0]})])}),view=scene(state)
  view.fit();const expected=guides.moldGuides(state.fabricationSettings.mold,mesh.vertices).bounds
  assert.ok(Math.abs(view.controls.target.x-(expected[0][0]+expected[1][0])/2)<1e-9)
  const position=view.camera.position.clone();state.fabricationSettings=saved([channel({center_xyz_mm:[200,0,0]})]);state.showMoldGuides=false;view.fit();assert.deepEqual(view.camera.position.toArray(),position.toArray())
  state.fitToken++;view.fit();assert.deepEqual(view.controls.target.toArray(),[0,0,0]);state.showMoldGuides=true;state.fitToken++;view.fit();assert.ok(view.controls.target.x>90)
})
class Socket {static OPEN=1;static last;readyState=1;sent=[];constructor(){Socket.last=this}send(raw){this.sent.push(JSON.parse(raw))}close(){this.readyState=3}receive(msg){this.onmessage?.({data:JSON.stringify(msg)})}}
globalThis.WebSocket=Socket;globalThis.window={location:{protocol:'http:',host:'fixture'}}
const state=()=>store.useDocStore.getState()
const documentMessage=(identity,fabrication_settings,revision=0,request_id)=>({type:'document',name:'Mold',nodes:[body],root:'part',order:['part'],revision,revision_id:identity,variant_activation_id:'active',active_variant_id:'main',fabrication_settings,request_id})
await check('actual store hydrates v3, sends exact channels and retains rejected inputs; view toggle never emits a mutation',async()=>{
  state().disconnect();state().connect('fixture');const ws=Socket.last;ws.onopen();ws.receive(documentMessage('A',saved()));ws.receive({type:'mesh',revision:0,revision_id:'A',vertices:[],faces:[],stiffness:[]})
  assert.deepEqual(state().fabricationSettings,saved());const sent=ws.sent.length;state().setShowMoldGuides(true);assert.equal(ws.sent.length,sent)
  const before=state().fabricationSettings,next=saved([channel({radius_mm:3})]);assert.equal(state().setFabricationSettings(next,'A'),true)
  const request=ws.sent.at(-1);assert.deepEqual(request.settings,next);assert.equal(request.expected_revision_id,'A');assert.equal(request.expected_variant_activation_id,'active')
  ws.receive({type:'error',request_id:request.request_id,message:'Disk write refused'});assert.equal(state().fabricationSettings,before);assert.equal(state().revisionId,'A')
  assert.equal(state().setFabricationSettings(next,'A'),true);const retry=ws.sent.at(-1);ws.receive(documentMessage('B',next,1,retry.request_id));ws.receive({type:'mesh',revision:1,revision_id:'B',request_id:retry.request_id,vertices:[],faces:[],stiffness:[]})
  assert.deepEqual(state().fabricationSettings,next);state().undo();assert.equal(ws.sent.at(-1).type,'undo');state().disconnect();assert.equal(state().showMoldGuides,false)
  state().connect('fixture');Socket.last.onopen();Socket.last.receive(documentMessage('B',next));assert.deepEqual(state().fabricationSettings,next);state().disconnect();await tick()
})
await check('removing channel sibling preservation is detected in an in-memory mutation',()=>{
  const original=source('fabricationSettings.ts'),mutated=original.replace('if (current?.schema_version === 3) return','if (false) return');assert.notEqual(mutated,original)
  const unsafe=compile(mutated,{});assert.throws(()=>assert.deepEqual(unsafe.withDraftSettings(saved(),draft).mold,saved().mold))
})
await check('removing cylinder axis rotation is detected by geometric extents',()=>assert.throws(()=>orientedGuide(code=>code.replace('new THREE.Vector3(0, 1, 0), axes[guide.axis]','new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 1, 0)')),/axis-oriented cylinder/))
await check('removing raycast bypass is detected on actual rendered guide meshes',()=>assert.throws(()=>pickSafety(code=>code.replaceAll('raycast={ignoreRaycast}','')),/every guide must bypass/))
await check('showing nominal guides over results is detected by actual scene cases',()=>assert.throws(()=>sceneGating({...guides,isNominalMoldView:()=>true}),/result must hide/))
await check('removing the latest epoch guard is detected by actual channel Save',()=>assert.throws(()=>staleSave(code=>code.replace('latest.documentEpoch === epoch &&','')),/late channel Save must be refused/))
console.log(`Mold channels and construction guides: ${checks} checks passed (including five detected mutations)`)
