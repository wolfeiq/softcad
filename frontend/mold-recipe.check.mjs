/** Actual saved-recipe editors, sibling saves and HTTP identity; no geometry jobs. */
import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { setImmediate as tick } from 'node:timers/promises'
import ts from 'typescript'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import * as store from './src/store.ts'
import * as recipeInputs from './src/moldRecipe.ts'
import * as draftInputs from './src/moldDraft.ts'
import * as settingsInputs from './src/fabricationSettings.ts'
import * as requests from './src/projectRequests.ts'
import * as fabrication from './src/fabricationInputs.ts'
const require = createRequire(import.meta.url)
const src = fileURLToPath(new URL('./src/', import.meta.url))
const sources = Object.fromEntries(['MoldRecipeEditor', 'MoldDraftCheck'].map(name => [name, readFileSync(resolve(src, `components/${name}.tsx`), 'utf8')]))
const draft = { axis: 'x', position_mm: 4, required_degrees: 0, resolution: 16, bounds_mm: [[-20,-10,-5],[20,10,5]] }
const mold = (patch = {}) => ({ axis: 'y', position_mm: 3, wall_mm: 8, cavity_offset_mm: -0.2, resolution: 32, seat_clearance_mm: 0,
  pins: { centres_uv_mm: [[14,0]], radius_mm: 2, height_mm: 8, clearance_mm: 0.15 }, ...patch })
const settings = () => ({ schema_version: 2, draft: structuredClone(draft), mold: mold() })
const body = { id: 'body', name: 'Part', type: 'Box', params: { size: [20,20,20] }, inputs: [] }
const snapshot = patch => ({ ...store.useDocStore.getState(), projectId: 'fixture', status: 'connected', revisionId: 'input-A', documentEpoch: 1,
  variantActivationId: 'activation-A', activeVariantId: 'main', documentRevision: 0, pendingEdits: 0, projectJob: null, pendingJob: null,
  solving: false, animating: false, analysisRunning: false, fabricationSettings: settings(), nodes: { body }, order: ['body'], rootId: 'body', mesh: {},
  errorMessage: null, setFabricationSettings() { return true }, ...patch })
function compile(source, deps) {
  const exports = {}; new Function('require','exports',ts.transpileModule(source,{compilerOptions:{jsx:ts.JsxEmit.ReactJSX,module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2022}}).outputText)(deps,exports)
  return exports
}
function harness(state = snapshot(), { component = 'MoldRecipeEditor', instance, mutation, requestModule = requests, recipeModule = recipeInputs, settingsModule = settingsInputs } = {}) {
  const slots = [], listeners = new Set(); let index = 0, effects = [], tree
  const host = { state, latest: null, tree: () => tree }
  const current = () => instance ? instance.getState() : host.state
  const same = (a,b) => a && b && a.length === b.length && a.every((value,i) => Object.is(value,b[i]))
  const hooks = {
    useState(initial) { const at=index++; if (!(at in slots)) slots[at]={value:typeof initial==='function'?initial():initial};return[slots[at].value,value=>{slots[at].value=typeof value==='function'?value(slots[at].value):value}] },
    useRef(initial) { const at=index++;if (!(at in slots)) slots[at]={current:initial};return slots[at] },
    useEffect(effect,dependencies) {const at=index++;if (!slots[at]||!same(slots[at].dependencies,dependencies)){const old=slots[at];slots[at]={dependencies};effects.push(()=>{old?.cleanup?.();slots[at].cleanup=effect()})}},
  }
  const useDocStore = Object.assign(selector=>selector(current()),{getState:()=>host.latest??current(),subscribe:listener=>instance?instance.subscribe(listener):(listeners.add(listener),()=>listeners.delete(listener))})
  const modules = { react:hooks,'../store':{...store,useDocStore},'../moldRecipe':recipeModule,'../fabricationSettings':settingsModule,
    '../moldDraft':draftInputs,'../projectRequests':requestModule,'../fabricationInputs':fabrication }
  let code = sources[component]
  if (mutation) { const changed=mutation(code);assert.notEqual(changed,code,'mutation changes production source');code=changed }
  const exported = compile(code,id=>id.endsWith('.css')?{}:modules[id]??require(id))
  host.render=()=>{index=0;effects=[];tree=exported.default({});for(const effect of effects)effect();return tree}
  host.update=patch=>{const old=host.state;host.state={...host.state,...patch};for(const listener of listeners)listener(host.state,old);host.render()}
  host.settle=async()=>{for(let i=0;i<3;i++){await tick();host.render()}}
  host.close=()=>{for(const slot of slots)slot?.cleanup?.()}
  host.render();return host
}
const elements = tree => Array.isArray(tree)?tree.flatMap(elements):tree?.props?[tree,...elements(tree.props.children)]:[]
const text = tree => Array.isArray(tree)?tree.map(text).join(''):typeof tree==='string'||typeof tree==='number'?String(tree):tree?.props?text(tree.props.children):''
function find(host,type,label) {const element=elements(host.tree()).find(item=>item.type===type&&(type==='button'?text(item)===label:item.props['aria-label']===label));assert.ok(element,`${type} ${label}`);return element}
const button=(host,label)=>find(host,'button',label)
function change(host,label,value,type='input'){find(host,type,label).props.onChange({target:{value}});host.render()}
let checks=0
async function check(name,fn){await fn();checks++;console.log('ok   ',name)}

await check('merges preserve legacy version, explicit subsection absence and detached sibling inputs',()=>{
  const old={schema_version:1,draft:structuredClone(draft)}
  const first=settingsInputs.withDraftSettings(null,draft);assert.equal(first.schema_version,1)
  const merged=settingsInputs.withMoldRecipe(old,mold());assert.equal(merged.schema_version,4);assert.deepEqual(merged.draft,draft)
  merged.draft.bounds_mm[0][0]=-999;assert.equal(old.draft.bounds_mm[0][0],-20)
  assert.deepEqual(Object.keys(settingsInputs.withMoldRecipe(null,mold())).sort(),['mold','schema_version'])
  assert.equal(settingsInputs.withDraftSettings({schema_version:2,mold:mold()},draft).schema_version,2)
})
function moldSibling(mutation){
  const writes=[];const host=harness(snapshot({setFabricationSettings:(...args)=>{writes.push(args);return true}}),{mutation})
  change(host,'Mold block wall (mm)','9');button(host,'Save mold recipe').props.onClick()
  assert.deepEqual(writes[0][0].draft,draft,'mold save must preserve saved draft');assert.equal(writes[0][0].mold.wall_mm,9);assert.equal(writes[0][1],'input-A');host.close()
}
function draftSibling(mutation){
  const writes=[];const host=harness(snapshot({setFabricationSettings:(...args)=>{writes.push(args);return true}}),{component:'MoldDraftCheck',mutation})
  change(host,'Required draft angle (degrees)','3');button(host,'Save draft settings').props.onClick()
  assert.deepEqual(writes[0][0].mold,mold(),'draft save must preserve saved mold');assert.equal(writes[0][0].draft.required_degrees,3);host.close()
}
await check('actual mold and draft Save handlers preserve each other',()=>{moldSibling();draftSibling()})
await check('legacy defaults are unsaved and a mold-only design cannot run an unsaved draft',()=>{
  const writes=[];let host=harness(snapshot({fabricationSettings:null,setFabricationSettings:(...args)=>{writes.push(args);return true}}))
  assert.match(text(host.tree()),/No mold recipe has been saved/);assert.equal(button(host,'Download mold halves (zip)').props.disabled,true)
  assert.equal(find(host,'input','Cavity offset (mm)').props.value,'0.2');button(host,'Save mold recipe').props.onClick()
  assert.equal(writes[0][0].schema_version,4);assert.equal('draft' in writes[0][0],false);assert.deepEqual(writes[0][0].mold.pins.centres_uv_mm,[])
  host.render();assert.equal(button(host,'Download mold halves (zip)').props.disabled,true);host.close()
  host=harness(snapshot({fabricationSettings:{schema_version:2,mold:mold()}}),{component:'MoldDraftCheck'})
  assert.match(text(host.tree()),/No draft settings have been saved/);assert.equal(button(host,'Save draft settings').props.disabled,false)
  assert.equal(button(host,'Run saved draft check').props.disabled,true);host.close()
})
await check('pin add/remove preserves explicit plane coordinates and maps every axis independently',()=>{
  for(const [axis,labels,xyz] of [['x',['y','z'],[3,14,-2]],['y',['x','z'],[14,3,-2]],['z',['x','y'],[14,-2,3]]]){
    const writes=[];const host=harness(snapshot({fabricationSettings:settingsInputs.withMoldRecipe(null,mold({axis,pins:{...mold().pins,centres_uv_mm:[]}})),setFabricationSettings:(...args)=>{writes.push(args);return true}}))
    button(host,'Add registration pin').props.onClick();host.render();assert.equal(button(host,'Save mold recipe').props.disabled,true,'blank positions must not silently become origin')
    change(host,`Pin 1 ${labels[0]} position (mm)`,'14');change(host,`Pin 1 ${labels[1]} position (mm)`,'-2');button(host,'Save mold recipe').props.onClick()
    assert.deepEqual(recipeInputs.pinCentres(writes[0][0].mold),[xyz]);assert.deepEqual(writes[0][0].mold.pins.centres_uv_mm,[[14,-2]])
    button(host,'Remove pin 1').props.onClick();host.render();button(host,'Save mold recipe').props.onClick();assert.deepEqual(writes[1][0].mold.pins.centres_uv_mm,[]);host.close()
  }
})
await check('finite numeric, resource and float32 extents validation refuses before any settings mutation',()=>{
  for(const[label,value]of[['Mold block wall (mm)','0'],['Mold block wall (mm)','-1'],['Mold parting position (mm)',''],['Mold parting position (mm)','Infinity'],
    ['Cavity offset (mm)','NaN'],['Pin radius (mm)','1e40'],['Pin total height (mm)','1e-40'],['Pin socket clearance (mm)','-1'],
    ['Insert seat clearance (mm)','-1'],['Mold samples per axis (8–96)','7'],['Mold samples per axis (8–96)','97'],['Mold samples per axis (8–96)','8.5']]){
    const writes=[];const host=harness(snapshot({setFabricationSettings:(...args)=>{writes.push(args);return true}}));change(host,label,value)
    button(host,'Save mold recipe').props.onClick();assert.deepEqual(writes,[],`${label}=${value}`);host.close()
  }
  const fields=recipeInputs.moldFields(mold())
  assert.throws(()=>recipeInputs.buildMoldRecipe({...fields,pins:Array.from({length:33},()=>['14','0'])}),/32 registration pins/)
  assert.throws(()=>recipeInputs.buildMoldRecipe({...fields,pins:[['1e20','0']]}),/cannot be resolved/)
  assert.throws(()=>recipeInputs.buildMoldRecipe({...fields,pinHeight:'1.1754943508222875e-38'}),/half-height/)
  assert.throws(()=>recipeInputs.buildMoldRecipe({...fields,pinRadius:'3e38',pinClearance:'3e38'}),/Socket radius/)
  assert.equal(recipeInputs.buildMoldRecipe({...fields,offset:'0',pinClearance:'0',resolution:'96'}).cavity_offset_mm,0)
})
function lateSave(mutation){const writes=[];const host=harness(snapshot({setFabricationSettings:(...args)=>{writes.push(args);return true}}),{mutation})
  change(host,'Mold block wall (mm)','9');host.latest={...host.state,documentEpoch:2};button(host,'Save mold recipe').props.onClick();assert.deepEqual(writes,[],'stale click must not save');host.close()}
await check('live click guard and dirty form require reload after sibling saves or variant changes',()=>{
  lateSave();const host=harness();change(host,'Mold block wall (mm)','9')
  host.update({revisionId:'new',documentEpoch:2,activeVariantId:'other',fabricationSettings:{...settings(),draft:{...draft,required_degrees:5},mold:mold({wall_mm:12})}})
  assert.equal(find(host,'input','Mold block wall (mm)').props.value,'9');assert.match(text(host.tree()),/Your text is retained/)
  assert.equal(button(host,'Save mold recipe').props.disabled,true);button(host,'Reload saved mold recipe').props.onClick();host.render()
  assert.equal(find(host,'input','Mold block wall (mm)').props.value,'12');host.close()
})
await check('project switching and disconnected/pending/shared states never save a stale form',()=>{
  const writes=[];const host=harness(snapshot({setFabricationSettings:(...args)=>{writes.push(args);return true}}));change(host,'Mold block wall (mm)','9')
  host.update({projectId:'other',revisionId:'other-input',documentEpoch:2,fabricationSettings:{schema_version:1,draft}})
  assert.equal(find(host,'input','Mold block wall (mm)').props.value,'8');assert.equal(button(host,'Download mold halves (zip)').props.disabled,true);host.close()
  for(const patch of [{status:'disconnected'},{pendingEdits:1},{projectJob:{id:'foreign',state:'running'}}]){
    const blocked=harness(snapshot({...patch,setFabricationSettings:(...args)=>{writes.push(args);return true}}));change(blocked,'Mold block wall (mm)','9');button(blocked,'Save mold recipe').props.onClick()
    assert.equal(button(blocked,'Check undercuts').props.disabled,true);assert.equal(button(blocked,'Add registration pin').props.disabled,true);blocked.close()
  }
  assert.deepEqual(writes,[])
})

class Socket {static OPEN=1;static last;readyState=1;sent=[];constructor(){Socket.last=this}send(raw){this.sent.push(JSON.parse(raw))}close(){this.readyState=3}receive(msg){this.onmessage?.({data:JSON.stringify(msg)})}}
globalThis.WebSocket=Socket;globalThis.window={location:{protocol:'http:',host:'fixture'}}
const doc=(revision=0,identity='input-A',saved=settings(),request_id)=>({type:'document',revision,revision_id:identity,variant_activation_id:'activation-A',active_variant_id:'main',
  name:'Mold',root:'body',order:['body'],nodes:[body],...(saved?{fabrication_settings:saved}:{}),request_id})
const mesh=(revision=0,identity='input-A',request_id)=>({type:'mesh',revision,revision_id:identity,request_id,vertices:[],faces:[],stiffness:[]})
const state=()=>store.useDocStore.getState()
function connect(saved=settings()){state().disconnect();state().connect('fixture');const ws=Socket.last;ws.onopen();ws.receive(doc(0,'input-A',saved));ws.receive(mesh());return ws}
await check('failed real settings save retains solve/identity and retryable mold draft; accepted ACK clears old results',async()=>{
  const ws=connect();state().requestSolve('preview');ws.receive({type:'solve',revision:0,revision_id:'input-A',request_id:ws.sent.at(-1).request_id,
    vertices:[],faces:[],displacementNormalized:[],maxDisplacement:1,converged:true,steps:1,quality:'preview'})
  const original={solve:state().solve,settings:state().fabricationSettings,epoch:state().documentEpoch}
  const host=harness(undefined,{instance:store.useDocStore});change(host,'Mold block wall (mm)','9');button(host,'Save mold recipe').props.onClick();host.render()
  const request=ws.sent.at(-1);assert.equal(request.expected_revision_id,'input-A');assert.equal(request.expected_variant_activation_id,'activation-A')
  assert.equal(state().solve,original.solve);assert.equal(state().documentEpoch,original.epoch)
  ws.receive({type:'error',request_id:request.request_id,message:'Disk persistence failed'});await host.settle()
  assert.equal(state().solve,original.solve);assert.equal(state().fabricationSettings,original.settings);assert.equal(state().revisionId,'input-A')
  assert.equal(button(host,'Save mold recipe').props.disabled,false);assert.match(text(host.tree()),/Disk persistence failed/)
  button(host,'Save mold recipe').props.onClick();host.render();const retry=ws.sent.at(-1)
  ws.receive(doc(1,'accepted',retry.settings,retry.request_id));assert.equal(state().solve,null)
  ws.receive(mesh(1,'accepted',retry.request_id));await host.settle();assert.equal(button(host,'Download mold halves (zip)').props.disabled,false)
  ws.receive({...doc(2,'remote',settingsInputs.withMoldRecipe(null,mold({wall_mm:13}))),active_variant_id:'other',variant_activation_id:'activation-B'});await host.settle()
  assert.equal(find(host,'input','Mold block wall (mm)').props.value,'13','ACK must remove old draft permanently');host.close();state().disconnect()
})
await check('actual document hydration preserves v1/v2/absence across reconnect and requests Undo normally',()=>{
  const ws=connect({schema_version:1,draft});assert.equal(state().fabricationSettings.schema_version,1)
  ws.receive(doc(1,'mold-only',settingsInputs.withMoldRecipe(null,mold())));assert.equal(state().fabricationSettings.draft,undefined)
  state().undo();assert.equal(ws.sent.at(-1).type,'undo');state().disconnect();connect(null);assert.equal(state().fabricationSettings,null);state().disconnect()
})
const clicked=[];const oldCreate=URL.createObjectURL,oldRevoke=URL.revokeObjectURL,oldTimer=globalThis.setTimeout
URL.createObjectURL=()=> 'blob:fixture';URL.revokeObjectURL=()=>{}
globalThis.document={createElement:()=>({click(){clicked.push({href:this.href,download:this.download})}})}
globalThis.setTimeout=(fn,ms,...args)=>{const timer=oldTimer(fn,ms,...args);timer.unref?.();return timer}
const response=(payload={fraction:0.02,isMoldable:false,summary:'Sampled opposing normals.'},extra={})=>({ok:true,headers:new Headers({'X-Project-Revision':'0','X-Design-Revision':'input-A','X-Job-ID':'mold-job'}),
  json:async()=>payload,blob:async()=>new Blob(['fixture']),...extra})
async function run(operation='mold',{mutation,requestModule,fetcher}={}){
  const ws=connect();let received;globalThis.fetch=async(url,init)=>{received={url,init};return fetcher?fetcher(url,init):response()}
  const host=harness(undefined,{instance:store.useDocStore,mutation,requestModule});button(host,operation==='mold'?'Download mold halves (zip)':'Check undercuts').props.onClick();await host.settle()
  return{host,ws,received}
}
await check('mold download uses strict saved endpoint, shared admission and exact revision headers',async()=>{
  clicked.length=0;const {host,received}=await run()
  assert.equal(received.url,'/export/fixture/mold-recipe');assert.equal(received.init.method,'POST');assert.deepEqual(JSON.parse(received.init.body),{})
  assert.equal(received.init.headers['X-Design-Revision'],'input-A');assert.equal(received.init.headers['X-Project-Revision'],'0');assert.ok(received.init.headers['X-Request-ID'])
  assert.equal(clicked.length,1);assert.equal(clicked[0].download,'fixture_mold.zip');assert.equal(state().pendingJob,null)
  assert.match(text(host.tree()),/validate manufacturing fit before use/);host.close()
})
await check('undercuts use saved plane only, remain qualified and disappear on local recipe edits',async()=>{
  const {host,received}=await run('undercuts');assert.equal(received.url,'/export/fixture/undercuts');assert.deepEqual(JSON.parse(received.init.body),{axis:'y',value:3})
  assert.match(text(host.tree()),/does not validate pin placement, fit or physical mold release/)
  change(host,'Mold block wall (mm)','9');assert.doesNotMatch(text(host.tree()),/Sampled opposing normals/);host.close()
})
async function unsavedRun(mutation){connect();let calls=0;globalThis.fetch=async()=>{calls++;return response()}
  const host=harness(undefined,{instance:store.useDocStore,mutation});change(host,'Mold block wall (mm)','9')
  button(host,'Download mold halves (zip)').props.onClick();await host.settle();assert.equal(calls,0,'dirty form cannot start a saved export');host.close()}
await check('dirty form refuses export at the actual handler, not just a disabled button',()=>unsavedRun())
async function lateBlob(requestModule=requests,action=()=>state().undo()){
  clicked.length=0;let finish;const {host,ws}=await run('mold',{requestModule,fetcher:()=>response(undefined,{blob:()=>new Promise(resolve=>{finish=resolve})})})
  assert.ok(finish);action(ws);finish(new Blob(['late']));await host.settle();assert.equal(clicked.length,0,'stale body must never trigger download')
  assert.doesNotMatch(text(host.tree()),/ZIP downloaded/);host.close()
}
await check('late ZIP body is discarded after Undo, project switch, disconnect, variant switch or global cancel',async()=>{
  for(const action of [()=>state().undo(),()=>state().connect('other'),()=>state().disconnect(),ws=>ws.receive({...doc(1,'other-variant'),active_variant_id:'other',variant_activation_id:'B'}),()=>state().cancelProjectJob()])await lateBlob(requests,action)
})
await check('HTTP refusal is visible and does not claim a successful download',async()=>{
  clicked.length=0;const {host}=await run('mold',{fetcher:()=>({ok:false,status:409,json:async()=>({detail:'Saved mold recipe required.'})})})
  assert.match(text(host.tree()),/Saved mold recipe required/);assert.equal(clicked.length,0);assert.equal(state().pendingJob,null);host.close()
})
await check('actual ExportPanel preserves every export/check and exposes recipe/pin limitations',()=>{
  const state=snapshot(),cache=new Map()
  function load(path){if(path.endsWith('.css'))return{};if(path===resolve(src,'store.ts'))return{...store,useDocStore:Object.assign(selector=>selector(state),{getState:()=>state})}
    if(cache.has(path))return cache.get(path);const result=compile(readFileSync(path,'utf8'),id=>{if(!id.startsWith('.'))return require(id);const base=resolve(dirname(path),id);return load([base,base+'.ts',base+'.tsx'].find(existsSync))});cache.set(path,result);return result}
  const html=renderToStaticMarkup(React.createElement(load(resolve(src,'components/ExportPanel.tsx')).default))
  for(const label of ['Download part STL','Download USD','Check undercuts','Download mold halves','Multi-material slices','Check wall thickness','Download shrinkage-compensated part STL',
    'Check mold draft angles','Save draft settings','Run saved draft check','Save mold recipe','Add registration pin'])assert.ok(html.includes(label),label)
  assert.match(html,/not a complete manufacturing package or release certificate/);assert.match(html,/positive clearance is not proof of a fit/)
  assert.match(html,/Half the entered total height projects across the parting plane/);assert.match(html,/physical surface distance can differ/)
})
await check('removing mold sibling merge is detected by actual Save',()=>assert.throws(()=>moldSibling(code=>code.replace('withMoldRecipe(settings, validated)','withMoldRecipe(null, validated)')),/mold save must preserve/))
await check('removing draft sibling merge is detected by actual Save',()=>assert.throws(()=>draftSibling(code=>code.replace('buildDraftSettings(fields, settings)','buildDraftSettings(fields)')),/draft save must preserve/))
await check('removing the last-moment epoch guard is detected',()=>assert.throws(()=>lateSave(code=>code.replace('latest.documentEpoch === epoch &&','')),/stale click must not save/))
await check('removing dirty-form handler guard is detected',()=>assert.rejects(()=>unsavedRun(code=>code.replace('unavailable || editing || !recipe','unavailable || !recipe')),/dirty form cannot start/))
await check('removing blob freshness guard is detected after Undo',async()=>{
  const original=readFileSync(resolve(src,'projectRequests.ts'),'utf8'),mutated=original.replace('  requireCurrentJob(job)','  // removed freshness check')
  assert.notEqual(mutated,original);const unsafe=compile(mutated,id=>require(id));await assert.rejects(()=>lateBlob(unsafe),/stale body must never trigger download/)
})
const compensated = (patch = {}) => ({ schema_version: 4, draft: structuredClone(draft), mold: mold({ channels: [],
  compensation: { kind: 'volumetric', shrinkage: .03, about_xyz_mm: [12,-4,8], ...patch } }) })
function enableCompensation(host) {
  find(host,'input','Enable mold cure compensation').props.onChange({target:{checked:true}});host.render()
}
function fillCompensation(host, kind='volumetric', percent='3') {
  change(host,'Mold shrinkage convention',kind,'select');change(host,'Mold cure shrinkage (%)',percent)
  for(const [axis,value] of [['x','12'],['y','-4'],['z','8']]) change(host,`Compensation centre ${axis} (mm)`,value)
}
function compensationSave(recipeModule=recipeInputs) {
  const writes=[],host=harness(snapshot({setFabricationSettings:(...args)=>(writes.push(args),true)}),{recipeModule})
  assert.equal(find(host,'input','Enable mold cure compensation').props.checked,false)
  enableCompensation(host)
  assert.equal(find(host,'select','Mold shrinkage convention').props.value,'')
  assert.equal(find(host,'input','Mold cure shrinkage (%)').props.value,'')
  for(const axis of ['x','y','z']) assert.equal(find(host,'input',`Compensation centre ${axis} (mm)`).props.value,'')
  button(host,'Save mold recipe').props.onClick();assert.deepEqual(writes,[],'enabling must not invent material data or a centre')
  fillCompensation(host);button(host,'Save mold recipe').props.onClick()
  assert.equal(elements(host.tree()).find(element=>element.type==='h3').props.children,'Saved mold recipe')
  assert.equal(writes[0][0].schema_version,4)
  assert.deepEqual(writes[0][0].mold.compensation,compensated().mold.compensation,'percentage converts exactly once')
  assert.deepEqual(writes[0][0].draft,draft);assert.deepEqual(writes[0][0].mold.pins,mold().pins)
  assert.equal(writes[0][0].mold.position_mm,3);assert.equal(writes[0][0].mold.cavity_offset_mm,-.2)
  assert.match(text(host.tree()),/physical calibration is unknown/)
  assert.match(text(host.tree()),/parting plane, pins, channels, wall thickness and clearances stay/)
  assert.match(text(host.tree()),/Positive compensation with declared rigid inserts is currently refused/)
  assert.match(text(host.tree()),/do not show the enlarged cavity/)
  host.close()
}
await check('actual compensation Save requires explicit values, converts percentage once and preserves world inputs',()=>compensationSave())
await check('compensation inputs reject unsupported conventions, percentages and centres without publishing',()=>{
  const fields=recipeInputs.moldFields(compensated().mold)
  for(const patch of [{compensationKind:''},{compensationKind:'guess'},{compensationPercent:''},{compensationPercent:'NaN'},
    {compensationPercent:'-1'},{compensationPercent:'100'},{compensationKind:'linear',compensationPercent:'5.01'},
    {compensationCenter:['','0','0']},{compensationCenter:['Infinity','0','0']},{compensationCenter:['1e40','0','0']}]) {
    assert.throws(()=>recipeInputs.buildMoldRecipe({...fields,...patch}))
  }
  for(const [kind,percent,expected] of [['linear','5',.05],['volumetric','99',.99],['linear','0',0]]) {
    assert.equal(recipeInputs.buildMoldRecipe({...fields,compensationKind:kind,compensationPercent:percent}).compensation.shrinkage,expected)
  }
  const writes=[],host=harness(snapshot({fabricationSettings:compensated(),setFabricationSettings:(...args)=>(writes.push(args),true)}))
  change(host,'Mold shrinkage convention','linear','select');change(host,'Mold cure shrinkage (%)','6')
  button(host,'Save mold recipe').props.onClick();assert.deepEqual(writes,[]);assert.match(text(host.tree()),/current tool support limit/);host.close()
})
function preservedCompensation(settingsModule=settingsInputs) {
  const current=compensated(),before=JSON.stringify(current),writes=[]
  const host=harness(snapshot({fabricationSettings:current,setFabricationSettings:(...args)=>(writes.push(args),true)}),{component:'MoldDraftCheck',settingsModule})
  // MoldDraftCheck builds its settings through moldDraft.ts, so independently
  // verify the merge too; that helper is the production boundary it uses.
  change(host,'Required draft angle (degrees)','4');button(host,'Save draft settings').props.onClick()
  assert.deepEqual(writes[0][0].mold,current.mold);assert.equal(writes[0][0].schema_version,4)
  const merged=settingsModule.withDraftSettings(current,{...draft,required_degrees:4})
  assert.equal(merged.schema_version,4,'draft save must retain schema 4')
  assert.deepEqual(merged.mold,current.mold,'draft save must retain compensation')
  merged.mold.compensation.about_xyz_mm[0]=999;assert.equal(JSON.stringify(current),before)
  host.close()
}
await check('actual draft Save preserves schema-4 compensation and detached merge inputs',()=>preservedCompensation())
await check('saved compensation reloads, can be disabled explicitly, and cannot save through a late revision',()=>{
  const writes=[],host=harness(snapshot({fabricationSettings:compensated(),setFabricationSettings:(...args)=>(writes.push(args),true)}))
  assert.equal(find(host,'input','Mold cure shrinkage (%)').props.value,'3')
  assert.equal(find(host,'select','Mold shrinkage convention').props.value,'volumetric')
  change(host,'Compensation centre x (mm)','13');host.latest={...host.state,revisionId:'new',documentEpoch:2}
  button(host,'Save mold recipe').props.onClick();assert.deepEqual(writes,[])
  host.latest=null;find(host,'input','Enable mold cure compensation').props.onChange({target:{checked:false}});host.render()
  button(host,'Save mold recipe').props.onClick();assert.equal(writes[0][0].mold.compensation,null)
  assert.deepEqual(writes[0][0].mold.pins,compensated().mold.pins);host.close()
})
function compensationIdentity(module=recipeInputs) {
  const original=compensated().mold
  assert.equal(module.sameMoldRecipe(original,structuredClone(original)),true)
  assert.equal(module.sameMoldRecipe(original,{...original,compensation:{about_xyz_mm:[12,-4,8],shrinkage:.03,kind:'volumetric'}}),true)
  for(const patch of [{kind:'linear'},{shrinkage:.04},{about_xyz_mm:[13,-4,8]}]) {
    assert.equal(module.sameMoldRecipe(original,compensated(patch).mold),false,'compensation changes invalidate retained recipe results')
  }
  assert.equal(module.sameMoldRecipe(original,{...original,compensation:null}),false)
  assert.equal(module.sameMoldRecipe({...original,compensation:{kind:'linear',shrinkage:0,about_xyz_mm:[0,0,0]}},{...original,compensation:null}),false)
}
await check('recipe result identity includes compensation convention, fraction, explicit centre and off state',()=>compensationIdentity())
await check('removing percentage conversion is detected by the actual Save handler',()=>{
  const original=readFileSync(resolve(src,'moldRecipe.ts'),'utf8'),mutated=original.replace('shrinkage: percent / 100','shrinkage: percent')
  assert.notEqual(mutated,original);const unsafe=compile(mutated,id=>require(id))
  assert.throws(()=>compensationSave(unsafe),/percentage converts exactly once/)
})
await check('dropping schema-4 sibling preservation is detected',()=>{
  const original=readFileSync(resolve(src,'fabricationSettings.ts'),'utf8'),mutated=original.replace('if (current?.schema_version === 4) return','if (false) return')
  assert.notEqual(mutated,original);const unsafe=compile(mutated,id=>require(id))
  assert.throws(()=>preservedCompensation(unsafe),/draft save must retain schema 4/)
})
await check('ignoring compensation in recipe identity is detected',()=>{
  const original=readFileSync(resolve(src,'moldRecipe.ts'),'utf8'),mutated=original.replace('sameMoldCompensation(a.compensation, b.compensation)','true')
  assert.notEqual(mutated,original);const unsafe=compile(mutated,id=>require(id))
  assert.throws(()=>compensationIdentity(unsafe),/compensation changes invalidate/)
})
state().disconnect();URL.createObjectURL=oldCreate;URL.revokeObjectURL=oldRevoke;globalThis.setTimeout=oldTimer
console.log(`Saved mold recipe: ${checks} checks passed (including eight detected mutations)`)
