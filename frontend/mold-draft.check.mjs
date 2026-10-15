/** Saved draft settings, actual component handlers and shared-job transport. No numerical work. */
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
import * as draftInputs from './src/moldDraft.ts'
import * as requests from './src/projectRequests.ts'
import * as fabrication from './src/fabricationInputs.ts'
const require = createRequire(import.meta.url)
const src = fileURLToPath(new URL('./src/', import.meta.url))
const settings = (patch = {}) => ({ schema_version: 1, draft: { axis: 'z', position_mm: 0, required_degrees: 1, resolution: 32, bounds_mm: null, ...patch } })
const body = { id: 'body', name: 'Part', type: 'Box', params: { size: [20,20,20] }, inputs: [] }
const snapshot = (patch = {}) => ({ ...store.useDocStore.getState(), projectId: 'fixture', status: 'connected', revisionId: 'input-A', documentEpoch: 1,
  variantActivationId: 'activation-A', activeVariantId: 'main', documentRevision: 0, pendingEdits: 0, projectJob: null, pendingJob: null,
  solving: false, animating: false, analysisRunning: false, fabricationSettings: settings(), nodes: { body }, order: ['body'], rootId: 'body', mesh: {},
  errorMessage: null, setFabricationSettings() { return true }, ...patch })
const report = (patch = {}) => ({ kind: 'mold_draft', revision_id: 'input-A', settings: settings(), status: 'sampled',
  statistics: { minimum_degrees: -12, median_degrees: 20, percentile_degrees: 2, percentile: 5, fraction_below_required: 0.01 },
  sample_count: 100, valid_normal_count: 100, invalid_normal_count: 0, invalid_field_count: 0, parting_line_count: 0,
  sampled_threshold_met: true, sampling: { resolution: 32, bounds_mm: [[-12,-12,-12],[12,12,12]], spacing_mm: 24/31, gradient_step_mm: 0.001 },
  qualification: { certifiable: false, physical_release: 'unknown' }, notes: ['Fixture sampling limitation.'], ...patch })
const empty = () => report({ status: 'unknown', statistics: { minimum_degrees: null, median_degrees: null, percentile_degrees: null, percentile: 5, fraction_below_required: null },
  sample_count: 0, valid_normal_count: 0, sampled_threshold_met: null })
const componentSource = readFileSync(resolve(src, 'components/MoldDraftCheck.tsx'), 'utf8')
function harness(state = snapshot(), { instance, mutation, request = requests.projectResponse } = {}) {
  const slots = [], listeners = new Set(); let index = 0, effects = [], tree
  const host = { state, latest: null, tree: () => tree }
  const current = () => instance ? instance.getState() : host.state
  const same = (a, b) => a && b && a.length === b.length && a.every((value, i) => Object.is(value, b[i]))
  const hooks = {
    useState(initial) { const at = index++; if (!(at in slots)) slots[at] = { value: typeof initial === 'function' ? initial() : initial }
      return [slots[at].value, value => { slots[at].value = typeof value === 'function' ? value(slots[at].value) : value }] },
    useRef(initial) { const at = index++; if (!(at in slots)) slots[at] = { current: initial }; return slots[at] },
    useEffect(effect, dependencies) { const at = index++; if (!slots[at] || !same(slots[at].dependencies, dependencies)) {
      const old = slots[at]; slots[at] = { dependencies }; effects.push(() => { old?.cleanup?.(); slots[at].cleanup = effect() }) } },
  }
  const useDocStore = Object.assign(selector => selector(current()), { getState: () => host.latest ?? current(),
    subscribe: listener => instance ? instance.subscribe(listener) : (listeners.add(listener), () => listeners.delete(listener)) })
  const deps = id => id === 'react' ? hooks : id === '../store' ? { ...store, useDocStore } : id === '../moldDraft' ? draftInputs
    : id === '../projectRequests' ? { ...requests, projectResponse: request } : id === '../fabricationInputs' ? fabrication : require(id)
  const exports = {}; let source = componentSource
  if (mutation) { source = mutation(source); assert.notEqual(source, componentSource, 'mutation changes component') }
  new Function('require', 'exports', ts.transpileModule(source, { compilerOptions: { jsx: ts.JsxEmit.ReactJSX,
    module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 } }).outputText)(deps, exports)
  host.render = () => { index = 0; effects = []; tree = exports.default({}); for (const effect of effects) effect(); return tree }
  host.update = patch => { const old = host.state; host.state = { ...host.state, ...patch }; for (const listener of listeners) listener(host.state, old); host.render() }
  host.settle = async () => { for (let i=0;i<3;i++) { await tick(); host.render() } }
  host.close = () => { for (const slot of slots) slot?.cleanup?.() }
  host.render(); return host
}
function elements(tree) { return Array.isArray(tree) ? tree.flatMap(elements) : tree?.props ? [tree, ...elements(tree.props.children)] : [] }
function text(tree) { return Array.isArray(tree) ? tree.map(text).join('') : typeof tree === 'string' || typeof tree === 'number' ? String(tree) : tree?.props ? text(tree.props.children) : '' }
function find(host, type, label) {
  const item = elements(host.tree()).find(item => item.type === type && (type === 'button' || type === 'a' ? text(item) === label : item.props['aria-label'] === label))
  assert.ok(item, `missing ${type} ${label}`); return item
}
const button = (host, label) => find(host, 'button', label)
function change(host, label, value, type = 'input') { find(host, type, label).props.onChange({ target: { value } }); host.render() }
let checks = 0
async function check(name, run) { await run(); checks++; console.log('ok    ' + name) }

await check('legacy defaults are visibly unsaved and running requires a save acknowledgement', () => {
  const writes = []; const host = harness(snapshot({ fabricationSettings: null, setFabricationSettings: (...args) => { writes.push(args); return true } }))
  assert.match(text(host.tree()), /No draft settings have been saved/)
  assert.equal(find(host,'select','Draft parting axis').props.value, 'z')
  assert.equal(find(host,'input','Draft parting position (mm)').props.value, '0')
  assert.equal(find(host,'input','Required draft angle (degrees)').props.value, '1')
  assert.equal(find(host,'input','Draft samples per axis').props.value, '32')
  assert.equal(button(host,'Run saved draft check').props.disabled, true)
  button(host,'Save draft settings').props.onClick()
  assert.deepEqual(writes, [[settings(), 'input-A']])
  host.render(); assert.equal(button(host,'Run saved draft check').props.disabled, true); host.close()
})
await check('saved settings populate controls without losing explicit bounds or zero requirements', () => {
  const saved = settings({ axis: 'x', position_mm: -8, required_degrees: 0, resolution: 16, bounds_mm: [[-20,-10,-5],[20,10,5]] })
  const host = harness(snapshot({ fabricationSettings: saved }))
  assert.equal(find(host,'input','Draft parting position (mm)').props.value, '-8')
  assert.equal(find(host,'input','Required draft angle (degrees)').props.value, '0')
  assert.equal(find(host,'select','Draft sampling region').props.value, 'custom')
  assert.equal(find(host,'input','Draft lo x').props.value, '-20')
  const writes = []; host.state.setFabricationSettings = (...args) => { writes.push(args); return true }
  change(host,'Required draft angle (degrees)','2'); button(host,'Save draft settings').props.onClick()
  assert.deepEqual(writes[0][0].draft.bounds_mm, saved.draft.bounds_mm); host.close()
})
await check('finite coordinate, angle, resolution and float32 bounds constraints refuse before optimistic edits', () => {
  for (const [label, value] of [['Draft parting position (mm)',''],['Draft parting position (mm)','NaN'],['Draft parting position (mm)','1e40'],
    ['Draft parting position (mm)','1e-40'],['Required draft angle (degrees)','-1'],['Required draft angle (degrees)','91'],
    ['Draft samples per axis','7'],['Draft samples per axis','65'],['Draft samples per axis','8.5']]) {
    const writes=[]; const host=harness(snapshot({setFabricationSettings:(...args)=>{writes.push(args);return true}}))
    change(host,label,value); button(host,'Save draft settings').props.onClick(); assert.deepEqual(writes,[],`${label}=${value}`); host.close()
  }
  const fields = draftInputs.draftFields(settings({bounds_mm:[[1,0,0],[2,1,1]]}))
  assert.throws(()=>draftInputs.buildDraftSettings({...fields,hi:['1.000000001','1','1']}),/numeric precision/)
  assert.throws(()=>draftInputs.buildDraftSettings({...fields,hi:['0','1','1']}),/exceed/)
  assert.equal(draftInputs.buildDraftSettings({...fields,degrees:'90',resolution:'64'}).draft.required_degrees,90)
})
function lateSave(mutation) {
  const writes=[]; const host=harness(snapshot({setFabricationSettings:(...args)=>{writes.push(args);return true}}),{mutation})
  change(host,'Required draft angle (degrees)','3')
  host.latest={...host.state,documentEpoch:2}
  button(host,'Save draft settings').props.onClick(); assert.deepEqual(writes,[],'stale render-to-save must not write'); host.close()
}
await check('stale save clicks and remotely revised drafts require explicit reload without discarding text', () => {
  lateSave()
  const host=harness(); change(host,'Required draft angle (degrees)','3')
  host.update({revisionId:'remote',documentEpoch:2,fabricationSettings:settings({required_degrees:5})})
  assert.equal(find(host,'input','Required draft angle (degrees)').props.value,'3')
  assert.equal(button(host,'Save draft settings').props.disabled,true)
  assert.match(text(host.tree()),/Your text is retained/)
  button(host,'Reload saved draft settings').props.onClick();host.render()
  assert.equal(find(host,'input','Required draft angle (degrees)').props.value,'5');host.close()
})
await check('a completed save removes its old draft so later remote changes cannot resurrect it', async () => {
  const host=harness();change(host,'Required draft angle (degrees)','3');button(host,'Save draft settings').props.onClick();host.render()
  host.update({pendingEdits:1,documentEpoch:2});host.update({revisionId:'saved',fabricationSettings:settings({required_degrees:3})})
  assert.equal(button(host,'Run saved draft check').props.disabled,true)
  host.update({pendingEdits:0});await host.settle()
  assert.equal(button(host,'Run saved draft check').props.disabled,false)
  host.update({revisionId:'later',documentEpoch:3,fabricationSettings:settings({required_degrees:6})})
  assert.equal(find(host,'input','Required draft angle (degrees)').props.value,'6');host.close()
})
await check('pending edits, disconnected state and shared jobs disable saving and running', () => {
  for (const patch of [{pendingEdits:1},{status:'disconnected'},{projectJob:{id:'foreign',state:'running'}}]) {
    const writes=[];const host=harness(snapshot({...patch,setFabricationSettings:(...args)=>{writes.push(args);return true}}))
    change(host,'Required draft angle (degrees)','4');button(host,'Save draft settings').props.onClick()
    assert.equal(button(host,'Run saved draft check').props.disabled,true);assert.deepEqual(writes,[]);host.close()
  }
})

class Socket {
  static OPEN=1;static last;readyState=1;sent=[]
  constructor(){Socket.last=this}
  send(value){this.sent.push(JSON.parse(value))}
  close(){this.readyState=3}
  receive(value){this.onmessage({data:JSON.stringify(value)})}
}
globalThis.WebSocket=Socket;globalThis.window={location:{protocol:'http:',host:'fixture'}}
const documentMessage=(revision=0,identity='input-A',saved=settings(),request_id)=>({type:'document',revision,revision_id:identity,variant_activation_id:'activation-A',
  active_variant_id:'main',name:'Draft fixture',nodes:[body],order:['body'],root:'body',...(saved===undefined?{}:{fabrication_settings:saved}),request_id})
const mesh=(revision=0,identity='input-A',request_id)=>({type:'mesh',revision,revision_id:identity,request_id,vertices:[],faces:[],stiffness:[]})
function connect(instance=store.useDocStore,saved=settings()){
  instance.getState().connect('fixture');const socket=Socket.last;socket.onopen();socket.receive(documentMessage(0,'input-A',saved));socket.receive(mesh());return socket
}
await check('actual store hydrates optional settings and sends one history mutation with input/activation identity', () => {
  const socket=connect();const state=()=>store.useDocStore.getState()
  assert.deepEqual(state().fabricationSettings,settings())
  assert.equal(state().setFabricationSettings(settings({required_degrees:4}),'stale'),false);assert.equal(socket.sent.length,0)
  assert.equal(state().setFabricationSettings(settings({required_degrees:4}),'input-A'),true)
  const command=socket.sent.at(-1);assert.equal(command.type,'set_fabrication_settings');assert.equal(command.expected_revision_id,'input-A')
  assert.equal(command.expected_variant_activation_id,'activation-A');assert.deepEqual(command.settings,settings({required_degrees:4}))
  assert.equal(state().fabricationSettings.draft.required_degrees,1,'saved inputs wait for acknowledgement')
  assert.equal(state().pendingEdits,1)
  assert.equal(state().setFabricationSettings(settings(),'input-A'),false,'pending mutation blocks another save')
  socket.receive(documentMessage(1,'saved',command.settings,command.request_id));socket.receive(mesh(1,'saved',command.request_id))
  assert.equal(state().pendingEdits,0);assert.equal(state().fabricationSettings.draft.required_degrees,4)
  state().undo();assert.equal(socket.sent.at(-1).type,'undo')
  state().disconnect();state().connect('legacy');const legacy=Socket.last;legacy.onopen()
  const msg=documentMessage();delete msg.fabrication_settings;legacy.receive(msg)
  assert.equal(state().fabricationSettings,null,'legacy omission remains unknown');state().disconnect()
})
await check('server refusal retains saved settings and reconnect/variant messages hydrate only their own settings', () => {
  const socket=connect();const state=()=>store.useDocStore.getState();state().setFabricationSettings(settings({required_degrees:4}),'input-A')
  const command=socket.sent.at(-1);socket.receive({type:'error',request_id:command.request_id,message:'refused'})
  assert.equal(state().pendingEdits,0);assert.equal(state().fabricationSettings.draft.required_degrees,1)
  socket.receive({...documentMessage(1,'other-variant',settings({axis:'y'})),variant_activation_id:'activation-B',active_variant_id:'other'})
  assert.equal(state().fabricationSettings.draft.axis,'y');state().disconnect();assert.equal(state().fabricationSettings,null)
})
async function saveTransaction(instance=store.useDocStore){
  const socket=connect(instance);const state=()=>instance.getState()
  state().requestSolve('preview');const solveRequest=socket.sent.at(-1)
  socket.receive({type:'solve',revision:0,revision_id:'input-A',request_id:solveRequest.request_id,quality:'preview',
    vertices:[0,0,0],faces:[],displacement:[0],displacementNormalized:[0],maxDisplacement:0,converged:true,steps:1})
  const original={solve:state().solve,nodes:state().nodes,settings:state().fabricationSettings,epoch:state().documentEpoch,identity:state().revisionId}
  assert.ok(original.solve,'a real solve response must be retained before saving')
  const host=harness(undefined,{instance});change(host,'Required draft angle (degrees)','3')
  button(host,'Save draft settings').props.onClick();host.render()
  const request=socket.sent.at(-1)
  assert.equal(state().solve,original.solve,'pending save must retain accepted results')
  assert.equal(state().documentEpoch,original.epoch,'pending save must not invalidate current input epoch')
  const count=socket.sent.length
  state().undo();state().setParam('body','size',[30,30,30],true)
  assert.equal(socket.sent.length,count,'edits and Undo must not overtake a pending settings save')
  socket.receive({type:'error',request_id:request.request_id,message:'Disk persistence failed'})
  await host.settle()
  assert.equal(state().solve,original.solve,'failed save must retain the accepted solve')
  assert.equal(state().nodes,original.nodes);assert.equal(state().fabricationSettings,original.settings)
  assert.equal(state().revisionId,original.identity);assert.equal(state().documentEpoch,original.epoch)
  assert.equal(state().pendingEdits,0);assert.equal(find(host,'input','Required draft angle (degrees)').props.value,'3')
  assert.equal(button(host,'Save draft settings').props.disabled,false,'failed save form must remain retryable')
  assert.match(text(host.tree()),/Disk persistence failed/)
  button(host,'Save draft settings').props.onClick();host.render();const retry=socket.sent.at(-1)
  assert.equal(state().solve,original.solve)
  socket.receive(documentMessage(1,'accepted',settings({required_degrees:3}),retry.request_id))
  assert.equal(state().solve,null,'accepted settings acknowledgement clears old results')
  assert.ok(state().documentEpoch>original.epoch)
  socket.receive(mesh(1,'accepted',retry.request_id));await host.settle()
  assert.equal(button(host,'Run saved draft check').props.disabled,false);assert.doesNotMatch(text(host.tree()),/settings were not saved/)
  host.close();state().disconnect()
}
await check('failed settings saves retain the accepted solve, input identity and retryable form; only successful ACK invalidates',()=>saveTransaction())
const response=(value=report(),extra={})=>({ok:true,headers:new Headers({'X-Project-Revision':'0','X-Design-Revision':'input-A','X-Job-ID':'draft-job',...extra}),json:async()=>value})
async function completed(value=report(),options={}){
  const instance=options.instance??store.useDocStore;const socket=connect(instance);let request
  globalThis.fetch=async(url,init)=>{request={url,init};return response(value)}
  const host=harness(undefined,{instance,mutation:options.mutation});button(host,'Run saved draft check').props.onClick();await host.settle()
  return{host,socket,request}
}
await check('actual Run handler reserves shared admission, sends only saved-settings intent and exact input headers', async () => {
  const {host,request}=await completed()
  assert.equal(request.url,'/export/fixture/draft');assert.equal(request.init.method,'POST');assert.deepEqual(JSON.parse(request.init.body),{})
  assert.equal(request.init.headers['X-Design-Revision'],'input-A');assert.equal(request.init.headers['X-Project-Revision'],'0');assert.ok(request.init.headers['X-Request-ID'])
  assert.equal(store.useDocStore.getState().pendingJob,null);host.close()
})
function qualificationCopy(host){
  const content=text(host.tree());assert.match(content,/-12°/);assert.match(content,/\+20°/);assert.match(content,/\+2°/)
  assert.match(content,/1% of usable samples \(not surface area\)/)
  assert.match(content,/Met by the sampled percentile only/)
  assert.match(content,/do not certify mold release/,'sampled result must not imply physical release approval')
  assert.match(content,/percentile can miss small adverse regions/)
}
await check('signed sampled statistics remain qualified even when a positive fifth percentile hides a negative minimum', async () => {
  const{host}=await completed();qualificationCopy(host)
  const link=find(host,'a','Download draft report JSON');assert.equal(link.props.href,'/export/fixture/draft.json?expected_revision_id=input-A')
  assert.match(text(host.tree()),/Parting z = 0 mm; requested angle 1°/);assert.match(text(host.tree()),/Fixture sampling limitation/);host.close()
})
await check('empty and invalid-normal results stay unknown while any usable subset is explicitly identified', async () => {
  let result=await completed(empty());assert.match(text(result.host.tree()),/Unknown: sampling is empty or incomplete/)
  assert.match(text(result.host.tree()),/Not measured/);assert.doesNotMatch(text(result.host.tree()),/Met by the sampled percentile only/);result.host.close()
  result=await completed(report({status:'unknown',invalid_normal_count:1,sample_count:101,sampled_threshold_met:null}))
  assert.match(text(result.host.tree()),/only the usable subset/);assert.match(text(result.host.tree()),/prevent a threshold verdict/);result.host.close()
})
await check('wrong revision/settings and impossible qualification or count payloads never become a result or download', async () => {
  for(const patch of [{revision_id:'other'},{settings:settings({axis:'x'})},{qualification:{certifiable:true,physical_release:'validated'}},
    {sample_count:99},{statistics:{...report().statistics,minimum_degrees:NaN}},{status:'sampled',invalid_field_count:1}]){
    const{host}=await completed(report(patch));assert.match(text(host.tree()),/incomplete or inconsistent measurements/)
    assert.equal(elements(host.tree()).filter(item=>item.type==='a').length,0);host.close()
  }
})
await check('unsaved local edits and every input lifecycle change remove the retained-result download', async () => {
  let result=await completed();change(result.host,'Required draft angle (degrees)','2');assert.equal(elements(result.host.tree()).filter(item=>item.type==='a').length,0);result.host.close()
  for(const update of [s=>s.getState().undo(),s=>s.getState().connect('other'),s=>s.getState().disconnect(),
    (s,ws)=>ws.receive({...documentMessage(1,'new-variant',settings()),active_variant_id:'other',variant_activation_id:'B'})]){
    result=await completed();update(store.useDocStore,result.socket);await result.host.settle()
    assert.equal(elements(result.host.tree()).filter(item=>item.type==='a').length,0);result.host.close()
  }
})
async function lateResult(mutation){
  const socket=connect();let completeJson;globalThis.fetch=async()=>({...response(),json:()=>new Promise(resolve=>{completeJson=resolve})})
  const host=harness(undefined,{instance:store.useDocStore,mutation});button(host,'Run saved draft check').props.onClick();await tick()
  store.useDocStore.getState().undo();completeJson(report());await host.settle()
  assert.equal(elements(host.tree()).filter(item=>item.type==='a').length,0,'late report must not create a stale download')
  assert.doesNotMatch(text(host.tree()),/Nominal sampled draft angles/);host.close();return socket
}
await check('late JSON after undo is discarded and cleanup targets only its own HTTP job', async()=>{
  await lateResult()
  connect();let done;globalThis.fetch=()=>new Promise(resolve=>{done=resolve})
  const host=harness(undefined,{instance:store.useDocStore});button(host,'Run saved draft check').props.onClick();await tick()
  const socket=Socket.last;const own=store.useDocStore.getState().pendingJob.requestId;host.close()
  assert.ok(socket.sent.some(message=>message.type==='cancel'&&message.request_id===own))
  done(response());await tick()
})
await check('global cancellation and HTTP errors never publish an approving result',async()=>{
  connect();let done;globalThis.fetch=()=>new Promise(resolve=>{done=resolve})
  const host=harness(undefined,{instance:store.useDocStore});button(host,'Run saved draft check').props.onClick();await tick()
  store.useDocStore.getState().cancelProjectJob();done(response());await host.settle()
  assert.equal(elements(host.tree()).filter(item=>item.type==='a').length,0);host.close()
  connect();globalThis.fetch=async()=>({ok:false,status:409,json:async()=>({detail:'Saved draft settings are required.'})})
  const refused=harness(undefined,{instance:store.useDocStore});button(refused,'Run saved draft check').props.onClick();await refused.settle()
  assert.match(text(refused.tree()),/Saved draft settings are required/);assert.equal(store.useDocStore.getState().pendingJob,null);refused.close()
})

await check('actual ExportPanel preserves every fabrication tool and includes the saved draft-check section',()=>{
  const state=snapshot();const cache=new Map()
  function load(path){
    if(path.endsWith('.css'))return{}
    if(path===resolve(src,'store.ts'))return{...store,useDocStore:Object.assign(selector=>selector(state),{getState:()=>state})}
    if(cache.has(path))return cache.get(path)
    const exports={};cache.set(path,exports)
    const deps=id=>{if(!id.startsWith('.'))return require(id);const base=resolve(dirname(path),id);return load([base,base+'.ts',base+'.tsx'].find(existsSync))}
    new Function('require','exports',ts.transpileModule(readFileSync(path,'utf8'),{compilerOptions:{jsx:ts.JsxEmit.ReactJSX,module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2022}}).outputText)(deps,exports)
    return exports
  }
  const html=renderToStaticMarkup(React.createElement(load(resolve(src,'components/ExportPanel.tsx')).default))
  for(const label of ['Download part STL','Download USD','Check undercuts','Download mold halves','Multi-material slices','Check wall thickness','Download shrinkage-compensated part STL',
    'Check mold draft angles','Save draft settings','Run saved draft check'])assert.ok(html.includes(label),label)
})
function mutate(from,to){assert.ok(componentSource.includes(from),'component mutation anchor');return source=>source.replace(from,to)}
await check('removing the live-save epoch guard is detected',()=>{
  assert.throws(()=>lateSave(mutate('latest.documentEpoch === epoch &&','')),/stale render-to-save/)
})
await check('removing physical-limit wording is detected by the real rendered result',async()=>{
  const{host}=await completed(report(),{mutation:mutate('These results do not certify mold release','These results certify mold release')})
  assert.throws(()=>qualificationCopy(host),/physical release approval/);host.close()
})
await check('relabeling the sampled fraction as surface area is detected',async()=>{
  const{host}=await completed(report(),{mutation:mutate('% of usable samples (not surface area)','% of surface area')})
  assert.throws(()=>qualificationCopy(host),/of usable samples/);host.close()
})
function mutatedStore(from,to){
  const source=readFileSync(resolve(src,'store.ts'),'utf8');assert.ok(source.includes(from));const exports={}
  new Function('require','exports',ts.transpileModule(source.replace(from,to),{compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2022}}).outputText)
    (id=>id.startsWith('.')?require(resolve(src,id)):require(id),exports)
  return exports.useDocStore
}
await check('dropping the requested design identity from saved-setting mutations is detected',()=>{
  const instance=mutatedStore("mutate({ type: 'set_fabrication_settings', settings, expected_revision_id: expectedRevisionId })","mutate({ type: 'set_fabrication_settings', settings })")
  const socket=connect(instance);instance.getState().setFabricationSettings(settings(),'input-A')
  assert.throws(()=>assert.equal(socket.sent.at(-1).expected_revision_id,'input-A'),assert.AssertionError);instance.getState().disconnect()
})
await check('restoring early invalidation is detected by the real failed-save transaction regression',async()=>{
  const instance=mutatedStore("mutate({ type: 'set_fabrication_settings', settings, expected_revision_id: expectedRevisionId })","invalidate(); mutate({ type: 'set_fabrication_settings', settings, expected_revision_id: expectedRevisionId })")
  await assert.rejects(()=>saveTransaction(instance),/pending save must retain/);instance.getState().disconnect()
})
await check('removing the pending-save barrier is detected before edits can overtake it',async()=>{
  const instance=mutatedStore("'switch_variant', 'set_fabrication_settings'","'switch_variant'")
  await assert.rejects(()=>saveTransaction(instance),/edits and Undo must not overtake/);instance.getState().disconnect()
})
store.useDocStore.getState().disconnect()
console.log(`Saved mold draft checks: ${checks} checks passed (including six detected mutations)`)
