/** Real DLP editor handlers and shared store transport; no geometry or sampling. */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { setImmediate as tick } from 'node:timers/promises'
import ts from 'typescript'
import * as store from './src/store.ts'
import * as inputs from './src/dlpCalibration.ts'
import * as settings from './src/fabricationSettings.ts'
import * as requests from './src/projectRequests.ts'
const require = createRequire(import.meta.url)
const source = readFileSync(new URL('./src/components/DlpCalibrationEditor.tsx', import.meta.url), 'utf8')
const recipe = { printer:'Fixture printer',resin:'Fixture resin',process:'Fixture process',source:'Synthetic test only',modulus_unit:'kPa',csv:'modulus,level\n20,10\n80,240\n',provenance:'measured_user_declared',spacing_mm:0.2 }
const draft = {axis:'z',position_mm:0,required_degrees:3,resolution:16,bounds_mm:null}
const mold = {axis:'y',position_mm:3,wall_mm:8,cavity_offset_mm:0.2,resolution:32,seat_clearance_mm:0,pins:{centres_uv_mm:[[14,0]],radius_mm:2,height_mm:8,clearance_mm:0.15}}
const body={id:'body',name:'Body',type:'Box',params:{size:[20,20,20]},inputs:[]}
const snapshot = patch => ({...store.useDocStore.getState(),projectId:'fixture',status:'connected',revisionId:'input-A',documentEpoch:1,documentRevision:0,variantActivationId:'activation-A',activeVariantId:'main',pendingEdits:0,pendingJob:null,projectJob:null,solving:false,animating:false,analysisRunning:false,fabricationSettings:{schema_version:2,draft,mold},nodes:{body},rootId:'body',mesh:{stiffness:[1]},errorMessage:null,setFabricationSettings(){return true},...patch})
function compile(code,deps){const exported={};new Function('require','exports',ts.transpileModule(code,{compilerOptions:{jsx:ts.JsxEmit.ReactJSX,module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2022}}).outputText)(deps,exported);return exported}
function harness(state=snapshot(),{instance,mutation,requestModule=requests,settingsModule=settings}={}) {
  const slots=[],listeners=new Set();let index=0,effects=[],tree
  const host={state,latest:null,tree:()=>tree};const current=()=>instance?instance.getState():host.state
  const same=(a,b)=>a&&b&&a.length===b.length&&a.every((x,i)=>Object.is(x,b[i]))
  const hooks={useState(initial){const at=index++;if(!(at in slots))slots[at]={value:typeof initial==='function'?initial():initial};return[slots[at].value,v=>{slots[at].value=typeof v==='function'?v(slots[at].value):v}]},useRef(initial){const at=index++;if(!(at in slots))slots[at]={current:initial};return slots[at]},useEffect(effect,deps){const at=index++;if(!slots[at]||!same(slots[at].deps,deps)){const old=slots[at];slots[at]={deps};effects.push(()=>{old?.cleanup?.();slots[at].cleanup=effect()})}}}
  const useDocStore=Object.assign(fn=>fn(current()),{getState:()=>host.latest??current(),subscribe:fn=>instance?instance.subscribe(fn):(listeners.add(fn),()=>listeners.delete(fn))})
  const modules={react:hooks,'../store':{...store,useDocStore},'../projectRequests':requestModule,'../dlpCalibration':inputs,'../fabricationSettings':settingsModule}
  let code=source;if(mutation){code=mutation(code);assert.notEqual(code,source,'mutation changes production source')}
  const component=compile(code,id=>id.endsWith('.css')?{}:modules[id]??require(id)).default
  host.render=()=>{index=0;effects=[];tree=component();effects.forEach(fn=>fn());return tree}
  host.update=patch=>{const old=host.state;host.state={...host.state,...patch};listeners.forEach(fn=>fn(host.state,old));host.render()}
  host.settle=async()=>{for(let i=0;i<4;i++){await tick();host.render()}}
  host.close=()=>slots.forEach(slot=>slot?.cleanup?.());host.render();return host
}
const elements=t=>Array.isArray(t)?t.flatMap(elements):t?.props?[t,...elements(t.props.children)]:[]
const text=t=>Array.isArray(t)?t.map(text).join(''):typeof t==='string'||typeof t==='number'?String(t):t?.props?text(t.props.children):''
function find(h,type,label){const found=elements(h.tree()).find(e=>e.type===type&&(type==='button'?text(e)===label:e.props['aria-label']===label));assert.ok(found,`${type}: ${label}`);return found}
const button=(h,label)=>find(h,'button',label)
function change(h,label,value,type='input'){find(h,type,label).props.onChange({target:{value,checked:value}});h.render()}
function fill(h){for(const k of ['printer','resin','process','source'])change(h,`DLP ${k}`,recipe[k]);change(h,'DLP modulus unit','kPa','select');change(h,'DLP calibration CSV',recipe.csv,'textarea');change(h,'DLP voxel pitch (mm)','0.2');change(h,'DLP data is measured',true)}
const preview=(r=recipe,revision='input-A')=>({kind:'dlp_calibration_preview',revision_id:revision,recipe:r,calibration:{moduli_pa:[20000,80000],levels:[10,240],range_pa:[20000,80000],source_sha256:'a'.repeat(64),calibration_sha256:'b'.repeat(64),physical_validation:'unknown'}})
const response=(payload=preview(),extra={})=>({ok:true,headers:new Headers({'X-Project-Revision':'0','X-Design-Revision':'input-A','X-Job-ID':'dlp-job'}),json:async()=>payload,blob:async()=>new Blob(['fixture']),...extra})
let checks=0
async function check(name,fn){await fn();checks++;console.log('ok   ',name)}

await check('explicit inputs and unit changes never fabricate a calibration or pitch',()=>{
  const fields=inputs.dlpFields();assert.equal(fields.spacing,'');assert.equal(fields.unit,'');assert.equal(fields.csv,'');assert.equal(fields.measured,false)
  assert.throws(()=>inputs.buildDlpRecipe(fields));const valid=inputs.dlpFields(recipe)
  assert.deepEqual(inputs.buildDlpRecipe(valid),recipe)
  for(const patch of [{spacing:''},{spacing:'0'},{spacing:'Infinity'},{unit:''},{measured:false},{csv:'é'.repeat(32769)},{printer:'a\u0000b'}])assert.throws(()=>inputs.buildDlpRecipe({...valid,...patch}))
  assert.equal(inputs.buildDlpRecipe({...valid,unit:'MPa'}).modulus_unit,'MPa')
})
function siblings(module=settings){
  const old={schema_version:2,draft:structuredClone(draft),mold:structuredClone(mold)}
  const merged=module.withDlpRecipe(old,recipe);assert.equal(merged.schema_version,5);assert.deepEqual(merged.draft,draft);assert.deepEqual(merged.mold,{...mold,channels:[],compensation:null})
  const draftSaved=module.withDraftSettings(merged,{...draft,required_degrees:5});assert.deepEqual(draftSaved.dlp,recipe);assert.deepEqual(draftSaved.mold,merged.mold)
  const moldSaved=module.withMoldRecipe(merged,{...mold,wall_mm:10});assert.deepEqual(moldSaved.dlp,recipe);assert.deepEqual(moldSaved.draft,draft)
  merged.mold.pins.centres_uv_mm[0][0]=999;merged.draft.required_degrees=99;assert.equal(old.mold.pins.centres_uv_mm[0][0],14);assert.equal(old.draft.required_degrees,3)
}
await check('all three save directions preserve and detach schema5 siblings; legacy mold gets explicit optional sections',()=>siblings())
await check('preview requires matching recipe/revision and honest finite row data',()=>{
  assert.deepEqual(inputs.readDlpPreview(preview(),recipe,'input-A'),preview())
  for(const bad of [{...preview(),revision_id:'old'},{...preview(),recipe:{...recipe,modulus_unit:'Pa'}},{...preview(),calibration:{...preview().calibration,physical_validation:'verified'}},{...preview(),calibration:{...preview().calibration,range_pa:[0,80000]}},{...preview(),calibration:{...preview().calibration,levels:[1.5,300]}}])assert.throws(()=>inputs.readDlpPreview(bad,recipe,'input-A'))
})

class Socket {static OPEN=1;static last;readyState=1;sent=[];constructor(){Socket.last=this}send(s){this.sent.push(JSON.parse(s))}close(){this.readyState=3}receive(m){this.onmessage?.({data:JSON.stringify(m)})}}
globalThis.WebSocket=Socket;globalThis.window={location:{protocol:'http:',host:'fixture'}}
const state=()=>store.useDocStore.getState()
const doc=(revision=0,id='input-A',settingsValue={schema_version:2,draft,mold},request_id)=>({type:'document',revision,revision_id:id,active_variant_id:'main',variant_activation_id:'activation-A',name:'DLP',root:'body',order:['body'],nodes:[body],fabrication_settings:settingsValue,request_id})
const mesh=(revision=0,id='input-A',request_id)=>({type:'mesh',revision,revision_id:id,vertices:[],faces:[],stiffness:[1],request_id})
function connect(saved){state().disconnect();state().connect('fixture');const ws=Socket.last;ws.onopen();ws.receive(doc(0,'input-A',saved));ws.receive(mesh());return ws}
async function reviewed({mutation}={}){const ws=connect();const h=harness(undefined,{instance:store.useDocStore,mutation});fill(h);globalThis.fetch=async()=>response();await button(h,'Review calibration').props.onClick();await h.settle();return {h,ws}}
await check('review then real atomic save, failed persistence retry, accepted ACK readback and download gating',async()=>{
  const {h,ws}=await reviewed();assert.equal(button(h,'Save DLP recipe').props.disabled,false);assert.match(text(h.tree()),/20000–80000 Pa/)
  button(h,'Save DLP recipe').props.onClick();h.render();const request=ws.sent.at(-1);assert.equal(request.type,'set_fabrication_settings');assert.deepEqual(request.settings.dlp,recipe);assert.deepEqual(request.settings.draft,draft);assert.equal(request.expected_revision_id,'input-A')
  ws.receive({type:'error',request_id:request.request_id,message:'Persistence failure'});await h.settle();assert.match(text(h.tree()),/Persistence failure/);assert.equal(state().fabricationSettings.schema_version,2)
  button(h,'Save DLP recipe').props.onClick();h.render();const retry=ws.sent.at(-1);ws.receive(doc(1,'saved',retry.settings,retry.request_id));ws.receive(mesh(1,'saved',retry.request_id));await h.settle()
  assert.equal(find(h,'textarea','DLP calibration CSV').props.value,recipe.csv);assert.equal(button(h,'Download saved DLP slices (zip)').props.disabled,false)
  change(h,'DLP modulus unit','MPa','select');assert.equal(button(h,'Download saved DLP slices (zip)').props.disabled,true);assert.equal(button(h,'Save DLP recipe').props.disabled,true)
  h.close();state().disconnect()
})
async function changedReview(mutation){const {h}=await reviewed({mutation});change(h,'DLP calibration CSV',recipe.csv+'\n','textarea');button(h,'Save DLP recipe').props.onClick();assert.notEqual(Socket.last.sent.at(-1)?.type,'set_fabrication_settings');assert.equal(button(h,'Save DLP recipe').props.disabled,true);h.close();state().disconnect()}
await check('changing raw text or units invalidates a review before save',async()=>{
  await changedReview();const {h}=await reviewed();change(h,'DLP modulus unit','Pa','select');assert.equal(button(h,'Save DLP recipe').props.disabled,true);assert.doesNotMatch(text(h.tree()),/Calibration reviewed/);h.close();state().disconnect()
})
await check('late document or connection changes retain text and discard preview; stale click cannot save',async()=>{
  for(const patch of [{status:'disconnected'},{revisionId:'other',documentEpoch:2},{pendingEdits:1}]){
    const writes=[];let current=true;const job={headers:{},isCurrent:()=>current,accept(){},finish(){},cancel(){current=false}}
    const h=harness(snapshot({beginHttpJob:()=>job,setFabricationSettings:(...args)=>{writes.push(args);return true}}));fill(h);globalThis.fetch=async()=>response();await button(h,'Review calibration').props.onClick();await h.settle();const oldSave=button(h,'Save DLP recipe').props.onClick
    h.latest={...h.state,...patch};oldSave();assert.deepEqual(writes,[]);h.latest=null;h.update(patch);assert.equal(button(h,'Save DLP recipe').props.disabled,true);assert.equal(find(h,'textarea','DLP calibration CSV').props.value,recipe.csv);h.close()
  }
})
await check('a response arriving after CSV change or revision change cannot restore review',async()=>{
  for(const mode of ['text','revision']){
    const ws=connect();const h=harness(undefined,{instance:store.useDocStore});fill(h);let resolve;globalThis.fetch=()=>new Promise(r=>resolve=r);button(h,'Review calibration').props.onClick();h.render()
    if(mode==='text')change(h,'DLP calibration CSV',recipe.csv+'\n','textarea');else ws.receive(doc(1,'other'))
    resolve(response());await h.settle();assert.equal(button(h,'Save DLP recipe').props.disabled,true);assert.doesNotMatch(text(h.tree()),/Calibration reviewed/);h.close();state().disconnect()
  }
})
await check('CSV upload reads bounded data and ignores stale asynchronous uploads',async()=>{
  const h=harness();let resolve;const file={size:10,arrayBuffer:()=>new Promise(r=>resolve=r)}
  find(h,'input','Upload DLP calibration CSV').props.onChange({target:{files:[file],value:'chosen'}});h.render();change(h,'DLP printer','new printer');resolve(new TextEncoder().encode(recipe.csv));await h.settle();assert.equal(find(h,'textarea','DLP calibration CSV').props.value,'')
  const bomCsv='\ufeff'+recipe.csv
  find(h,'input','Upload DLP calibration CSV').props.onChange({target:{files:[{size:recipe.csv.length+3,arrayBuffer:async()=>new TextEncoder().encode(bomCsv)}],value:'chosen'}});await h.settle();assert.equal(find(h,'textarea','DLP calibration CSV').props.value,bomCsv)
  find(h,'input','Upload DLP calibration CSV').props.onChange({target:{files:[{size:1,arrayBuffer:async()=>new Uint8Array([255])}],value:'chosen'}});await h.settle();assert.match(text(h.tree()),/encoded data was not valid/);assert.equal(find(h,'textarea','DLP calibration CSV').props.value,bomCsv)
  find(h,'input','Upload DLP calibration CSV').props.onChange({target:{files:[{size:65537,arrayBuffer:()=>{throw Error('must not read')}}],value:'chosen'}});await h.settle();assert.match(text(h.tree()),/exceeds 64 KiB/);h.close()
  const saved=harness(snapshot({fabricationSettings:settings.withDlpRecipe(null,recipe)}));let finish
  find(saved,'input','Upload DLP calibration CSV').props.onChange({target:{files:[{size:10,arrayBuffer:()=>new Promise(r=>finish=r)}],value:'chosen'}});saved.render()
  assert.equal(button(saved,'Download saved DLP slices (zip)').props.disabled,true,'a pending upload is an unsaved edit')
  finish(new TextEncoder().encode(recipe.csv));await saved.settle();saved.close()
})
const clicked=[];const oldCreate=URL.createObjectURL,oldRevoke=URL.revokeObjectURL,oldTimer=globalThis.setTimeout
URL.createObjectURL=()=> 'blob:dlp';URL.revokeObjectURL=()=>{};globalThis.document={createElement:()=>({click(){clicked.push(this.download)}})}
globalThis.setTimeout=(fn,ms,...args)=>{const timer=oldTimer(fn,ms,...args);timer.unref?.();return timer}
await check('saved export uses empty-body coordinated route and refuses wrong response identity or stale blob',async()=>{
  for(const mode of ['good','wrong','stale']){
    const ws=connect(settings.withDlpRecipe(null,recipe));const h=harness(undefined,{instance:store.useDocStore});let received;const before=clicked.length
    globalThis.fetch=async(url,init)=>{received={url,init};return response({},mode==='wrong'?{headers:new Headers({'X-Project-Revision':'0','X-Design-Revision':'wrong','X-Job-ID':'dlp-job'})}:mode==='stale'?{blob:async()=>{ws.receive(doc(1,'other',settings.withDlpRecipe(null,recipe)));return new Blob(['old'])}}:{})}
    await button(h,'Download saved DLP slices (zip)').props.onClick();await h.settle();assert.match(received.url,/volume-recipe$/);assert.deepEqual(JSON.parse(received.init.body),{});assert.equal(clicked.length-before,mode==='good'?1:0);h.close();state().disconnect()
  }
})
await check('missing mesh/material, unsaved edits and shared jobs keep download unavailable',()=>{
  for(const patch of [{mesh:null},{mesh:{stiffness:[]}},{mesh:{stiffness:null}},{status:'disconnected'},{pendingEdits:1},{projectJob:{id:'other',state:'running'}}]){
    const h=harness(snapshot({fabricationSettings:settings.withDlpRecipe(null,recipe),...patch}));assert.equal(button(h,'Download saved DLP slices (zip)').props.disabled,true);h.close()
  }
})
await check('mutations lose siblings, bypass review or accept mismatched conversion and are detected',async()=>{
  assert.throws(()=>siblings({...settings,withDraftSettings:(current,value)=>({schema_version:1,draft:value})}),assert.AssertionError)
  assert.throws(()=>siblings({...settings,withMoldRecipe:(_current,value)=>({schema_version:4,mold:value})}),assert.AssertionError)
  async function lateSave(mutation){
    const writes=[];const job={headers:{},isCurrent:()=>true,accept(){},finish(){},cancel(){}}
    const h=harness(snapshot({beginHttpJob:()=>job,setFabricationSettings:(...args)=>{writes.push(args);return true}}),{mutation});fill(h);globalThis.fetch=async()=>response()
    await button(h,'Review calibration').props.onClick();await h.settle();h.latest={...h.state,documentEpoch:2};button(h,'Save DLP recipe').props.onClick();h.close();assert.deepEqual(writes,[],'late stale save must not persist')
  }
  await lateSave();await assert.rejects(()=>lateSave(s=>s.replace('const live = () => intent.current === renderIntent && currentDocument()','const live = () => true')),assert.AssertionError)
  const helper=readFileSync(new URL('./src/dlpCalibration.ts',import.meta.url),'utf8');const mutated=compile(helper.replace("p.revision_id !== revision",'false'),require)
  const rejectOld=module=>assert.throws(()=>module.readDlpPreview(preview(recipe,'old'),recipe,'input-A'))
  rejectOld(inputs);assert.throws(()=>rejectOld(mutated),assert.AssertionError)
})
URL.createObjectURL=oldCreate;URL.revokeObjectURL=oldRevoke;globalThis.setTimeout=oldTimer
console.log(`${checks} DLP calibration checks passed (including 4 detected mutations).`)
