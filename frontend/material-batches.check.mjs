/** Actual material UI handlers, catalog messages and HTTP job guards; no fitting/numerics. */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'
import { setImmediate as tick } from 'node:timers/promises'
import ts from 'typescript'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import * as store from './src/store.ts'
import * as material from './src/materialBatches.ts'
const require = createRequire(import.meta.url)
const source = readFileSync(new URL('./src/components/MaterialBatchPanel.tsx', import.meta.url), 'utf8')
const dataSource = readFileSync(new URL('./src/components/MaterialBatchData.tsx', import.meta.url), 'utf8')
const csv = 'stretch,stress,mode,specimen_id,included,exclusion_reason\n1,0,uniaxial,S1,true,\n1.1,20,uniaxial,S1,true,\n1.2,99,uniaxial,S2,false,slipped'
const rows = [
  { row_number: 2, original: { stretch:'1', stress:'0', mode:'uniaxial', specimen_id:'S1' }, stretch:1, stress_pa:0, mode:'uniaxial', specimen_id:'S1', included:true, exclusion_reason:'', errors:[] },
  { row_number: 3, original: { stretch:'1.1', stress:'20', mode:'uniaxial', specimen_id:'S1' }, stretch:1.1, stress_pa:20000, mode:'uniaxial', specimen_id:'S1', included:true, exclusion_reason:'', errors:[] },
  { row_number: 4, original: { stretch:'1.2', stress:'99', mode:'uniaxial', specimen_id:'S2' }, stretch:1.2, stress_pa:99000, mode:'uniaxial', specimen_id:'S2', included:false, exclusion_reason:'slipped', errors:[] },
]
const batch = { schema_version:1,id:'batch-A',batch_id:'family-A',name:'Supplied batch',parent_revision_id:null,created_at:'2026-10-15',source_hash:'source-hash',content_hash:'batch-hash',
  source:{csv,stress_unit:'kPa',stretch_unit:'ratio',provenance:'synthetic',metadata:{equipment:null,cure:'room-temperature'}},rows,included_count:2,excluded_count:1 }
const fit = {schema_version:1,id:'fit-A',name:'Fixture fit',created_at:'2026-10-15',batch_revision_id:'batch-A',dataset_hash:'source-hash',
  options:{model:'yeoh',ogden_terms:2,starts:24,seed:0,nu:0.49,rho_kg_m3:1000},software_version:'fixture',origin:'local',imported_from_hash:null,
  coefficients:{C10:30000},youngs_modulus_pa:180000,modes:['uniaxial'],stretch_ranges:{uniaxial:[1,1.1]},
  diagnostics:{residual_pa:10,relative_residual:0.001,uncertainty:{C10:1},well_determined:{C10:true},start_agreement:null,degenerate_terms:false,at_bounds:false,redundant_terms:false,failure_reason:null,numerical_checks_passed:true},
  predictions:rows.filter(row=>row.included).map(row=>({row_number:row.row_number,mode:row.mode,specimen_id:row.specimen_id,stretch:row.stretch,measured_pa:row.stress_pa,predicted_pa:row.stress_pa+10,residual_pa:10})),
  physical_validation:'unknown',held_out_validation:'not_performed',notes:['Only supplied rows were fitted.'],content_hash:'fit-hash'}
const catalog = {catalog_revision_id:'catalog-A',batches:[batch],fits:[{...fit,comparison_key:'fit:fit-A',comparison_available:true}],reviewed_fit_ids:['fit-A']}
const preview = {valid:true,errors:[],source_hash:'source-hash',rows,included_count:2,excluded_count:1}
const state = patch => ({...store.useDocStore.getState(),projectId:'fixture',status:'connected',revisionId:'input-A',documentEpoch:1,documentRevision:0,
  materialCatalogRevisionId:'catalog-A',activeVariantId:'main',variantActivationId:'activation-A',pendingEdits:0,projectJob:null,pendingJob:null,
  solving:false,animating:false,analysisRunning:false,analysis:null,rootId:'body',nodes:{},mesh:{},...patch})
const compile = (text, deps) => {
  const exports={}; new Function('require','exports',ts.transpileModule(text,{compilerOptions:{jsx:ts.JsxEmit.ReactJSX,module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2022}}).outputText)(deps,exports);return exports
}
function harness({patch={},request,fitRequest,mutation}={}) {
  const slots=[],listeners=new Set(), calls=[];let index=0,effects=[],tree
  const host={state:state(patch),latest:null,calls,tree:()=>tree}
  const same=(a,b)=>a&&b&&a.length===b.length&&a.every((value,i)=>Object.is(value,b[i]))
  const hooks={
    useState(initial){const at=index++;if(!(at in slots))slots[at]={value:typeof initial==='function'?initial():initial};return[slots[at].value,value=>{slots[at].value=typeof value==='function'?value(slots[at].value):value}]},
    useRef(initial){const at=index++;if(!(at in slots))slots[at]={current:initial};return slots[at]},
    useEffect(effect,dependencies){const at=index++;if(!slots[at]||!same(slots[at].dependencies,dependencies)){const old=slots[at];slots[at]={dependencies};effects.push(()=>{old?.cleanup?.();slots[at].cleanup=effect()})}},
  }
  const useDocStore=Object.assign(selector=>selector(host.state),{getState:()=>host.latest??host.state,subscribe:listener=>(listeners.add(listener),()=>listeners.delete(listener))})
  const defaultRequest=async(_pid,path='',body)=>path===''?catalog:path==='/preview'?preview:path==='/batches/batch-A'?batch:path==='/fits/fit-A'?fit:
    path==='/batches'?{catalog_revision_id:'catalog-B',batch:{...batch,id:'batch-B',parent_revision_id:body.parent_revision_id}}:
    path.endsWith('/review')?{...catalog,catalog_revision_id:'catalog-B'}:path==='/bundle/preview'?{valid:true,errors:[],warnings:['Imported fits are unverified.'],batch_count:1,fit_count:1}:
    path==='/bundle/import'?{...catalog,catalog_revision_id:'catalog-B'}:Promise.reject(new Error('Unexpected route '+path))
  const requestFn=async(pid,path='',body)=>{calls.push([pid,path,body]);return request?request(pid,path,body,defaultRequest):defaultRequest(pid,path,body)}
  const data=compile(dataSource,id=>id==='react'?React:id==='../materialBatches'?material:require(id))
  const deps=id=>id==='react'?hooks:id==='../store'?{...store,useDocStore}:id==='../api'?{listMaterials:async()=>[{key:'preset-A',name:'Preset A'}]}:
    id==='../materialBatches'?{...material,materialRequest:requestFn,fitMaterialBatch:fitRequest??material.fitMaterialBatch}:id==='./MaterialBatchData'?data:require(id)
  const input=mutation?mutation(source):source;if(mutation)assert.notEqual(input,source,'mutation changes production code')
  const component=compile(input,deps).default
  host.render=()=>{index=0;effects=[];tree=component();for(const effect of effects)effect();return tree}
  host.update=patch=>{const previous=host.state;host.state={...host.state,...patch};for(const listener of listeners)listener(host.state,previous);host.render()}
  host.settle=async()=>{for(let i=0;i<5;i++){await tick();host.render()}}
  host.close=()=>{for(const slot of slots)slot?.cleanup?.()}
  host.html=()=>renderToStaticMarkup(tree)
  host.render();return host
}
function elements(tree){return Array.isArray(tree)?tree.flatMap(elements):tree?.props?[tree,...elements(tree.props.children)]:[]}
function text(tree){return Array.isArray(tree)?tree.map(text).join(''):typeof tree==='string'||typeof tree==='number'?String(tree):tree?.props?text(tree.props.children):''}
function find(host,type,label){const value=elements(host.tree()).find(item=>item.type===type&&(type==='button'||type==='a'?text(item)===label:item.props['aria-label']===label));assert.ok(value,`missing ${type} ${label}`);return value}
const button=(host,label)=>find(host,'button',label)
const change=(host,type,label,value)=>{find(host,type,label).props.onChange({target:{value}});host.render()}
const deferred=()=>{let resolve;const promise=new Promise(yes=>{resolve=yes});return{promise,resolve}}
async function csvPreview(host){await host.settle();change(host,'input','Batch name','New batch');change(host,'select','CSV stress unit','kPa');change(host,'textarea','Material CSV',csv);button(host,'Preview CSV and conversions').props.onClick();await host.settle()}
let checks=0
async function check(name,run){await run();checks++;console.log('ok    '+name)}

await check('empty CSV and unknown provenance require deliberate units; no example rows are imported',async()=>{
  const host=harness();await host.settle()
  assert.equal(find(host,'textarea','Material CSV').props.value,'');assert.equal(find(host,'select','Material data source').props.value,'unknown')
  assert.equal(find(host,'select','CSV stress unit').props.value,'');assert.equal(find(host,'input','Poisson ratio (optional)').props.value,'')
  button(host,'Preview CSV and conversions').props.onClick();await host.settle()
  assert.equal(host.calls.filter(call=>call[1]==='/preview').length,0)
  assert.match(host.html(),/original cross-sectional area/);assert.match(host.html(),/0.05 to 20/);host.close()
})
await check('actual CSV preview preserves original values, Pa conversion, specimen identity and exclusions',async()=>{
  const host=harness();await csvPreview(host)
  const call=host.calls.find(call=>call[1]==='/preview');assert.equal(call[2].stress_unit,'kPa');assert.equal(call[2].stretch_unit,'ratio');assert.equal(call[2].provenance,'unknown')
  assert.equal(call[2].metadata.temperature_c,null)
  const html=host.html();assert.ok(html.includes(material.materialNumber(20000)));assert.match(html,/slipped/);assert.match(html,/S2/);assert.match(html,/Original fields/);assert.match(html,/1 excluded rows/)
  button(host,'Save reviewed batch revision').props.onClick();await host.settle()
  const save=host.calls.find(call=>call[1]==='/batches');assert.equal(save[2].expected_catalog_revision_id,'catalog-A');assert.equal(save[2].parent_revision_id,null)
  assert.equal(save[2].csv,csv);assert.equal(host.state.revisionId,'input-A');host.close()
})
await check('invalid preview cannot save and visible row issues survive',async()=>{
  const host=harness({request:async(pid,path,body,next)=>path==='/preview'?{...preview,valid:false,errors:['Fix row 3'],rows:[{...rows[1],errors:['Invalid stretch'] }]}:next(pid,path,body)})
  await csvPreview(host);assert.match(host.html(),/Invalid stretch/);assert.equal(button(host,'Save reviewed batch revision').props.disabled,true)
  button(host,'Save reviewed batch revision').props.onClick();assert.equal(host.calls.some(call=>call[1]==='/batches'),false);host.close()
})
async function staleSave(mutation){const host=harness({mutation});await csvPreview(host);host.latest={...host.state,materialCatalogRevisionId:'catalog-foreign'}
  button(host,'Save reviewed batch revision').props.onClick();await host.settle();assert.equal(host.calls.some(call=>call[1]==='/batches'),false,'stale catalog must not save');host.close()}
await check('render-to-click catalog changes refuse saving without discarding CSV',()=>staleSave())
await check('catalog changes stale a preview while keeping text for explicit re-preview',async()=>{
  const host=harness();await csvPreview(host);host.update({materialCatalogRevisionId:'catalog-foreign'});await host.settle()
  assert.equal(find(host,'textarea','Material CSV').props.value,csv);assert.equal(button(host,'Save reviewed batch revision').props.disabled,true)
  assert.match(host.html(),/preview it again before saving/);host.close()
})
async function latePreview(mutation){const pending=deferred();const host=harness({mutation,request:async(pid,path,body,next)=>path==='/preview'?pending.promise:next(pid,path,body)})
  await csvPreview(host);host.update({projectId:'foreign',revisionId:'input-B',documentEpoch:2});pending.resolve(preview);await host.settle()
  assert.doesNotMatch(host.html(),/CSV ready for review/,'foreign preview must not appear');host.close()}
await check('late preview cannot cross projects or a reconnect input epoch',()=>latePreview())
await check('old catalog response cannot replace a later notification and refresh',async()=>{
  const pending=deferred();let list=0;const host=harness({request:async(pid,path,body,next)=>path===''&&list++===0?pending.promise:path===''?{...catalog,catalog_revision_id:'catalog-new',batches:[]}:next(pid,path,body)})
  host.update({materialCatalogRevisionId:'catalog-new'});await host.settle();pending.resolve(catalog);await host.settle()
  assert.match(host.html(),/Catalog revision: catalog-new/);assert.doesNotMatch(host.html(),/value="batch-A"/);host.close()
})
async function noticeRecovery(mutation){
  let currentCatalog='catalog-B';const host=harness({mutation,request:async(pid,path,body,next)=>path===''?{...catalog,catalog_revision_id:currentCatalog}:next(pid,path,body)})
  await csvPreview(host)
  assert.match(host.html(),/Catalog revision: catalog-B/,'fresh GET is authoritative even when notice is old')
  button(host,'Save reviewed batch revision').props.onClick();await host.settle()
  assert.equal(host.calls.find(call=>call[1]==='/batches')?.[2].expected_catalog_revision_id,'catalog-B','new GET under old notice remains writable')
  currentCatalog='catalog-D';host.update({materialCatalogRevisionId:'catalog-D'});await host.settle()
  host.update({materialCatalogRevisionId:'catalog-C'});await host.settle()
  assert.match(host.html(),/Catalog revision: catalog-D/,'reversed older notice must recover through fresh GET')
  await csvPreview(host);button(host,'Save reviewed batch revision').props.onClick();await host.settle()
  assert.equal(host.calls.filter(call=>call[1]==='/batches').at(-1)?.[2].expected_catalog_revision_id,'catalog-D','reversed notices do not strand writes');host.close()
}
await check('fresh GET catalog identity is writable under an older notice and recovers after reversed notifications',()=>noticeRecovery())
await check('file completion cannot overwrite later paste or cross a project switch',async()=>{
  const host=harness();await host.settle();const pending=deferred()
  find(host,'input','Material CSV file').props.onChange({target:{files:[{size:10,text:()=>pending.promise}]}})
  change(host,'textarea','Material CSV','user paste');pending.resolve(csv);await host.settle();assert.equal(find(host,'textarea','Material CSV').props.value,'user paste')
  const foreign=deferred();find(host,'input','Material CSV file').props.onChange({target:{files:[{size:10,text:()=>foreign.promise}]}})
  host.update({projectId:'foreign',revisionId:'input-B',documentEpoch:2});foreign.resolve(csv);await host.settle();assert.equal(find(host,'textarea','Material CSV').props.value,'user paste');host.close()
})
async function pendingFileSave(mutation){const host=harness({mutation});await csvPreview(host);const pending=deferred()
  find(host,'input','Material CSV file').props.onChange({target:{files:[{size:10,text:()=>pending.promise}]}})
  button(host,'Save reviewed batch revision').props.onClick();await host.settle();assert.equal(host.calls.some(call=>call[1]==='/batches'),false,'pending file selection invalidates old preview before render')
  pending.resolve(csv);await host.settle();host.close()}
await check('file selection immediately invalidates the previous preview even before re-render',()=>pendingFileSave())
await check('versioning an existing batch explicitly carries its immutable parent and metadata',async()=>{
  const host=harness();await host.settle();change(host,'select','Saved batch revision','batch-A');await host.settle();button(host,'Start a new revision from this batch').props.onClick();host.render()
  assert.equal(find(host,'select','Material data source').props.value,'synthetic');assert.equal(find(host,'textarea','Cure and preparation').props.value,'room-temperature')
  button(host,'Preview CSV and conversions').props.onClick();await host.settle();button(host,'Save reviewed batch revision').props.onClick();await host.settle()
  assert.equal(host.calls.find(call=>call[1]==='/batches')[2].parent_revision_id,'batch-A');host.close()
})
await check('fit options preserve unknown properties and reject invalid assumptions',()=>{
  const fields={model:'ogden',ogden_terms:'3',starts:'1',seed:'0',nu:'',rho_kg_m3:''};assert.deepEqual(material.fitOptions(fields),{model:'ogden',ogden_terms:3,starts:1,seed:0,nu:null,rho_kg_m3:null})
  for(const patch of [{nu:'0.5'},{nu:'-1'},{rho_kg_m3:'0'},{starts:'25'},{seed:'-1'},{ogden_terms:'4'},{nu:'NaN'}])assert.throws(()=>material.fitOptions({...fields,...patch}))
})
await check('saved fit renders source limits, conditional covariance and supplied-data labels',async()=>{
  const host=harness();await host.settle();change(host,'select','Saved material fit','fit-A');await host.settle();const html=host.html()
  assert.match(html,/Curve-fit numerical checks passed/);assert.match(html,/Physical validation: unknown/);assert.match(html,/Held-out validation: not performed/)
  assert.match(html,/Synthetic supplied data/);assert.match(html,/conditional local covariance/);assert.match(html,/batch-A/);assert.ok(html.includes('1–'+material.materialNumber(1.1)))
  assert.match(html,/shared linear axes/);assert.match(html,/Every fitted row and residual/);host.close()
})
function extremeChart(mutate){
  const data=compile(mutate?mutate(dataSource):dataSource,id=>id==='react'?React:id==='../materialBatches'?material:require(id))
  const extreme={...fit,origin:'imported',predictions:[{...fit.predictions[0],stretch:0.6,measured_pa:-1.2631e308,predicted_pa:-1.2631e308},{...fit.predictions[1],stretch:2,measured_pa:1.015e308,predicted_pa:1.015e308}]}
  const html=renderToStaticMarkup(React.createElement(data.FitDetails,{fit:extreme,batch}))
  assert.doesNotMatch(html,/(?:cx|cy|points|y1|y2)="[^"]*(?:NaN|Infinity)/,'finite imported rows must have finite chart coordinates')
  assert.match(html,/−|e\+308|1.26310e/)
}
await check('finite imported stresses spanning the numeric range retain finite signed chart coordinates',()=>extremeChart())
function importedCheck(mutate){const data=compile(mutate?mutate(dataSource):dataSource,id=>id==='react'?React:id==='../materialBatches'?material:require(id))
  const imported={...fit,origin:'imported',diagnostics:{...fit.diagnostics,numerical_checks_passed:true}}
  const html=renderToStaticMarkup(React.createElement(data.FitDetails,{fit:imported,batch}))
  assert.doesNotMatch(html,/Curve-fit numerical checks passed/,'import origin must fail closed despite contradictory diagnostics');assert.match(html,/Refit its source batch locally/)}
await check('imported fit metadata cannot claim local numerical verification even if contradictory',()=>importedCheck())
await check('fit failures remain readable and do not imply physical validation',async()=>{
  const host=harness({request:async(pid,path,body,next)=>path==='/fits/fit-A'?{...fit,diagnostics:{...fit.diagnostics,numerical_checks_passed:false,failure_reason:'Optimizer did not converge'}}:next(pid,path,body)})
  await host.settle();change(host,'select','Saved material fit','fit-A');await host.settle();assert.match(host.html(),/Fit failed/);assert.match(host.html(),/Optimizer did not converge/);host.close()
})
await check('review sends catalog identity and comparison uses explicit reviewed stable fit ID and chosen preset',async()=>{
  const compared=[];const host=harness({patch:{runMaterialTable:args=>compared.push(args)},request:async(pid,path,body,next)=>path===''?{...catalog,reviewed_fit_ids:[]}:next(pid,path,body)})
  await host.settle();change(host,'select','Saved material fit','fit-A');await host.settle();button(host,'Mark reviewed (not validated)').props.onClick();await host.settle()
  assert.equal(host.calls.find(call=>call[1]==='/fits/fit-A/review')[2].expected_catalog_revision_id,'catalog-A');host.close()
  const selected=harness({patch:{runMaterialTable:args=>compared.push(args)}});await selected.settle()
  change(selected,'select','Reviewed comparison fit','fit-A');change(selected,'select','Reference material preset','preset-A');button(selected,'Compare reviewed fit with reference').props.onClick()
  assert.deepEqual(compared,[['fit:fit-A','preset-A']]);assert.match(selected.html(),/MaterialAssign still offers the existing presets/)
  selected.latest={...selected.state,materialCatalogRevisionId:'catalog-foreign'};button(selected,'Compare reviewed fit with reference').props.onClick();assert.equal(compared.length,1);selected.close()
})
await check('bundle import requires current successful preview; export pins catalog not design identity',async()=>{
  const host=harness();await host.settle();const link=find(host,'a','Download this catalog bundle');const url=new URL(link.props.href,'http://fixture')
  assert.equal(url.searchParams.get('expected_catalog_revision_id'),'catalog-A');assert.equal(url.searchParams.has('expected_revision_id'),false)
  change(host,'textarea','Material bundle JSON','{"fixture":true}');button(host,'Import reviewed bundle without overwriting').props.onClick();assert.equal(host.calls.some(call=>call[1]==='/bundle/import'),false)
  button(host,'Preview material bundle').props.onClick();await host.settle();assert.match(host.html(),/Imported fits are unverified/)
  button(host,'Import reviewed bundle without overwriting').props.onClick();await host.settle();assert.deepEqual(host.calls.find(call=>call[1]==='/bundle/import')[2],{bundle:{fixture:true},expected_catalog_revision_id:'catalog-A'});host.close()
})
await check('bundle collision errors are visible and cannot be imported',async()=>{
  const host=harness({request:async(pid,path,body,next)=>path==='/bundle/preview'?{valid:false,errors:['Batch ID already exists'],warnings:[],batch_count:0,fit_count:0}:next(pid,path,body)})
  await host.settle();change(host,'textarea','Material bundle JSON','{}');button(host,'Preview material bundle').props.onClick();await host.settle()
  assert.match(host.html(),/Batch ID already exists/);button(host,'Import reviewed bundle without overwriting').props.onClick();assert.equal(host.calls.some(call=>call[1]==='/bundle/import'),false);host.close()
})
await check('disconnection, pending edits and shared work prevent catalog writes and fit admission',async()=>{
  for(const patch of [{status:'disconnected'},{pendingEdits:1},{projectJob:{id:'foreign',state:'running'}}]){
    const host=harness();await csvPreview(host);host.update(patch);button(host,'Save reviewed batch revision').props.onClick();assert.equal(host.calls.some(call=>call[1]==='/batches'),false);host.close()
  }
})
await check('fit dispatch uses shared HTTP reservation and exact immutable batch/catalog IDs; server errors stay visible',async()=>{
  const received=[],job={isCurrent:()=>true,finish(){received.push('finish')},cancel(){received.push('cancel')}}
  const host=harness({patch:{beginHttpJob:kind=>(received.push(kind),job)},fitRequest:async(sent,body)=>(received.push(body),Promise.reject(new Error('fit refused: supplied stretch outside range')))})
  await host.settle();change(host,'select','Saved batch revision','batch-A');await host.settle();change(host,'input','Fit name','New fit');button(host,'Fit selected batch revision').props.onClick();await host.settle()
  assert.equal(received[0],'material_fit');assert.equal(received[1].batch_revision_id,'batch-A');assert.equal(received[1].expected_catalog_revision_id,'catalog-A');assert.equal(received[1].options.nu,null)
  assert.ok(received.includes('finish'));assert.match(host.html(),/fit refused: supplied stretch outside range/);host.close()
})
await check('fit completion after cancellation or project change cannot expose a stale record',async()=>{
  const pending=deferred(), events=[],job={isCurrent:()=>true,finish(){events.push('finish')},cancel(){events.push('cancel')}}
  const host=harness({patch:{beginHttpJob:()=>job},fitRequest:()=>pending.promise});await host.settle();change(host,'select','Saved batch revision','batch-A');await host.settle()
  change(host,'input','Fit name','New fit');button(host,'Fit selected batch revision').props.onClick();host.render();host.update({projectId:'foreign',revisionId:'input-B',documentEpoch:2})
  pending.resolve({catalog_revision_id:'catalog-B',fit});await host.settle();assert.ok(events.includes('cancel'));assert.doesNotMatch(host.html(),/Fit record saved/);host.close()
})
await check('own catalog publication before fit response does not cancel or discard the completed immutable fit',async()=>{
  const events=[],job={isCurrent:()=>true,finish(){events.push('finish')},cancel(){events.push('cancel')}};let host
  host=harness({patch:{beginHttpJob:()=>job},request:async(pid,path,body,next)=>path===''?{...catalog,catalog_revision_id:host?.state.materialCatalogRevisionId??'catalog-A'}:next(pid,path,body),
    fitRequest:async()=>{host.update({materialCatalogRevisionId:'catalog-B'});return{catalog_revision_id:'catalog-B',fit}}})
  await host.settle();change(host,'select','Saved batch revision','batch-A');await host.settle();change(host,'input','Fit name','New fit');button(host,'Fit selected batch revision').props.onClick();await host.settle()
  assert.match(host.html(),/Fit record saved/);assert.match(host.html(),/Immutable fit ID/);assert.deepEqual(events,['finish']);host.close()
})

class Socket{static OPEN=1;static last;readyState=1;sent=[];constructor(){Socket.last=this}send(value){this.sent.push(JSON.parse(value))}close(){this.readyState=3}receive(value){this.onmessage({data:JSON.stringify(value)})}}
globalThis.WebSocket=Socket;globalThis.window={location:{protocol:'http:',host:'fixture'}}
function connect(instance=store.useDocStore){instance.getState().connect('fixture');const socket=Socket.last;socket.onopen();socket.receive({type:'document',revision:0,revision_id:'input-A',material_catalog_revision_id:'catalog-A',name:'Fixture',nodes:[],order:[],root:null});return socket}
function catalogPreserves(instance=store.useDocStore){const socket=connect(instance);const solve={quality:'preview',marker:'expensive'},analysis={kind:'rod',revision_id:'input-A'};instance.setState({solve,analysis});const before=instance.getState()
  socket.receive({type:'material_catalog',catalog_revision_id:'catalog-B'});const after=instance.getState();assert.equal(after.materialCatalogRevisionId,'catalog-B');assert.equal(after.solve,solve,'catalog must preserve solve');assert.equal(after.analysis,analysis)
  assert.equal(after.documentEpoch,before.documentEpoch);assert.equal(after.revisionId,'input-A');assert.equal(after.nodes,before.nodes);instance.getState().disconnect();assert.equal(instance.getState().materialCatalogRevisionId,null)
  socket.receive({type:'material_catalog',catalog_revision_id:'obsolete'});assert.equal(instance.getState().materialCatalogRevisionId,null)}
await check('actual store catalog notifications preserve geometry, solve, report, history identity and connection isolation',()=>catalogPreserves())
await check('fit HTTP headers use design admission separately from catalog precondition and reject stale response bodies',async()=>{
  const socket=connect();let finishBody;const body=new Promise(resolve=>{finishBody=resolve});const job=store.useDocStore.getState().beginHttpJob('material_fit');let captured
  globalThis.fetch=async(url,options)=>(captured={url,options},new Response(JSON.stringify({catalog_revision_id:'catalog-B',fit}),{headers:{'X-Job-ID':'server-job','X-Project-Revision':'0','X-Design-Revision':'input-A'}}))
  const request={name:'Fit',batch_revision_id:'batch-A',options:fit.options,expected_catalog_revision_id:'catalog-A'}
  const result=await material.fitMaterialBatch(job,request);assert.equal(result.fit.id,'fit-A');assert.equal(captured.options.headers['X-Design-Revision'],'input-A');assert.equal(JSON.parse(captured.options.body).expected_catalog_revision_id,'catalog-A')
  assert.equal(captured.url,'/projects/fixture/materials/fits');assert.ok(captured.options.signal);job.finish()
  const second=store.useDocStore.getState().beginHttpJob('material_fit');globalThis.fetch=async()=>({ok:true,headers:new Headers({'X-Job-ID':'server-job-2','X-Project-Revision':'0','X-Design-Revision':'input-A'}),json:()=>body})
  const pending=material.fitMaterialBatch(second,request);await tick();socket.receive({type:'document',revision:1,revision_id:'input-B',name:'Changed',nodes:[],order:[],root:null});finishBody({catalog_revision_id:'catalog-B',fit})
  await assert.rejects(pending,/changed|cancelled/);second.finish();store.useDocStore.getState().disconnect()
})

await check('removing the latest catalog check fails stale Save regression',async()=>{
  await assert.rejects(()=>staleSave(value=>value.replace("useDocStore.getState().materialCatalogRevisionId === captured.notice",'true')),/stale catalog must not save/)
})
await check('removing preview context protection fails cross-project regression',async()=>{
  const mutate=value=>value.replace('catalogCurrent(captured, expected) && version === requests.current.csv','version === requests.current.csv').replace('matching(preview.context) && preview.catalog','true && preview.catalog')
  await assert.rejects(()=>latePreview(mutate),/foreign preview must not appear/)
})
await check('removing immediate CSV file invalidation check fails the pre-render save race',async()=>{
  await assert.rejects(()=>pendingFileSave(value=>value.replace('preview.version !== requests.current.csv || ','')),/pending file selection invalidates old preview/)
})
await check('trusting imported diagnostic flags fails the actual report rendering regression',()=>{
  assert.throws(()=>importedCheck(value=>value.replace("fit.origin === 'local' && ",'')),/import origin must fail closed/)
})
await check('treating a catalog notification as an edit fails preserved-solve regression',()=>{
  const input=readFileSync(new URL('./src/store.ts',import.meta.url),'utf8');const mutated=input.replace("if (msg.type === 'material_catalog') {","if (msg.type === 'material_catalog') { invalidate();")
  assert.notEqual(input,mutated)
  const exports=compile(mutated,id=>id.startsWith('./')?require(fileURLToPath(new URL('./src/'+id.slice(2),import.meta.url))):require(id))
  assert.throws(()=>catalogPreserves(exports.useDocStore),/catalog must preserve solve/);exports.useDocStore.getState().disconnect()
})
await check('using notification UUID as the catalog CAS identity fails reordered-notice recovery',async()=>{
  await assert.rejects(()=>noticeRecovery(value=>value.replace('useDocStore.getState().materialCatalogRevisionId === captured.notice && acceptedCatalog.current === expected','useDocStore.getState().materialCatalogRevisionId === expected')),/new GET under old notice remains writable/)
})
await check('subtracting unscaled signed stress extremes fails finite-coordinate regression',()=>{
  assert.throws(()=>extremeChart(value=>value.replace('(value / yScale - y0 / yScale) / ((y1 / yScale - y0 / yScale) || 1)','(value - y0) / (y1 - y0 || 1)')),/finite imported rows must have finite chart coordinates/)
})
console.log(`Material batches: ${checks} checks passed (including seven detected mutations)`)
