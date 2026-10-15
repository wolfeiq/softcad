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
const evaluationSource = readFileSync(new URL('./src/components/MaterialEvaluationData.tsx', import.meta.url), 'utf8')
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
function harness({patch={},request,fitRequest,evaluationRequest,mutation}={}) {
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
  const evaluationData=compile(evaluationSource,id=>id==='react'?React:id==='../materialBatches'?material:id==='./MaterialBatchData'?data:require(id))
  const deps=id=>id==='react'?hooks:id==='../store'?{...store,useDocStore}:id==='../api'?{listMaterials:async()=>[{key:'preset-A',name:'Preset A'}]}:
    id==='../materialBatches'?{...material,materialRequest:requestFn,fitMaterialBatch:fitRequest??material.fitMaterialBatch,evaluateMaterialFit:evaluationRequest??material.evaluateMaterialFit}:id==='./MaterialBatchData'?data:id==='./MaterialEvaluationData'?evaluationData:require(id)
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
const emptyStatistics={count:0,rmse_pa:null,mae_pa:null,bias_pa:null,max_abs_error_pa:null,measured_rms_pa:null,relative_rmse:null,relative_rmse_reason:'no computed samples'}
const evaluationRows=[
  {row_number:2,mode:'uniaxial',specimen_id:'S1',included:true,exclusion_reason:'',stretch:1,measured_pa:0,predicted_pa:0,residual_pa:0,prediction_status:'computed',failure_reason:null,training_coverage:'in_range'},
  {row_number:3,mode:'uniaxial',specimen_id:'S3',included:true,exclusion_reason:'',stretch:1.3,measured_pa:10,predicted_pa:8,residual_pa:-2,prediction_status:'computed',failure_reason:null,training_coverage:'outside_range'},
  {row_number:4,mode:'uniaxial',specimen_id:'S4',included:false,exclusion_reason:'grip slipped',stretch:1.2,measured_pa:99,predicted_pa:null,residual_pa:null,prediction_status:'excluded',failure_reason:null,training_coverage:'excluded'},
  {row_number:5,mode:'planar',specimen_id:'S5',included:true,exclusion_reason:'',stretch:1.2,measured_pa:12,predicted_pa:15,residual_pa:3,prediction_status:'computed',failure_reason:null,training_coverage:'unseen_mode'},
  {row_number:6,mode:'uniaxial',specimen_id:'S6',included:true,exclusion_reason:'',stretch:21,measured_pa:5,predicted_pa:null,residual_pa:null,prediction_status:'out_of_operational_range',failure_reason:'Stretch exceeds interactive range',training_coverage:'outside_range'},
  {row_number:7,mode:'equibiaxial',specimen_id:'S7',included:true,exclusion_reason:'',stretch:1.2,measured_pa:0,predicted_pa:null,residual_pa:null,prediction_status:'nonfinite',failure_reason:'Prediction is not finite',training_coverage:'unseen_mode'},
]
const evaluation={schema_version:1,id:'evaluation-A',name:'Second-dataset evaluation',created_at:'2026-10-15',software_version:'fixture',origin:'local',imported_from_hash:null,
  fit_id:fit.id,fit_content_hash:fit.content_hash,source_fit_content_hash:fit.content_hash,training_batch_revision_id:batch.id,training_dataset_hash:batch.source_hash,
  evaluation_batch_revision_id:'batch-B',evaluation_dataset_hash:'target-source',model:'yeoh',coefficients:fit.coefficients,training_provenance:'synthetic',evaluation_provenance:'literature',rows:evaluationRows,
  counts:{total:6,included:5,excluded:1,predicted:3,failed:2,outside_training_range:2,unseen_mode:2},
  statistics:{count:3,rmse_pa:Math.sqrt(13/3),mae_pa:5/3,bias_pa:1/3,max_abs_error_pa:3,measured_rms_pa:Math.sqrt(244/3),relative_rmse:Math.sqrt(13/244),relative_rmse_reason:null},
  per_mode:{uniaxial:{count:2,rmse_pa:Math.sqrt(2),mae_pa:1,bias_pa:-1,max_abs_error_pa:2,measured_rms_pa:Math.sqrt(50),relative_rmse:.2,relative_rmse_reason:null},planar:{count:1,rmse_pa:3,mae_pa:3,bias_pa:3,max_abs_error_pa:3,measured_rms_pa:12,relative_rmse:.25,relative_rmse_reason:null},equibiaxial:emptyStatistics},
  overlap:{same_batch_revision:false,same_source_hash:false,shared_specimen_ids:['S1'],matching_included_rows:1},physical_validation:'unknown',experimental_independence:'unknown',notes:['Coefficients remain frozen.'],content_hash:'evaluation-hash'}
const targetBatch={...batch,id:'batch-B',batch_id:'family-B',name:'Second dataset',source_hash:'target-source',content_hash:'target-content'}
const evaluationCatalog={...catalog,batches:[batch,targetBatch],evaluations:[evaluation]}
function evaluationHarness({request,...options}={}){return harness({...options,request:async(pid,path,body,next)=>{
  const route=()=>path===''?evaluationCatalog:path==='/evaluations/evaluation-A'?evaluation:path==='/batches/batch-B'?targetBatch:next(pid,path,body)
  return request?request(pid,path,body,route):route()
}})}
async function prepareEvaluation(host,target='batch-B'){await host.settle();change(host,'select','Saved material fit','fit-A');await host.settle();change(host,'select','Evaluation batch revision',target);change(host,'input','Evaluation name','Check frozen law')}
function evaluationHtml(value=evaluation,mutation){const data=compile(dataSource,id=>id==='react'?React:id==='../materialBatches'?material:require(id))
  const input=mutation?mutation(evaluationSource):evaluationSource;if(mutation)assert.notEqual(input,evaluationSource)
  const component=compile(input,id=>id==='react'?React:id==='../materialBatches'?material:id==='./MaterialBatchData'?data:require(id)).default
  return renderToStaticMarkup(React.createElement(component,{evaluation:value,fit}))}
await check('evaluation report retains errors, skipped/excluded rows, provenance, ranges and unknown qualification',()=>{
  const html=evaluationHtml();for(const word of ['Experimental independence: unknown','Physical validation: unknown','2 included predictions unavailable','computed subset','Training stretch range:',material.materialNumber(1)+'–'+material.materialNumber(1.1),'Previously unseen mode','grip slipped','Prediction is not finite','Stretch exceeds interactive range','S1','Literature supplied data','predicted minus supplied','No automatic pass threshold'])assert.ok(html.includes(word),word)
  assert.match(html,/Same batch revision: No/);assert.match(html,/does not change fit qualification/);assert.match(html,/Original CSV order/)
  assert.equal((html.match(/<circle /g)??[]).length,5,'all included finite observations, including unavailable predictions, appear in plots')
  assert.doesNotMatch(html,/cy="(?:NaN|Infinity)"/)
})
await check('empty computed subsets and zero denominators remain unknown; replay and imported evidence never certify',()=>{
  const zero={...evaluation,origin:'imported',statistics:{...emptyStatistics,count:1,rmse_pa:0,mae_pa:0,bias_pa:0,max_abs_error_pa:0,measured_rms_pa:0,relative_rmse_reason:'measured RMS is zero'},overlap:{...evaluation.overlap,same_batch_revision:true,same_source_hash:true}}
  const html=evaluationHtml(zero);assert.match(html,/Relative RMSE<\/dt><dd>Unknown.*measured RMS is zero/);assert.match(html,/training-data replay/);assert.match(html,/Imported evaluation/);assert.match(html,/No training observations in this mode/)
  assert.doesNotMatch(html,/Physical validation: (?:passed|verified)/);assert.match(html,/different IDs|Different IDs/)
})
await check('actual evaluation dispatch uses frozen identities, no fitting options, shared job and immutable downloads',async()=>{
  const calls=[],job={isCurrent:()=>true,finish(){calls.push('finish')},cancel(){calls.push('cancel')}}
  const host=evaluationHarness({patch:{beginHttpJob:kind=>(calls.push(kind),job)},evaluationRequest:async(sent,body)=>(assert.equal(sent,job),calls.push(body),{catalog_revision_id:'catalog-B',evaluation})})
  await prepareEvaluation(host);button(host,'Evaluate frozen fit and save record').props.onClick();await host.settle()
  assert.equal(calls[0],'material_evaluation');assert.deepEqual(calls[1],{name:'Check frozen law',fit_id:'fit-A',evaluation_batch_revision_id:'batch-B',expected_catalog_revision_id:'catalog-A'})
  assert.equal(host.state.revisionId,'input-A');assert.ok(calls.includes('finish'));assert.match(host.html(),/Immutable evaluation saved with unchanged coefficients/)
  assert.equal(find(host,'a','Download this evaluation JSON').props.href,'/projects/fixture/materials/evaluations/evaluation-A')
  assert.equal(find(host,'a','Download evaluation source batch JSON').props.href,'/projects/fixture/materials/batches/batch-B')
  assert.ok(button(host,'Fit selected batch revision'),'existing fit controls remain reachable')
  host.update({projectId:'different',revisionId:'other',documentEpoch:2});assert.doesNotMatch(host.html(),/Download this evaluation JSON/);host.close()
})
await check('same training data stays selectable as explicit replay, including imported or unreviewed fits',async()=>{
  const calls=[],job={isCurrent:()=>true,finish(){},cancel(){}}
  const imported={...fit,origin:'imported'},host=evaluationHarness({patch:{beginHttpJob:()=>job},request:(pid,path,body,next)=>path===''?{...evaluationCatalog,reviewed_fit_ids:[],fits:[{...imported,comparison_available:false}]}:path==='/fits/fit-A'?imported:next(),evaluationRequest:async(sent,body)=>(calls.push(body),{catalog_revision_id:'catalog-B',evaluation:{...evaluation,evaluation_batch_revision_id:'batch-A'}})})
  await prepareEvaluation(host,'batch-A');assert.match(host.html(),/This is a replay of the training dataset/);assert.equal(button(host,'Evaluate frozen fit and save record').props.disabled,false)
  button(host,'Evaluate frozen fit and save record').props.onClick();await host.settle();assert.equal(calls[0].evaluation_batch_revision_id,'batch-A')
  const eligible=find(host,'select','Reviewed comparison fit');assert.equal(elements(eligible).filter(item=>item.type==='option').length,1,'evaluation cannot promote comparison eligibility');host.close()
})
async function staleEvaluation(mutation){let calls=0;const job={isCurrent:()=>true,finish(){},cancel(){}};const host=evaluationHarness({mutation,patch:{beginHttpJob:()=>job},evaluationRequest:async()=>{calls++;return{catalog_revision_id:'catalog-B',evaluation}}});await prepareEvaluation(host)
  host.latest={...host.state,materialCatalogRevisionId:'foreign'};button(host,'Evaluate frozen fit and save record').props.onClick();await host.settle();assert.equal(calls,0,'stale evaluation catalog must not dispatch');host.close()}
await check('evaluation start rejects render-to-click stale catalog, disconnection, pending edits and foreign jobs',async()=>{
  await staleEvaluation();for(const patch of [{status:'disconnected'},{pendingEdits:1},{projectJob:{id:'foreign',state:'running'}}]){
    let calls=0;const host=evaluationHarness({evaluationRequest:async()=>{calls++}});await prepareEvaluation(host);host.update(patch);button(host,'Evaluate frozen fit and save record').props.onClick();assert.equal(calls,0);host.close()
  }
})
async function lateEvaluation(mutation){
  const pending=deferred(),events=[],job={isCurrent:()=>false,finish(){events.push('finish')},cancel(){events.push('cancel')}}
  const host=evaluationHarness({mutation,patch:{beginHttpJob:()=>job},evaluationRequest:()=>pending.promise});await prepareEvaluation(host)
  button(host,'Evaluate frozen fit and save record').props.onClick();host.render();pending.resolve({catalog_revision_id:'catalog-B',evaluation});await host.settle()
  assert.doesNotMatch(host.html(),/Immutable evaluation saved/,'cancelled evaluation must not appear');assert.ok(events.includes('finish'));host.close()
}
await check('cancelled evaluations never publish late bodies and project/connection changes cancel only owned work',async()=>{
  await lateEvaluation()
  for(const patch of [{projectId:'other',documentEpoch:2},{status:'disconnected',documentEpoch:2},{revisionId:'input-B',documentEpoch:2}]){
    const pending=deferred(),events=[],job={isCurrent:()=>true,finish(){events.push('finish')},cancel(){events.push('cancel')}}
    const host=evaluationHarness({patch:{beginHttpJob:()=>job},evaluationRequest:()=>pending.promise});await prepareEvaluation(host);button(host,'Evaluate frozen fit and save record').props.onClick();host.render();host.update(patch)
    pending.resolve({catalog_revision_id:'catalog-B',evaluation});await host.settle();assert.ok(events.includes('cancel'));assert.doesNotMatch(host.html(),/Immutable evaluation saved/);host.close()
  }
})
await check('own catalog notice before evaluation response retains the new immutable report',async()=>{
  const events=[],job={isCurrent:()=>true,finish(){events.push('finish')},cancel(){events.push('cancel')}};let host
  host=evaluationHarness({patch:{beginHttpJob:()=>job},request:(pid,path,body,next)=>path===''?{...evaluationCatalog,catalog_revision_id:host?.state.materialCatalogRevisionId??'catalog-A'}:next(),evaluationRequest:async()=>{host.update({materialCatalogRevisionId:'catalog-B'});return{catalog_revision_id:'catalog-B',evaluation}}})
  await prepareEvaluation(host);button(host,'Evaluate frozen fit and save record').props.onClick();await host.settle();assert.match(host.html(),/Immutable evaluation saved/);assert.deepEqual(events,['finish']);host.close()
})
await check('evaluation failure is visible and mismatched fit hash cannot install a completed report',async()=>{
  for(const outcome of [new Error('Evaluation worker refused'),{...evaluation,fit_content_hash:'wrong'}]){
    const job={isCurrent:()=>true,finish(){},cancel(){}},host=evaluationHarness({patch:{beginHttpJob:()=>job},evaluationRequest:async()=>{if(outcome instanceof Error)throw outcome;return{catalog_revision_id:'catalog-B',evaluation:outcome}}})
    await prepareEvaluation(host);button(host,'Evaluate frozen fit and save record').props.onClick();await host.settle();assert.doesNotMatch(host.html(),/Immutable evaluation saved/);if(outcome instanceof Error)assert.match(host.html(),/Evaluation worker refused/);host.close()
  }
})
async function switchedEvaluation(mutation){const pending=deferred(),host=evaluationHarness({mutation,request:(pid,path,body,next)=>path==='/evaluations/evaluation-A'?pending.promise:next()})
  await host.settle();change(host,'select','Saved fit evaluation','evaluation-A');await tick();change(host,'select','Saved fit evaluation','')
  pending.resolve(evaluation);await host.settle();assert.doesNotMatch(host.html(),/Frozen-fit evaluation report/,'late deselected evaluation must stay hidden');host.close()}
await check('late selected evaluation response cannot cross selection or project context; fit linkage is checked',async()=>{
  await switchedEvaluation();const host=evaluationHarness({request:(pid,path,body,next)=>path==='/evaluations/evaluation-A'?{...evaluation,fit_content_hash:'wrong'}:next()})
  await host.settle();change(host,'select','Saved fit evaluation','evaluation-A');await host.settle();assert.match(host.html(),/identities do not match/);assert.doesNotMatch(host.html(),/Download this evaluation JSON/);host.close()
})
await check('evaluation records reload by immutable identity and bundle preview reports evaluation count',async()=>{
  const host=evaluationHarness({request:(pid,path,body,next)=>path==='/bundle/preview'?{valid:true,errors:[],warnings:['Imported evaluations preserve evidence only.'],batch_count:2,fit_count:1,evaluation_count:1}:next()})
  await host.settle();change(host,'select','Saved fit evaluation','evaluation-A');await host.settle();assert.match(host.html(),/Frozen-fit evaluation report/)
  change(host,'textarea','Material bundle JSON','{"schema_version":2}');button(host,'Preview material bundle').props.onClick();await host.settle();assert.match(host.html(),/2 batch revisions, 1 fits and 1 evaluations/)
  assert.equal(find(host,'a','Download this catalog bundle').props.href,'/projects/fixture/materials/bundle?expected_catalog_revision_id=catalog-A');host.close()
})
async function evaluationHttp(helper=material.evaluateMaterialFit){
  const socket=connect(),job=store.useDocStore.getState().beginHttpJob('material_evaluation');let captured
  globalThis.fetch=async(url,options)=>(captured={url,options},new Response(JSON.stringify({catalog_revision_id:'catalog-B',evaluation}),{headers:{'X-Job-ID':'evaluation-job','X-Project-Revision':'0','X-Design-Revision':'input-A'}}))
  const request={name:'Evaluation',fit_id:'fit-A',evaluation_batch_revision_id:'batch-B',expected_catalog_revision_id:'catalog-A'}
  const result=await helper(job,request);assert.equal(result.evaluation.id,'evaluation-A');assert.equal(captured.url,'/projects/fixture/materials/evaluations')
  assert.equal(captured.options.headers['X-Design-Revision'],'input-A');assert.equal(captured.options.headers['X-Project-Revision'],'0');assert.ok(captured.options.headers['X-Request-ID']);assert.deepEqual(JSON.parse(captured.options.body),request);job.finish()
  const second=store.useDocStore.getState().beginHttpJob('material_evaluation'),body=deferred();globalThis.fetch=async()=>({ok:true,headers:new Headers({'X-Job-ID':'evaluation-job-2','X-Project-Revision':'0','X-Design-Revision':'input-A'}),json:()=>body.promise})
  const pending=helper(second,request);await tick();socket.receive({type:'document',revision:1,revision_id:'input-B',name:'Changed',nodes:[],order:[],root:null});body.resolve({catalog_revision_id:'catalog-B',evaluation})
  await assert.rejects(pending,/changed|cancelled/,'evaluation body must recheck identity');second.finish();store.useDocStore.getState().disconnect()
}
await check('real evaluation HTTP helper pins design admission and catalog separately, including late JSON bodies',()=>evaluationHttp())
await check('removing evaluation catalog guard is detected before dispatch',()=>assert.rejects(()=>staleEvaluation(value=>value.replace("useDocStore.getState().materialCatalogRevisionId === captured.notice",'true')),/stale evaluation catalog must not dispatch/))
await check('removing evaluation job freshness guard is detected after cancellation',()=>assert.rejects(()=>lateEvaluation(value=>value.replace('job.isCurrent() && result.evaluation.fit_id','result.evaluation.fit_id')),/cancelled evaluation must not appear/))
await check('removing HTTP post-body freshness guard is detected by a design change',async()=>{
  const original=readFileSync(new URL('./src/materialBatches.ts',import.meta.url),'utf8'),mutated=original.replace("if (!job.isCurrent()) throw new DOMException('The design changed or the evaluation was cancelled.', 'AbortError')",'')
  assert.notEqual(mutated,original);const unsafe=compile(mutated,id=>require(id));await assert.rejects(()=>evaluationHttp(unsafe.evaluateMaterialFit),/evaluation body must recheck identity/);store.useDocStore.getState().disconnect()
})
await check('removing explicit experimental-independence qualification is detected in actual rendering',()=>{
  assert.throws(()=>assert.match(evaluationHtml(evaluation,value=>value.replace('Experimental independence: unknown.','')),/Experimental independence: unknown/))
})
console.log(`Material batches and evaluations: ${checks} checks passed (including eleven detected mutations)`)
