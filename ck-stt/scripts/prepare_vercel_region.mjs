// Build the base snapshot another Vercel region needs: the frozen public clips, the test fixtures and uv.
// The run controllers add the code, the private inputs and the checks. No STT calls.
//   node scripts/prepare_vercel_region.mjs --region bom1 --live
import {readFile,writeFile,mkdir,rename} from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
import {join,resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';
import {baseReceipt,digestFile,dispatchOnce,upload} from './vercel_models.mjs';

const {values:args}=parseArgs({options:{region:{type:'string'},live:{type:'boolean',default:false}}});
if(!args.region||args.region==='iad1')throw new Error('Name a region other than iad1');
const plan=JSON.parse(await readFile('config/vercel-models.json','utf8'));
const root=resolve('reports/vercel-models');await mkdir(root,{recursive:true});
const bundle=join(root,`base-${args.region}.tar.gz`),path=resolve(baseReceipt(args.region));
let state;try{state=JSON.parse(await readFile(path,'utf8'));}catch(e){if(e.code!=='ENOENT')throw e;}
if(state?.status==='ready'){console.log('Base already prepared: '+state.snapshotId);process.exit(0);}
if(!state){
  execFileSync('.venv/bin/python',['-c',`
import json,sys,tarfile
from pathlib import Path
sys.path.insert(0,'scripts')
from stt_bench.catalog import dataset_definition
from stt_bench.huggingface_data import verify_prepared
root=verify_prepared(dataset_definition('pipecat-stt-benchmark'))
files=[root/'prepared.json']
for subset in ('full','smoke'):
    manifest=root/subset/'manifest.json'
    files+=[manifest,*(manifest.parent/c['audio'] for c in json.loads(manifest.read_text())['clips'])]
for name in ('fleurs-en-us-smoke-v1','fleurs-en-us-deepgram-v2'):
    files+=[p for p in (Path('datasets')/name).rglob('*') if p.is_file()]
with tarfile.open(sys.argv[1],'w:gz',compresslevel=1) as t:
    for p in sorted(set(files)):t.add(p,arcname=str(p),recursive=False)
`,bundle],{stdio:'inherit'});
}
const bundleHash=await digestFile(bundle);
if(state&&state.bundleHash!==bundleHash)throw new Error('Base inputs changed during preparation');
console.log(`Base bundle ${bundle} ${bundleHash}`);
if(!args.live){console.log('Dry run: no sandbox was created. Add --live to create the base in '+args.region);process.exit(0);}
state??={status:'new',region:args.region,bundleHash,teamId:plan.teamId,projectId:plan.projectId,sandbox:`stt-benchmark-base-${args.region}`};
async function save(){state.updatedAt=new Date().toISOString();await writeFile(path+'.tmp',JSON.stringify(state,null,2)+'\n');await rename(path+'.tmp',path);}
const sdk=process.env.VERCEL_SANDBOX_SDK_DIR;if(!sdk)throw new Error('VERCEL_SANDBOX_SDK_DIR required');
const {Sandbox}=await import(pathToFileURL(join(sdk,'dist/index.js')));
const {getAuth}=await import(pathToFileURL(join(sdk,'dist/auth/index.js')));
const token=getAuth()?.token??process.env.VERCEL_TOKEN;if(!token)throw new Error('Vercel login missing');
const account={token,teamId:plan.teamId,projectId:plan.projectId},remote='/vercel/sandbox/stt-bench-v4';
let sb;
if(state.status==='new'){
  state.status='creating';await save();
  sb=await Sandbox.create({...account,name:state.sandbox,runtime:'python3.13',region:args.region,resources:{vcpus:2},
    timeout:3600000,persistent:true,ports:[],env:{},networkPolicy:{allow:plan.setupDomains}});
  state.status='created';await save();
}else if(state.status==='creating'||state.status==='snapshotting')throw new Error('Uncertain '+state.status+'; inspect '+state.sandbox+' before continuing');
else sb=await Sandbox.get({...account,name:state.sandbox});
try{
  if(sb.region!==args.region||sb.vcpus!==2||sb.memory!==4096)throw new Error('Base sandbox resources differ');
  if(state.status==='created'){
    if((await sb.runCommand({cmd:'mkdir',args:['-p',remote+'/base-upload']})).exitCode!==0)throw new Error('Upload directory failed');
    await upload(sb,bundle,remote+'/base-upload');state.status='uploaded';await save();
  }
  if(state.status==='uploaded'){
    const code=`import pathlib,hashlib,tarfile,subprocess,shutil
r=pathlib.Path(${JSON.stringify(remote)})
p=r/'base.tar.gz'
with p.open('wb') as f:
 for part in sorted((r/'base-upload').glob('part-*')): f.write(part.read_bytes())
assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==${JSON.stringify(bundleHash)}
with tarfile.open(p) as t: t.extractall(r,filter='data')
p.unlink();shutil.rmtree(r/'base-upload')
if not shutil.which('uv'): subprocess.run(['python3','-m','pip','install','--user','uv'],check=True)
uv=shutil.which('uv') or str(pathlib.Path.home()/'.local/bin/uv')
subprocess.run([uv,'python','install','3.12'],check=True)
print('Base inputs verified; no provider calls')`;
    const receipt=await dispatchOnce(sb,state,save,'setup',{cmd:'python3',args:['-c',code]});
    await writeFile(join(root,`preparation-${args.region}.log`),await(await sb.currentSession().getCommand(receipt.commandId)).output('both'));
    if(receipt.exitCode!==0)throw new Error('Base setup failed; see the log');
    receipt.collected=true;state.status='verified';await save();
  }
  await sb.update({networkPolicy:'deny-all'});state.status='snapshotting';await save();
  state.snapshotId=(await sb.snapshot()).snapshotId;state.status='ready';await save();
  console.log('Base snapshot ready: '+state.snapshotId);
}finally{if(!['stopped','stopping','snapshotting'].includes(sb.status))await sb.stop().catch(()=>{});}
