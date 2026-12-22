// MAI-Transcribe batch in one Vercel iad1 sandbox: upload the frozen inputs, run each set in turn, export, download.
// Usage: node scripts/run_vercel_mai_batch.mjs <out dir> smoke|full [config/batch/<model>.json]
// Needs VERCEL_TOKEN, VERCEL_SANDBOX_SDK_DIR and AZURE_SPEECH_EASTUS_KEY. Rerunning resumes from the saved attempts.
import {readFile,open,mkdir,access} from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
import {join,resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const [out,mode]=[resolve(process.argv[2]??''),process.argv[3]];
const CONFIG=process.argv[4]??'config/batch/microsoft-mai-transcribe-2-5.json';
if(!process.argv[2]||!['smoke','full'].includes(mode))throw new Error('Use <out dir> smoke|full');
for(const name of ['VERCEL_TOKEN','VERCEL_SANDBOX_SDK_DIR','AZURE_SPEECH_EASTUS_KEY'])if(!process.env[name])throw new Error(name+' required');
const noise=['noise-phone-g711','noise-callcenter','noise-babble-5db','noise-tv-5db','noise-reverb'];
const steps=mode==='smoke'?[['smoke','smoke','automatic-v1']]
  :[['main','all','automatic-v1'],...noise.map(set=>[set,'turns',set])];
const REMOTE='/vercel/sandbox/mai-batch';

const cfg=JSON.parse(await readFile('config/vercel-models.json','utf8'));
const base=JSON.parse(await readFile(process.env.STT_VERCEL_BASE??'reports/vercel-models/preparation.json','utf8'));
const model=JSON.parse(await readFile(CONFIG,'utf8'));
const {Sandbox}=await import(pathToFileURL(join(process.env.VERCEL_SANDBOX_SDK_DIR,'dist/index.js')));

await mkdir(out,{recursive:true});
const lister=`
import json,subprocess,sys
from pathlib import Path
from stt_bench import mai_batch as m
files=set(subprocess.check_output(['git','ls-files','.'],text=True).splitlines())
files.add(sys.argv[2])
for _,scope,name in json.loads(sys.argv[1]):
    turns=m.TURNS.parent/name
    files|={i['audio'] for i in m.items(scope,None,turns)}
    if scope!='private': files.add(str(turns/'manifest.json'))
    if scope in ('public','all'): files.add(str(m.PUBLIC/'manifest.json'))
    if scope=='smoke': files.add(str(m.PUBLIC.parent/'smoke'/'manifest.json'))
    if scope in ('private','all'): files.add(str(m.PRIVATE_MANIFEST))
print('\\n'.join(sorted(files)))
`;
const files=execFileSync('.venv/bin/python',['-c',lister,JSON.stringify(steps),CONFIG],{encoding:'utf8',maxBuffer:2**24,env:{...process.env,PYTHONPATH:'src'}});
const bundle=join(out,'input.tar.gz');
execFileSync('tar',['-czf',bundle,'-T','-'],{input:files});

const auth={token:process.env.VERCEL_TOKEN,teamId:cfg.teamId,projectId:cfg.projectId};
const sb=await Sandbox.create({...auth,name:`vocera-mai-batch-${Date.now()}`,source:{type:'snapshot',snapshotId:base.snapshotId},
  region:'iad1',resources:{vcpus:2},timeout:18000000,ports:[],env:{},networkPolicy:{allow:cfg.setupDomains}});
async function run(label,cmd,env={}){
  const c=await sb.runCommand({cmd:'bash',args:['-c',cmd],cwd:REMOTE,env});
  console.log(`== ${label} exit ${c.exitCode}\n${(await c.output('both')).slice(-1500)}`);
  return c.exitCode;
}
try{
  await sb.runCommand({cmd:'mkdir',args:['-p',REMOTE]});
  const file=await open(bundle,'r'),size=(await file.stat()).size,part=4000000;let next=0;
  await Promise.all(Array.from({length:4},async()=>{while(next*part<size){
    const i=next++,buffer=Buffer.alloc(Math.min(part,size-i*part));await file.read(buffer,0,buffer.length,i*part);
    await sb.writeFiles([{path:`${REMOTE}/part-${String(i).padStart(6,'0')}`,content:buffer}]);}}));
  await file.close();
  if(await run('install','cat part-* > input.tar.gz && tar -xzf input.tar.gz && rm part-* input.tar.gz && UV=$(command -v uv || echo $HOME/.local/bin/uv) && $UV sync --locked --python 3.12 -q'))throw new Error('install failed');
  await sb.update({networkPolicy:{allow:[new URL(model.endpoint).hostname]}});
  const env={AZURE_SPEECH_EASTUS_KEY:process.env.AZURE_SPEECH_EASTUS_KEY,PYTHONPATH:'src'};
  for(const [name,scope,set] of steps){
    const journal=join(out,name,'attempts.jsonl');
    try{await access(journal);await sb.runCommand({cmd:'mkdir',args:['-p',`${REMOTE}/out/${name}`]});
      await sb.writeFiles([{path:`${REMOTE}/out/${name}/attempts.jsonl`,content:await readFile(journal)}]);}catch(e){if(e.code!=='ENOENT')throw e;}
    const status=await run(name,`.venv/bin/python -m stt_bench.mai_batch --scope ${scope} --turn-set ${set} --out out/${name} --config ${CONFIG} && .venv/bin/python -m stt_bench.mai_batch --export --out out/${name}`,env);
    // Collect whatever was written, so a stopped set resumes instead of paying again.
    await run('pack '+name,`tar -czf ${name}.tar.gz -C out ${name}`);
    await sb.downloadFile({path:`${REMOTE}/${name}.tar.gz`},{path:join(out,name+'.tar.gz')});
    execFileSync('tar',['-xzf',join(out,name+'.tar.gz'),'-C',out]);
    if(status)throw new Error(name+' failed');
  }
}finally{
  await sb.update({networkPolicy:'deny-all'}).catch(()=>{});
  await sb.stop();
  console.log('sandbox stopped');
}
