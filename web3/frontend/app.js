'use strict';
const $=id=>document.getElementById(id);
let selected='',current=null,busy=false,lastPreview='',history=[];
async function api(url,method='GET',data={}){
 const res=await fetch(url,method==='GET'?{}:{method,headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
 const value=await res.json();
 if(!res.ok) throw new Error(typeof value.detail==='string'?value.detail:JSON.stringify(value.detail));
 return value;
}
function message(text){$('message').textContent=text;$('message').hidden=!text;}
const number=(v,d=4)=>Number.isFinite(v)?v.toFixed(d):'—';
const percent=v=>Number.isFinite(v)?(v*100).toFixed(2)+'%':'—';
function stageLabel(stage){
 if(!stage)return 'Starting process…';
 if(stage.startsWith('scripts.download_cubicasa'))return 'Verify dataset and official splits';
 if(stage.startsWith('src.build_lmdb'))return 'Audit labels and prepare the dataset cache';
 if(stage.startsWith('src.download_model'))return 'Prepare pretrained backbone weights';
 if(stage.includes('--check svg'))return 'Check annotation alignment preview';
 if(stage.includes('--check shapes'))return 'Check model output shapes';
 if(stage.includes('--check overfit'))return 'Run the single-batch learning check';
 if(stage.startsWith('src.benchmark'))return 'Benchmark training throughput and memory';
 if(stage.startsWith('src.doctor'))return 'Verify environment and data readiness';
 return stage;
}
function chart(id,series,percentage=false){
 const svg=$(id),W=440,H=220,left=48,right=12,top=14,bottom=34;
 const values=series.flatMap(s=>s.points.map(p=>p[1])).filter(Number.isFinite);
 if(!values.length){svg.innerHTML='<text x="220" y="105" text-anchor="middle" fill="#93a0ac">Waiting for a completed epoch</text>';return;}
 const maxX=Math.max(1,...series.flatMap(s=>s.points.map(p=>p[0])));
 const maxY=percentage?1:Math.max(.01,...values)*1.1;
 const x=v=>left+(v-1)/Math.max(1,maxX-1)*(W-left-right),y=v=>H-bottom-v/maxY*(H-top-bottom);
 let parts=[];
 for(let i=0;i<=4;i++){let v=maxY*i/4;parts.push(`<line x1="${left}" x2="${W-right}" y1="${y(v)}" y2="${y(v)}" stroke="#edf0f4"/><text x="${left-8}" y="${y(v)+3}" text-anchor="end" fill="#8896a2">${percentage?Math.round(v*100)+'%':v.toFixed(2)}</text>`);}
 parts.push(`<text x="${left}" y="${H-13}" fill="#8896a2">1</text><text x="${W-right}" y="${H-13}" text-anchor="end" fill="#8896a2">${maxX}</text><text x="220" y="${H-3}" text-anchor="middle" fill="#8896a2">Epoch</text>`);
 for(const s of series){const points=s.points.filter(p=>Number.isFinite(p[1]));parts.push(`<polyline fill="none" stroke="${s.color}" stroke-width="2.3" points="${points.map(p=>`${x(p[0])},${y(p[1])}`).join(' ')}"/>`);for(const p of points)parts.push(`<circle cx="${x(p[0])}" cy="${y(p[1])}" r="2.6" fill="${s.color}"><title>Epoch ${p[0]}: ${percentage?percent(p[1]):number(p[1])}</title></circle>`);}
 svg.innerHTML=parts.join('');
}
function render(run){
 current=run;history=run.history||[];
 const p=run.progress||{},pipe=run.pipeline||{},last=history.at(-1);
 $('run-title').textContent=run.name;$('status').textContent=run.status.toUpperCase();$('status').className='status '+run.status;
 $('stage').textContent=run.status==='failed'?(pipe.error||'Process failed. See the console below.'):(p.phase&&pipe.stage?.startsWith('src.train')?p.phase.replaceAll('_',' '):stageLabel(pipe.stage));
 $('batch-progress').textContent=p.batches&&run.alive?`${p.batch||0} / ${p.batches} batches`:pipe.stage_index&&run.alive?`Stage ${pipe.stage_index} / ${pipe.stage_count}`:'';
 $('progress').value=run.status==='completed'?100:p.batches?100*(p.batch||0)/p.batches:pipe.stage_count?100*(pipe.stage_index||0)/pipe.stage_count:0;
 $('epoch').textContent=p.epoch?`${p.epoch} / ${p.total_epochs}`:last?`${last.epoch}`:'—';
 $('loss').textContent=number(p.train_loss??last?.train?.loss);
 $('miou').textContent=percent(history.length?Math.max(...history.map(h=>h.val_miou)):p.best_miou);
 $('memory').textContent=Number.isFinite(p.gpu_allocated_gib)?number(p.gpu_allocated_gib,2)+' GiB':'—';
 $('pause').disabled=!run.alive||!pipe.stage?.startsWith('src.train')||run.status==='pausing';
 $('stop').disabled=!run.alive;$('resume').disabled=run.alive||!run.has_checkpoint||p.phase==='completed';$('editor').disabled=!run.has_best;
 $('run-note').textContent=run.status==='pausing'?'Pause requested. The current epoch and validation will finish before saving a resumable checkpoint.':run.status==='stopped'?'Stopped immediately. Resume replays work since the last completed epoch.':'Checkpoints are saved after validation. Stopping now loses the unfinished epoch.';
 $('checkpoint-status').textContent=run.checkpoints?.length?'Saved: '+run.checkpoints.map(c=>`${c.name} (${c.size_mb} MiB)`).join(' · '):'No saved checkpoints yet.';
 chart('loss-chart',[{color:'#3678df',points:history.map(h=>[h.epoch,h.train.loss])},{color:'#278c76',points:history.map(h=>[h.epoch,h.val_loss.loss])}]);
 chart('iou-chart',[{color:'#3678df',points:history.map(h=>[h.epoch,h.val_miou])}],true);
 if(run.preview){const key=run.name+':'+p.preview_at;if(key!==lastPreview){$('preview').src=`/api/runs/${encodeURIComponent(run.name)}/preview?t=${p.preview_at||Date.now()}`;lastPreview=key;}$('preview').hidden=false;$('preview-empty').hidden=true;$('preview-label').textContent=p.preview_sample||'Validation sample';}
 else{$('preview').hidden=true;$('preview-empty').hidden=false;$('preview-label').textContent='Available during the first validation pass';}
 $('downloads').replaceChildren();
 for(const file of ['history.json','manifest.json','console.log']){if(file!=='console.log'&&!run.has_checkpoint)continue;const a=document.createElement('a');a.href=`/api/runs/${encodeURIComponent(run.name)}/artifact/${file}`;a.textContent='↓ '+file;a.download=file;$('downloads').append(a);}
}
async function refresh(){
 try{
 const [runs,system]=await Promise.all([api('/api/runs'),api('/api/system')]);
 $('connection').textContent='● Connected · updates every 2s';
 $('device').textContent=system.gpu_name|| (system.cuda_available?'CUDA available':system.state==='checking'?'Checking runtime…':'CUDA unavailable');
 $('splits').textContent=system.split_counts?`${system.split_counts.train} / ${system.split_counts.val} / ${system.split_counts.test}`:'Not verified';
 const c=system.cache_counts;$('cache').textContent=c?.train?`${c.train} train · ${c.val} val · ${c.test} test`:'Needs preparation';
 $('disk').textContent=system.free_disk_GiB?system.free_disk_GiB+' GiB':'—';
 if(system.error)$('device').title=system.error;
 const active=runs.find(r=>r.alive);$('start').disabled=!!active||busy;$('prepare').disabled=!!active||busy;
 if(!selected&&runs.length)selected=active?.name||runs.at(-1).name;
 const selector=$('runs');const old=selector.value;selector.replaceChildren();
 if(!runs.length)selector.add(new Option('No runs yet',''));
 runs.forEach(r=>selector.add(new Option(`${r.name} · ${r.status}`,r.name)));selector.value=selected||old;
 if(selected){const [run,log]=await Promise.all([api('/api/runs/'+encodeURIComponent(selected)),api('/api/runs/'+encodeURIComponent(selected)+'/log')]);render(run);$('console').textContent=log.text||'Process starting…';if($('autoscroll').checked)$('console').scrollTop=$('console').scrollHeight;}
 }catch(e){$('connection').textContent='Disconnected · retrying';message(e.message);}
}
async function action(work){if(busy)return;busy=true;message('');try{await work();}catch(e){message(e.message);}finally{busy=false;await refresh();}}
async function start(kind){if(!$('run-form').reportValidity())return;await action(async()=>{const result=await api('/api/runs','POST',{name:$('name').value,action:kind,epochs:Number($('epochs').value),batch_size:Number($('batch').value),workers:Number($('workers').value),seed:Number($('seed').value),install_deps:$('install').checked});selected=result.name;});}
$('run-form').addEventListener('submit',e=>{e.preventDefault();start('train');});$('prepare').onclick=()=>start('prepare');
$('runs').onchange=()=>{selected=$('runs').value;lastPreview='';refresh();};
$('resume').onclick=()=>action(async()=>{await api('/api/runs','POST',{name:selected,action:'resume'});});
$('pause').onclick=()=>action(()=>api(`/api/runs/${encodeURIComponent(selected)}/pause`,'POST'));
$('stop').onclick=()=>{if(confirm('Stop immediately? Work since the last completed epoch will be lost.'))action(()=>api(`/api/runs/${encodeURIComponent(selected)}/stop`,'POST'));};
$('editor').onclick=()=>{const tab=window.open('about:blank','_blank');if(tab)tab.document.body.textContent='Loading the selected checkpoint in the editor…';action(async()=>{try{const result=await api(`/api/runs/${encodeURIComponent(selected)}/editor`,'POST');if(tab)tab.location.href=result.url;else message('Editor ready: '+result.url);}catch(e){if(tab)tab.close();throw e;}});};
chart('loss-chart',[]);chart('iou-chart',[]);
(async function poll(){await refresh();setTimeout(poll,2000);})();
