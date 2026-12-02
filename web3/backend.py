"""Small process supervisor. Training lives in subprocesses, outside the web server."""
from __future__ import annotations
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT=Path(__file__).resolve().parents[1]


def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default if default is not None else {}


def write_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value))
    temp.replace(path)


def process_identity(pid):
    try:
        # comm can contain spaces, so parse after the final closing parenthesis.
        parts=Path(f'/proc/{int(pid)}/stat').read_text().rsplit(')',1)[1].split()
        return None if parts[0]=='Z' else parts[19]
    except (OSError,ValueError,IndexError,TypeError):
        return None


class RunRequest(BaseModel):
    name: str=Field(pattern=r'^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$')
    action: Literal['train','prepare','resume']='train'
    batch_size: int=Field(default=4,ge=1,le=64)
    workers: int=Field(default=2,ge=0,le=32)
    epochs: int=Field(default=80,ge=1,le=10000)
    seed: int=Field(default=8964,ge=0,le=4294967295)
    install_deps: bool=False


class Manager:
    def __init__(self, root=None):
        self.root=Path(root or os.environ.get('FP_DASHBOARD_RUNS',ROOT/'checkpoints/web3')).resolve()
        self.state_root=self.root/'.dashboard'
        self.state_root.mkdir(parents=True,exist_ok=True)
        self.lock=threading.RLock()
        self.children={}
        self.editor=None
        self.hardware={'state':'checking'}

    def paths(self,name):
        if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}',name):
            raise HTTPException(400,'Invalid run name')
        run=self.root/name
        state=self.state_root/name
        if run.is_symlink() or state.is_symlink():
            raise HTTPException(400,'Symlink run paths are not supported')
        return run,state

    def names(self):
        return sorted(p.name for p in self.state_root.iterdir() if p.is_dir() and not p.is_symlink())

    def status(self,name,details=True):
        run,state=self.paths(name)
        meta=read_json(state/'control.json')
        if not meta:
            raise HTTPException(404,'Run not found')
        identity=process_identity(meta.get('pid'))
        alive=bool(identity and identity==meta.get('identity'))
        progress=read_json(state/'progress.json')
        pipeline=read_json(state/'pipeline.json')
        status='running' if alive else meta.get('status','interrupted')
        if not alive and status=='running':
            status=('stopped' if meta.get('stop_requested') else 'paused' if progress.get('phase')=='paused' else
                    'completed' if pipeline.get('state')=='completed' else 'interrupted')
        if alive and (state/'pause.request').exists():
            status='pausing'
        result={**meta,'name':name,'alive':alive,'status':status,'progress':progress,'pipeline':pipeline,
                'has_checkpoint':(run/'last.pt').is_file(),'has_best':(run/'best.pt').is_file(),
                'preview':(state/'preview.png').is_file(), 'run_dir':str(run)}
        if details:
            result['history']=read_json(run/'history.json',[])
            result['benchmark']=read_json(run.with_name(name+'.benchmark.json'))
            result['checkpoints']=[{'name':p.name,'size_mb':round(p.stat().st_size/1024**2,1)} for p in sorted(run.glob('*.pt'))]
        return result

    def command(self,spec,run):
        command=[sys.executable,'-u','-m','scripts.train_pipeline','--run',str(run)]
        if spec.action=='resume':
            return command+['--resume']
        command += ['--batch-size',str(spec.batch_size),'--workers',str(spec.workers),
                    '--epochs',str(spec.epochs),'--seed',str(spec.seed)]
        if spec.action=='prepare': command.append('--prepare-only')
        if spec.install_deps: command.append('--install-deps')
        return command

    def start(self,spec):
        with self.lock:
            if any(self.status(n,False)['alive'] for n in self.names()):
                raise HTTPException(409,'A job is already running. Pause or stop it first.')
            run,state=self.paths(spec.name)
            if spec.action=='resume' and not (run/'last.pt').is_file():
                raise HTTPException(409,'No last.pt checkpoint to resume. Start a new run.')
            if spec.action!='resume' and run.exists() and any(run.iterdir()):
                raise HTTPException(409,'Run directory contains artifacts. Resume it or choose a new name.')
            if spec.action=='resume':
                previous=read_json(state/'control.json').get('recipe',{})
                recipe=previous
            else:
                recipe=spec.model_dump()
            state.mkdir(parents=True,exist_ok=True)
            for name in ('pause.request','progress.json','pipeline.json'):
                (state/name).unlink(missing_ok=True)
            env={**os.environ,'PYTHONUNBUFFERED':'1','FP_MONITOR_DIR':str(state)}
            env.setdefault('OMP_NUM_THREADS','2')
            env.setdefault('MKL_NUM_THREADS','2')
            command=self.command(spec,run)
            with (state/'console.log').open('a') as log:
                log.write('\n--- '+time.strftime('%Y-%m-%d %H:%M:%S')+' '+spec.action+' ---\n')
                log.flush()
                child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            meta={'pid':child.pid,'identity':process_identity(child.pid),'status':'running',
                  'started_at':time.time(),'action':spec.action,'recipe':recipe,'command':command}
            write_json(state/'control.json',meta)
            self.children[spec.name]=child
            threading.Thread(target=self.watch,args=(spec.name,child),daemon=True).start()
            return self.status(spec.name)

    def watch(self,name,child):
        code=child.wait()
        with self.lock:
            _,state=self.paths(name)
            meta=read_json(state/'control.json')
            if meta.get('pid')!=child.pid: return
            phase=read_json(state/'progress.json').get('phase')
            status='paused' if code==0 and phase=='paused' else 'completed' if code==0 else 'stopped' if meta.get('stop_requested') else 'failed'
            write_json(state/'control.json',{**meta,'status':status,'exit_code':code,'ended_at':time.time()})

    def control(self,name,action):
        with self.lock:
            current=self.status(name)
            if not current['alive']: raise HTTPException(409,'This job is not running')
            _,state=self.paths(name)
            if action=='pause':
                if current['pipeline'].get('stage') not in ('src.train','src.train --resume'):
                    raise HTTPException(409,'Pause is available during training. Use Stop now during preparation.')
                (state/'pause.request').touch()
            else:
                meta=read_json(state/'control.json')
                write_json(state/'control.json',{**meta,'stop_requested':True})
                try: os.killpg(current['pid'],signal.SIGTERM)
                except ProcessLookupError: pass
            return self.status(name)

    def log(self,name):
        _,state=self.paths(name)
        self.status(name,False)
        try:
            with (state/'console.log').open('rb') as handle:
                handle.seek(0,2)
                handle.seek(max(0,handle.tell()-40000))
                return handle.read().decode('utf-8',errors='replace').replace('\r','\n')
        except FileNotFoundError: return ''

    def probe(self):
        env={**os.environ,'FP_CACHE_DIR':os.environ.get('FP_CACHE_DIR',str(ROOT/'cache/coarse11-v2'))}
        try:
            proc=subprocess.run([sys.executable,'-m','src.doctor'],cwd=ROOT,env=env,capture_output=True,text=True,timeout=60)
            info=json.loads(proc.stdout) if proc.returncode==0 else {'error':proc.stderr[-2000:] or proc.stdout[-2000:]}
            cache=read_json(Path(env['FP_CACHE_DIR'])/'manifest.json')
            self.hardware={**info,'state':'ready' if proc.returncode==0 else 'error','cache_counts':{s:cache.get(s+'_count') for s in ('train','val','test')},
                           'cache_note':'Presence only; the launcher validates the cache contract before training.'}
        except Exception as exc:
            self.hardware={'state':'error','error':str(exc)}

    def open_editor(self,name):
        run,state=self.paths(name)
        if not (run/'best.pt').is_file(): raise HTTPException(409,'No best.pt checkpoint yet')
        with self.lock:
            if self.editor and self.editor.poll() is None:
                self.editor.terminate()
                self.editor.wait(timeout=15)
            with socket.socket() as sock:
                try: sock.bind(('127.0.0.1',8001))
                except OSError: raise HTTPException(409,'Port 8001 is occupied. Close the existing editor first.')
            env={**os.environ,'FP_DEVICE':'cpu','FP_CHECKPOINT':str(run/'best.pt'),
                 'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
            with (state/'editor.log').open('w') as log:
                self.editor=subprocess.Popen([sys.executable,'-u','web2/run.py','--checkpoint',str(run/'best.pt')],cwd=ROOT,env=env,
                                             stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            for _ in range(100):
                if self.editor.poll() is not None:
                    raise HTTPException(500,'Editor failed to start. See '+str(state/'editor.log'))
                try:
                    with urllib.request.urlopen('http://127.0.0.1:8001/status',timeout=1) as response:
                        status=json.load(response)
                    if not status.get('model_loaded'):
                        raise HTTPException(500,'Editor could not load the checkpoint: '+str(status))
                    return {'url':'http://127.0.0.1:8001','message':'Editor ready on CPU'}
                except OSError: time.sleep(.2)
            raise HTTPException(504,'Editor is still loading. Check http://127.0.0.1:8001 and '+str(state/'editor.log'))


def create_app(manager=None):
    manager=manager or Manager()
    app=FastAPI(title='RasterToBIM Training Studio')
    app.state.manager=manager
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost','testserver'])

    @app.middleware('http')
    async def local_controls(request:Request,call_next):
        if request.method=='POST':
            origin=request.headers.get('origin')
            if origin and origin!=str(request.base_url).rstrip('/'):
                return JSONResponse({'detail':'Cross-origin control requests are rejected'},status_code=403)
            if 'application/json' not in request.headers.get('content-type',''):
                return JSONResponse({'detail':'JSON request required'},status_code=415)
        return await call_next(request)

    @app.get('/api/system')
    def system():
        cache=read_json(Path(os.environ.get('FP_CACHE_DIR',ROOT/'cache/coarse11-v2'))/'manifest.json')
        return {**manager.hardware,'cache_counts':{s:cache.get(s+'_count') for s in ('train','val','test')}}

    @app.get('/api/runs')
    def runs(): return [manager.status(n,False) for n in manager.names()]

    @app.post('/api/runs')
    def start(spec:RunRequest): return manager.start(spec)

    @app.get('/api/runs/{name}')
    def status(name:str): return manager.status(name)

    @app.get('/api/runs/{name}/log')
    def log(name:str): return {'text':manager.log(name)}

    @app.post('/api/runs/{name}/{action}')
    def control(name:str,action:Literal['pause','stop','editor']):
        return manager.open_editor(name) if action=='editor' else manager.control(name,action)

    @app.get('/api/runs/{name}/preview')
    def preview(name:str):
        _,state=manager.paths(name)
        path=state/'preview.png'
        if not path.is_file(): raise HTTPException(404,'Preview available after validation begins')
        return FileResponse(path,headers={'Cache-Control':'no-store'})

    @app.get('/api/runs/{name}/artifact/{filename}')
    def artifact(name:str,filename:str):
        run,state=manager.paths(name)
        allowed={'history.json':run/'history.json','manifest.json':run/'manifest.json','console.log':state/'console.log'}
        if filename not in allowed or not allowed[filename].is_file(): raise HTTPException(404,'Artifact not available')
        return FileResponse(allowed[filename],filename=filename)

    @app.get('/')
    def index(): return FileResponse(Path(__file__).parent/'frontend/index.html')

    app.mount('/static',StaticFiles(directory=Path(__file__).parent/'frontend'),name='static')
    return app
