"""Browser integration with synthetic metrics in a temporary run directory."""
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]

FIXTURE=r'''
import json,os,time,sys
from pathlib import Path
run=Path(sys.argv[1]); state=Path(os.environ['FP_MONITOR_DIR'])
run.mkdir(parents=True,exist_ok=True)
def write(name,value):
 p=state/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(value));t.replace(p)
history=json.loads((run/'history.json').read_text()) if (run/'history.json').exists() else []
write('pipeline.json',{'stage':'src.train','state':'running','stage_index':1,'stage_count':1})
for epoch in range(len(history)+1,3):
 for batch in range(1,31):
  write('progress.json',{'phase':'training','epoch':epoch,'total_epochs':2,'batch':batch,'batches':30,'train_loss':1/epoch})
  print('Synthetic UI fixture: epoch',epoch,'batch',batch,flush=True);time.sleep(.07)
 history.append({'epoch':epoch,'train':{'loss':1/epoch},'val_loss':{'loss':1.2/epoch},'val_miou':.2*epoch})
 (run/'history.json').write_text(json.dumps(history));(run/'last.pt').write_text('UI fixture only')
 (run/'manifest.json').write_text(json.dumps({'purpose':'synthetic browser test'}))
 if (state/'pause.request').exists():
  write('progress.json',{'phase':'paused','epoch':epoch,'total_epochs':2});break
else: write('progress.json',{'phase':'completed','epoch':2,'total_epochs':2})
write('pipeline.json',{'stage':'Training process finished','state':'completed'})
'''

if '--server' in sys.argv:
    import uvicorn
    from web3.backend import Manager,create_app
    manager=Manager(os.environ['DASHBOARD_TEST_ROOT'])
    manager.hardware={'state':'ready','gpu_name':'Synthetic browser-test runtime','cuda_available':True,
                      'split_counts':{'train':4200,'val':400,'test':400},'free_disk_GiB':100}
    manager.command=lambda spec,run:[sys.executable,'-u','-c',FIXTURE,str(run)]
    uvicorn.run(create_app(manager),host='127.0.0.1',port=int(sys.argv[-1]),log_level='warning')
else:
    from playwright.sync_api import sync_playwright
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    out=ROOT/'results/training-dashboard'
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp,(out/'browser-server.log').open('w') as log:
        server=subprocess.Popen([sys.executable,'-m','scripts.test_training_dashboard','--server',str(port)],
                                cwd=ROOT,env={**os.environ,'DASHBOARD_TEST_ROOT':tmp},stdout=log,stderr=subprocess.STDOUT)
        url=f'http://127.0.0.1:{port}'
        try:
            for _ in range(100):
                try: urllib.request.urlopen(url+'/api/runs',timeout=1).close();break
                except OSError: time.sleep(.1)
            else: raise RuntimeError('Test server did not start')
            with sync_playwright() as playwright:
                browser=playwright.chromium.launch(executable_path=os.getenv('BROWSER_EXECUTABLE','/usr/bin/google-chrome'),headless=True)
                context=browser.new_context(viewport={'width':1480,'height':1100},accept_downloads=True)
                context.route('**/*',lambda route:route.continue_() if route.request.url.startswith(url) else route.abort())
                page=context.new_page();errors=[]
                page.on('pageerror',lambda error:errors.append(str(error)))
                page.goto(url)
                page.wait_for_function("document.getElementById('connection').textContent.includes('Connected')")
                page.locator('#name').fill('ui_fixture')
                page.locator('#epochs').fill('2')
                page.locator('#start').click()
                page.wait_for_function("!document.getElementById('pause').disabled")
                page.locator('#pause').click()
                page.wait_for_function("document.getElementById('status').textContent==='PAUSED'")
                assert page.locator('#miou').inner_text()=='20.00%'
                page.locator('#resume').click()
                page.wait_for_function("document.getElementById('status').textContent==='COMPLETED'")
                assert page.locator('#miou').inner_text()=='40.00%'
                assert page.locator('#loss-chart polyline').count()==2
                assert page.locator('#iou-chart circle').count()==2
                with page.expect_download() as download:
                    page.locator('#downloads a').filter(has_text='history.json').click()
                download.value.save_as(Path(tmp)/'downloaded.json')
                page.screenshot(path=str(out/'desktop-fixture.png'),full_page=True)
                page.set_viewport_size({'width':390,'height':844})
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
                page.screenshot(path=str(out/'mobile-fixture.png'),full_page=True)
                assert not errors,errors
                browser.close()
            print('PASS: start, polling, epoch pause, resume, charts, artifact download, mobile layout, offline assets. Synthetic metrics only.')
        finally:
            server.terminate();server.wait(timeout=10)
