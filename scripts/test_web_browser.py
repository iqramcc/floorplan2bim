"""Headless Chrome UI integration test with deterministic model outputs.

Exercises the real backend/vectorizer/IFC exporter; this is not an accuracy test.
Requires playwright and Chrome (BROWSER_EXECUTABLE may override its path).
"""
import io
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]

if '--server' in sys.argv:
    import torch
    import uvicorn
    from web2 import backend as b
    class FixtureModel(torch.nn.Module):
        def forward(self, x):
            _,_,h,w = x.shape
            bd = torch.zeros(1,4,h,w,device=x.device)
            room = torch.zeros(1,8,h,w,device=x.device)
            bd[:,0]=1
            room[:,2]=2
            room[:,1,:,w//2:]=3
            # Thin wall and long-enough jambs provide unambiguous host evidence.
            bd[:,1,:h//16]=4
            bd[:,2,:h//16,w//4:w//3]=5
            bd[:,3,:h//16,3*w//4:7*w//8]=5
            return bd,room
    def fixture_load():
        b.model=FixtureModel().eval()
        b._MODEL_INPUT_SIZE=64
        b._MODEL_EPOCH='fixture (UI test only)'
        b._MODEL_ERROR=None
    b._load_model=fixture_load
    uvicorn.run(b.app, host='127.0.0.1',port=int(sys.argv[-1]),log_level='warning')
else:
    from PIL import Image
    from playwright.sync_api import sync_playwright
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    out = ROOT/'results/web-qa'
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, (out/'server.log').open('w') as log:
        env={**os.environ,'FP_DEVICE':'cpu','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
        server=subprocess.Popen([sys.executable,'-m','scripts.test_web_browser','--server',str(port)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            url=f'http://127.0.0.1:{port}'
            for _ in range(100):
                try:
                    urllib.request.urlopen(url+'/status',timeout=1).close()
                    break
                except OSError:
                    if server.poll() is not None:
                        raise RuntimeError('Test server exited; see results/web-qa/server.log')
                    time.sleep(.1)
            else:
                raise RuntimeError('Test server timed out')
            with sync_playwright() as p:
                browser=p.chromium.launch(executable_path=os.getenv('BROWSER_EXECUTABLE','/usr/bin/google-chrome'),headless=True,
                                          args=['--enable-unsafe-swiftshader'])
                context=browser.new_context(viewport={'width':1440,'height':1000},accept_downloads=True)
                # Prove the editor and 3D preview work without public CDNs.
                context.route('**/*',lambda route: route.continue_() if route.request.url.startswith(url) or route.request.url.startswith('blob:') else route.abort())
                page=context.new_page()
                errors=[]
                page.on('pageerror',lambda error:errors.append(str(error)))
                page.goto(url)
                page.wait_for_function("document.getElementById('model-status').textContent.includes('Model ready')")
                assert not page.locator('#tog-sliding').is_checked()
                assert page.locator('#tog-repair').is_checked()
                page.locator('#tog-repair').uncheck()  # exercise explicit raw mode below
                image=Path(tmp)/'plan.png'
                Image.new('RGB',(480,320),'white').save(image)
                page.locator('#file-input').set_input_files(str(image))
                page.wait_for_function("document.getElementById('status-text').textContent.includes('room regions')")
                with page.expect_download() as downloaded:
                    page.locator('#btn-export-json').click()
                json_path=Path(tmp)/'scene.json'
                downloaded.value.save_as(json_path)
                import json
                payload=json.loads(json_path.read_text())
                assert payload['image_height']==320 and len(payload['rooms'])==2
                assert payload['walls'] and payload['doors'] and payload['windows']
                # Edit a polygon through the same selection/property panel the user uses.
                page.evaluate("fc.setActiveObject(S.rooms[0]._obj); fc.fire('selection:created', {selected:[S.rooms[0]._obj]});")
                assert not page.locator('#no-sel-msg').is_visible()
                page.locator('#p-label').fill('Kitchen')
                page.locator('#p-label').press('Tab')
                assert page.evaluate("S.rooms[0].label") == 'Kitchen'
                # Verify a vertex edit survives canonical JSON export.
                page.locator('#verts-list .vx').first.fill('242')
                page.locator('#verts-list .vx').first.press('Tab')
                assert page.evaluate("buildCanonicalExport().rooms[0].polygon[0][0]") == 242
                page.locator('#tog-repair').check()
                with page.expect_response(lambda r: r.url.endswith('/predict')):
                    page.locator('#btn-rerun').click()
                page.wait_for_function("S.elements.some(e=>e.type==='window' && String(e.repair_status).startsWith('aligned'))")
                page.evaluate("const w=S.elements.find(e=>e.type==='window'); fc.setActiveObject(w._obj); fc.fire('selection:created',{selected:[w._obj]});")
                assert page.locator('#window-levels').is_visible()
                page.locator('#p-sill').fill('0.6')
                page.locator('#p-sill').press('Tab')
                page.locator('#p-head').fill('2.4')
                page.locator('#p-head').press('Tab')
                assert page.evaluate("buildCanonicalExport().windows[0].sill_height_m") == .6
                assert page.evaluate("buildCanonicalExport().windows[0].head_height_m") == 2.4
                page.screenshot(path=str(out/'editor.png'),full_page=True)
                # The deterministic fixture has geometrically adjacent openings; export must succeed.
                page.on('dialog',lambda dialog:dialog.accept())
                with page.expect_download() as exported:
                    page.locator('#btn-export').click()
                ifc_path=Path(tmp)/'floorplan.ifc'
                exported.value.save_as(ifc_path)
                assert ifc_path.read_bytes().startswith(b'ISO-10303-21')
                import ifcopenshell
                model=ifcopenshell.open(ifc_path)
                assert model.by_type('IfcWindow'), 'Repaired fixture window must export'
                assert abs(model.by_type('IfcWindow')[0].OverallHeight-1.8)<1e-8
                with page.expect_popup() as popup:
                    page.locator('#btn-view-3d').click()
                viewer=popup.value
                viewer.on('pageerror',lambda error:errors.append(str(error)))
                viewer.wait_for_function("document.getElementById('ct-rooms').textContent === '2'")
                viewer.wait_for_function("document.getElementById('s-tri').textContent !== '0'")
                viewer.locator('#btn-top').click()
                viewer.locator('#btn-iso').click()
                viewer.screenshot(path=str(out/'viewer.png'),full_page=True)
                assert not errors, errors
                browser.close()
            print('BROWSER PASS: readiness, upload, native coordinates, selection, JSON, IFC, 3D preview, offline assets')
        finally:
            server.terminate()
            server.wait(timeout=15)
