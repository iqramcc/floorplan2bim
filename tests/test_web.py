import base64
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from PIL import Image
from fastapi.testclient import TestClient
from web2 import backend as b


def png_bytes():
    out = io.BytesIO()
    Image.new('RGB',(96,64),'white').save(out, format='PNG')
    return out.getvalue()


class FakeModel(torch.nn.Module):
    """Known geometry for plumbing tests; never an accuracy benchmark."""
    def forward(self, x):
        _,_,h,w = x.shape
        bd = torch.zeros(1,4,h,w,device=x.device)
        room = torch.zeros(1,8,h,w,device=x.device)
        bd[:,0] = 1
        room[:,2] = 2
        bd[:,1,:max(1,h//8)] = 3
        return bd,room


class WebAPI(unittest.TestCase):
    def setUp(self):
        self.load_patch = patch.object(b, '_load_model')
        self.load_patch.start()
        self.client = TestClient(b.app)
        self.client.__enter__()
        self.model_patch = patch.object(b,'model',FakeModel().eval())
        self.model_patch.start()
        self.size_patch = patch.object(b,'_MODEL_INPUT_SIZE',64)
        self.size_patch.start()
        b._LATEST_IFC = None

    def tearDown(self):
        self.client.__exit__(None,None,None)
        self.size_patch.stop()
        self.model_patch.stop()
        self.load_patch.stop()

    def test_pages_and_local_dependencies(self):
        for path in ('/','/viewer','/status','/static/vendor/fabric.min.js','/static/vendor/three.module.js'):
            self.assertEqual(self.client.get(path).status_code,200,path)
        self.assertEqual(self.client.get('/latest.ifc').status_code,404)

    def test_predict_whole_image_and_invalid_inputs(self):
        response = self.client.post('/predict', files={'image':('plan.png',png_bytes(),'image/png')})
        self.assertEqual(response.status_code,200,response.text)
        data = response.json()
        self.assertEqual(data['orig_size'],[96,64])
        self.assertEqual(data['inference']['mode'],'whole_image')
        self.assertFalse(data['inference']['repair'])
        heat = Image.open(io.BytesIO(base64.b64decode(data['heatmap_b64'])))
        self.assertEqual(heat.size,(96,64))
        self.assertTrue(data['rooms'])
        self.assertTrue(data['elements'])
        for e in data['rooms']+data['elements']:
            self.assertTrue(all(0<=x<96 and 0<=y<64 for x,y in e['vertices']))
        self.assertEqual(self.client.post('/predict', files={'image':('bad.png',b'bad','image/png')}).status_code,400)
        self.assertEqual(self.client.post('/predict', files={'image':('plan.png',png_bytes(),'image/png')},data={'stride':0}).status_code,422)
        with patch.object(b,'model',None):
            self.assertEqual(self.client.post('/predict',files={'image':('p.png',png_bytes(),'image/png')}).status_code,503)

    def test_repair_pathway_and_default_editor_controls(self):
        html = self.client.get('/').text
        self.assertIn('id="tog-repair" checked', html)
        self.assertIn('id="btn-rerun"', html)
        self.assertIn('id="pipeline-status"', html)
        result = self.client.post('/predict', files={'image':('plan.png',png_bytes(),'image/png')},
                                  data={'repair':'true'})
        self.assertEqual(result.status_code, 200)
        info = result.json()['inference']
        scene = result.json()['scene']
        self.assertEqual(scene['schema_version'], '1.0')
        wall_ids = {e['id'] for e in scene['walls']}
        for opening in scene['doors'] + scene['windows']:
            self.assertTrue(set(opening['host_wall_ids']) <= wall_ids)
        self.assertTrue(all('scene_id' in e for e in result.json()['elements']))
        self.assertTrue(info['repair'])
        self.assertEqual(info['pipeline_version'], 'geometry-v11')
        self.assertGreater(info['geometry']['wall_runs'], 0)

    def test_ifc_export_validation_and_owner_restore(self):
        import ifcopenshell
        import ifcopenshell.api.owner.settings as settings
        import ifcopenshell.validate
        rect = lambda x,y,w,h: [[x,y],[x+w,y],[x+w,y+h],[x,y+h]]
        payload = {'image_height':100, 'rooms':[{'type':'Bedroom','polygon':rect(0,10,100,90)}],
                   'walls':[{'type':'Internal','polygon':rect(0,0,100,10)}],
                   'doors':[{'polygon':rect(20,0,20,10)}], 'windows':[]}
        old_user, old_app = settings.get_user,settings.get_application
        response = self.client.post('/export-ifc',json=payload)
        self.assertEqual(response.status_code,200,response.text)
        self.assertTrue(response.content.startswith(b'ISO-10303-21'))
        self.assertEqual(self.client.get('/latest.ifc').content,response.content)
        self.assertIs(settings.get_user,old_user)
        self.assertIs(settings.get_application,old_app)
        model=ifcopenshell.file.from_string(response.text)
        logger=ifcopenshell.validate.json_logger()
        ifcopenshell.validate.validate(model,logger,express_rules=True)
        self.assertEqual(logger.statements,[])
        for bad in ({}, {'image_height':100,'rooms':[{'type':'Bedroom','polygon':[[0,0],[1,1],[2,2]]}]},
                    {'image_height':100,'rooms':[{'type':'Unknown','polygon':rect(0,0,10,10)}]}):
            self.assertEqual(self.client.post('/export-ifc',json=bad).status_code,400)

    def test_edited_opening_revalidation_reaches_export(self):
        rect = lambda x,y,w,h: [[x,y],[x+w,y],[x+w,y+h],[x,y+h]]
        payload = {'image_height':100, 'walls':[
            {'type':'Wall','polygon':rect(0,40,40,10)},
            {'type':'Wall','polygon':rect(60,40,40,10)}],
            'doors':[{'polygon':rect(40,40,20,10), 'repair_status':'manually_edited',
                      'needs_review':True}], 'rooms':[], 'windows':[]}
        response = self.client.post('/export-ifc', json=payload)
        self.assertEqual(response.status_code,200,response.text)
        import ifcopenshell
        model = ifcopenshell.file.from_string(response.text)
        self.assertEqual(len(model.by_type('IfcDoor')),1)

    def test_dataset_picker_lists_previews_and_runs_a_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = root/'high_quality'/'123'
            plan.mkdir(parents=True)
            (plan/'F1_scaled.png').write_bytes(png_bytes())
            (root/'val.txt').write_text('/high_quality/123/\n/high_quality/999/\n')
            with patch.object(b.cfg, 'CUBICASA_ROOT', root):
                response = self.client.get('/dataset/images')
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()['images'], [{'id':'high_quality/123','label':'high_quality/123'}])
                image = self.client.get('/dataset/image', params={'id':'high_quality/123'})
                self.assertEqual(image.status_code, 200)
                self.assertEqual(image.headers['content-type'], 'image/png')
                result = self.client.post('/predict', files={'image':('selected.png',image.content,'image/png')},
                                          data={'repair':'true'})
                self.assertEqual(result.status_code, 200)
                self.assertTrue(result.json()['inference']['repair'])

    def test_dataset_picker_rejects_paths_and_reports_missing_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'dataset'
            root.mkdir()
            (root/'val.txt').write_text('/high_quality/123/\n')
            # Even a split-listed image cannot resolve outside the dataset root.
            (root/'high_quality').mkdir()
            (root/'high_quality'/'123').symlink_to(Path(tmp), target_is_directory=True)
            (Path(tmp)/'F1_scaled.png').write_bytes(png_bytes())
            with patch.object(b.cfg, 'CUBICASA_ROOT', root):
                self.assertEqual(self.client.get('/dataset/images').json()['images'], [])
                for plan in ('../F1_scaled.png', '/etc/passwd', 'high_quality/123'):
                    self.assertEqual(self.client.get('/dataset/image', params={'id':plan}).status_code, 404)
                self.assertEqual(self.client.get('/dataset/images?split=other').status_code, 400)
                self.assertEqual(self.client.get('/dataset/images?split=train').status_code, 503)

    def test_loader_errors_are_visible(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(b,'CKPT_PATH',Path(temp)/'missing.pt'):
            # Bypass setUp's mock to invoke the original loader.
            self.load_patch.stop()
            b._load_model()
            self.assertFalse(self.client.get('/status').json()['model_loaded'])
            self.assertIn('No trained checkpoint',self.client.get('/status').json()['model_error'])
            self.load_patch.start()


if __name__ == '__main__':
    unittest.main()
