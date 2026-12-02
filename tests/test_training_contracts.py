import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image

from src import config, train, provenance
from src.build_lmdb import _write_lmdb
from src.svg_to_mask import fuse_to_room_and_boundary
from src.dataset import LmdbFloorplanDataset


class TrainingContracts(unittest.TestCase):
    def test_fused_target_roundtrip(self):
        mask = np.arange(11, dtype=np.uint8)[None, :]
        room, boundary = fuse_to_room_and_boundary(mask)
        actual = train._fuse_target(torch.tensor(room), torch.tensor(boundary))
        np.testing.assert_array_equal(actual.numpy(), mask)

    def test_rotation_preserves_non_square_canvas(self):
        mask = Image.fromarray(np.arange(24, dtype=np.uint8).reshape(4, 6))
        ds = object.__new__(LmdbFloorplanDataset)
        with patch('torch.rand', return_value=torch.tensor([1.])), patch('torch.randint', return_value=torch.tensor([1])):
            image, rotated = ds._augment_joint(mask.convert('RGB'), mask)
        self.assertEqual(rotated.size, (4, 6))
        np.testing.assert_array_equal(np.sort(np.asarray(rotated).ravel()), np.arange(24))

    def test_unknown_taxonomy_rejected(self):
        from collections import Counter
        from src.audit_labels import report
        with redirect_stdout(io.StringIO()):
            self.assertEqual(report(Counter({'Bedroom': 1000, 'NewRoom': 1}), Counter()), 1)
            self.assertEqual(report(Counter(), Counter()), 1)

    def test_all_amp_updates_skipped_fails_epoch(self):
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3,12,1)
            def forward(self,x):
                y=self.conv(x)
                return y[:,:4],y[:,4:]
        class OverflowScaler:
            value=1024
            def get_scale(self): return self.value
            def scale(self,loss): return loss
            def unscale_(self,opt): pass
            def step(self,opt): pass
            def update(self): self.value /= 2
        model=Net()
        loader=[(torch.zeros(2,3,8,8),torch.zeros(2,8,8,dtype=torch.long),
                 torch.zeros(2,8,8,dtype=torch.long),['a','b'])]
        with patch.object(train,'DEVICE',torch.device('cpu')), patch.object(train,'amp_enabled',return_value=False):
            with self.assertRaisesRegex(FloatingPointError,'No optimizer updates'):
                train.train_one_epoch(model,loader,torch.optim.AdamW(model.parameters()),OverflowScaler(),epoch=0)

    def test_whole_image_vectorize_option(self):
        from src.infer import predict_one
        class ConstantModel(torch.nn.Module):
            def forward(self, x):
                boundary = torch.zeros(1,4,16,16)
                rooms = torch.zeros(1,8,16,16)
                boundary[:,0] = 1
                rooms[:,1] = 1
                return boundary, rooms
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new('RGB', (32,24), 'white').save(root/'input.png')
            with patch('src.infer._preprocess', return_value=torch.zeros(1,3,16,16)):
                predict_one(ConstantModel(), root/'input.png', root/'out', vectorize=True, min_area=0)
            result = json.loads((root/'out/input.geojson').read_text())
            self.assertEqual(len(result['features']), 1)
            self.assertEqual(result['features'][0]['properties']['class_id'], 1)

    def test_schema_export_with_openings(self):
        import ifcopenshell
        import ifcopenshell.validate
        from ifc import BIMPipeline
        rect = lambda x,y,w,h: [[x,y],[x+w,y],[x+w,y+h],[x,y+h]]
        data = {'image_height': 200, 'walls': [{'type': 'Internal', 'polygon': rect(0,0,200,10)}],
                'rooms': [{'type': 'Outdoor', 'polygon': rect(10,10,180,100)}],
                'doors': [{'polygon': rect(20,0,20,10)}],
                'windows': [{'polygon': rect(100,0,20,10)}]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'input.json').write_text(json.dumps(data))
            with redirect_stdout(io.StringIO()):
                BIMPipeline().run(root/'input.json', str(root/'output.ifc'))
            model = ifcopenshell.open(str(root/'output.ifc'))
            logger = ifcopenshell.validate.json_logger()
            ifcopenshell.validate.validate(model, logger, express_rules=True)
            self.assertEqual(logger.statements, [])
            self.assertEqual(len(model.by_type('IfcRelFillsElement')), 2)
            self.assertEqual(model.by_type('IfcSpace')[0].InteriorOrExteriorSpace, 'EXTERNAL')

    def test_resume_matches_uninterrupted_training(self):
        """Exercise real loaders/loss/optimizer/checkpoints with a small network.

        Compare interruption at an epoch boundary against the uninterrupted run.
        Real HRNet forward/backward is a separate smoke check.
        """
        class TinyNet(torch.nn.Module):
            def __init__(self, pretrained=True):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 12, 1)
            def forward(self, x):
                y = self.conv(x)
                return y[:, :4], y[:, 4:]
        from contextlib import ExitStack
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            for module, name, value in (
                (config, 'DATASET', 'legacy'), (config, 'CACHE_DIR', root),
                (config, 'MANIFEST_PATH', root/'manifest.json'),
                (train, 'TRAIN_LMDB', root/'train.lmdb'), (train, 'VAL_LMDB', root/'val.lmdb'),
                (train, 'DEVICE', torch.device('cpu')), (train, 'BATCH_SIZE', 2),
                (train, 'NUM_WORKERS', 0), (train, 'EPOCHS', 2), (train, 'CKPT_EVERY', 1),
                (train, 'FloorplanNet', TinyNet),
            ):
                stack.enter_context(patch.object(module, name, value))
            stack.enter_context(patch('src.dataset.INPUT_SIZE', 16))
            contract = provenance.data_contract()
            png, svg = root/'plan.png', root/'plan.svg'
            Image.new('RGB', (20,10), 'white').save(png)
            svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="20" height="10"><g class="Space Bedroom"><polygon points="0,0 10,0 10,10 0,10"/></g></svg>')
            manifest = {'contract': contract, 'purpose': 'synthetic unittest'}
            for split in ('train','val'):
                entries = _write_lmdb(root/f'{split}.lmdb', [(f'{split}{i}',png,svg) for i in range(2)], contract)
                manifest[split] = entries
                manifest[f'{split}_count'] = len(entries)
            config.MANIFEST_PATH.write_text(json.dumps(manifest))
            provenance.validate_cache()
            with patch.object(train, 'CKPT_DIR', root/'continuous'), redirect_stdout(io.StringIO()):
                train.main(Namespace(resume=False))
            original_train = train.train_one_epoch
            def interrupt(*args, **kwargs):
                if kwargs['epoch'] == 1:
                    raise InterruptedError('simulated shutdown')
                return original_train(*args, **kwargs)
            with patch.object(train, 'CKPT_DIR', root/'resumed'), redirect_stdout(io.StringIO()):
                with patch.object(train, 'train_one_epoch', interrupt), self.assertRaises(InterruptedError):
                    train.main(Namespace(resume=False))
                train.main(Namespace(resume=True))
                with self.assertRaises(SystemExit):
                    train.main(Namespace(resume=False))
            left = torch.load(root/'continuous/last.pt', weights_only=True)
            right = torch.load(root/'resumed/last.pt', weights_only=True)
            for key in left['model']:
                self.assertTrue(torch.equal(left['model'][key], right['model'][key]), key)
            self.assertEqual(left['history'], right['history'])
            # A dashboard pause saves a complete epoch, then resumes identically.
            monitor_dir=root/'monitor'
            monitor_dir.mkdir()
            (monitor_dir/'pause.request').touch()
            with patch.dict('os.environ',{'FP_MONITOR_DIR':str(monitor_dir)}), patch.object(train,'CKPT_DIR',root/'paused'), redirect_stdout(io.StringIO()):
                train.main(Namespace(resume=False))
                self.assertEqual(json.loads((monitor_dir/'progress.json').read_text())['phase'],'paused')
                self.assertEqual(len(json.loads((root/'paused/history.json').read_text())),1)
                self.assertTrue((monitor_dir/'preview.png').is_file())
                (monitor_dir/'pause.request').unlink()
                train.main(Namespace(resume=True))
            paused=torch.load(root/'paused/last.pt',weights_only=True)
            for key in left['model']:
                self.assertTrue(torch.equal(left['model'][key],paused['model'][key]),key)
            self.assertEqual(left['history'],paused['history'])
            self.assertTrue((root/'resumed/epoch_002.pt').is_file())
            manifest['contract']['taxonomy'] = 'stale'
            config.MANIFEST_PATH.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(RuntimeError, 'Stale'):
                provenance.validate_cache()


if __name__ == '__main__':
    unittest.main()
