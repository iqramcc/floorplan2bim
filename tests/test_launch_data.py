import hashlib
import http.server
import json
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from scripts.download_cubicasa import download, extract, validate_layout
from scripts.train_pipeline import parse_args, configure, commands


class DataPreparation(unittest.TestCase):
    def test_resume_and_checksum(self):
        content = b'floorplan-data' * 123
        ranges = []
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                value = self.headers.get('Range')
                ranges.append(value)
                start = int(value.split('=')[1].split('-')[0]) if value else 0
                self.send_response(206 if value else 200)
                if value:
                    self.send_header('Content-Range', f'bytes {start}-{len(content)-1}/{len(content)}')
                self.send_header('Content-Length', str(len(content)-start))
                self.end_headers()
                self.wfile.write(content[start:])
            def log_message(self, *args):
                pass
        with http.server.ThreadingHTTPServer(('127.0.0.1',0), Handler) as server, tempfile.TemporaryDirectory() as temp:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                archive = Path(temp)/'data.zip'
                archive.with_suffix('.zip.part').write_bytes(content[:100])
                url = f'http://127.0.0.1:{server.server_port}/data'
                download(url, archive, len(content), hashlib.md5(content).hexdigest())
                self.assertEqual(archive.read_bytes(), content)
                self.assertEqual(ranges, ['bytes=100-'])
                with self.assertRaises(ValueError):
                    download(url, archive, len(content), 'bad-checksum')
            finally:
                server.shutdown()
                thread.join()

    def test_zip_extraction_validation_and_traversal(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            archive = temp/'good.zip'
            with zipfile.ZipFile(archive,'w') as z:
                for split in ('train','val','test'):
                    z.writestr(f'cubicasa5k/{split}.txt', f'/category/{split}/\n')
                    for name in ('F1_scaled.png','model.svg'):
                        z.writestr(f'cubicasa5k/category/{split}/{name}', b'x')
            expected = dict.fromkeys(('train','val','test'),1)
            root = extract(archive,temp/'data',expected)
            self.assertEqual(validate_layout(root,expected), expected)
            with self.assertRaises(ValueError):
                extract(archive,root,expected)
            with zipfile.ZipFile(temp/'bad.zip','w') as z:
                z.writestr('../escape', 'bad')
            with self.assertRaisesRegex(ValueError,'Unsafe ZIP'):
                extract(temp/'bad.zip',temp/'bad',expected)
            self.assertFalse((temp/'escape').exists())
            self.assertFalse((temp/'bad').exists())
            (root/'val.txt').write_text('/category/train/\n')
            with self.assertRaises(ValueError):
                validate_layout(root,expected)

    def test_desktop_defaults_and_legacy_compatibility(self):
        from scripts import jetson_train, train_pipeline
        self.assertIs(jetson_train.configure, train_pipeline.configure)
        with patch.dict('os.environ', {}, clear=True):
            args = parse_args([])
            env, _, _ = configure(args)
            self.assertEqual(env['FP_DEVICE'], 'cuda')
            self.assertEqual(env['FP_BATCH_SIZE'], '4')
            self.assertEqual(env['FP_NUM_WORKERS'], '2')
            plan = commands(args)
            self.assertLess(plan.index(['src.benchmark']), plan.index(['src.train']))
            self.assertEqual(commands(parse_args(['--check-only'])), [])

    def test_launcher_plan_and_resume_config(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict('os.environ', {}, clear=True):
            run = Path(temp)/'experiment'
            args = parse_args(['--run', str(run), '--batch-size','2'])
            env, _, saved = configure(args)
            self.assertEqual(env['FP_BATCH_SIZE'],'2')
            self.assertEqual(commands(args)[-1], ['src.train'])
            self.assertEqual(commands(parse_args(['--prepare-only']))[-1], ['src.download_model'])
            saved.write_text(json.dumps({'environment': {k:v for k,v in env.items() if k.startswith('FP_')}}))
            resumed,_,_ = configure(parse_args(['--run',str(run),'--resume']))
            self.assertEqual(resumed['FP_BATCH_SIZE'],'2')
            with self.assertRaisesRegex(ValueError,'Resume cannot change'):
                configure(parse_args(['--run',str(run),'--resume','--batch-size','4']))


if __name__ == '__main__':
    unittest.main()
