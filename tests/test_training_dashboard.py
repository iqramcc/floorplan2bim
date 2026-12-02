import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from web3.backend import Manager, RunRequest, create_app, write_json
from src import training_monitor


class Dashboard(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.manager=Manager(Path(self.temp.name)/'runs')
        self.client=TestClient(create_app(self.manager))

    def tearDown(self):
        for child in self.manager.children.values():
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
            child.wait(timeout=5)
        self.client.close()
        self.temp.cleanup()

    def wait_for(self,predicate):
        for _ in range(100):
            if predicate(): return
            time.sleep(.03)
        self.fail('Timed out waiting for process state')

    def launch_fixture(self):
        code="""import os,time,json
from pathlib import Path
p=Path(os.environ['FP_MONITOR_DIR'])
(p/'pipeline.json').write_text(json.dumps({'stage':'src.train','state':'running'}))
while not (p/'pause.request').exists(): time.sleep(.02)
(p/'progress.json').write_text(json.dumps({'phase':'paused'}))
"""
        with patch.object(self.manager,'command',return_value=[sys.executable,'-u','-c',code]):
            response=self.client.post('/api/runs',json={'name':'test'})
        self.assertEqual(response.status_code,200,response.text)
        self.wait_for(lambda:self.manager.status('test')['pipeline'].get('stage')=='src.train')

    def test_desktop_pipeline_command(self):
        command = self.manager.command(RunRequest(name='rtx3080'), Path('/tmp/rtx3080'))
        self.assertIn('scripts.train_pipeline', command)
        self.assertEqual(command[command.index('--batch-size') + 1], '4')
        resumed = self.manager.command(RunRequest(name='rtx3080', action='resume'), Path('/tmp/rtx3080'))
        self.assertIn('--resume', resumed)
        self.assertNotIn('--batch-size', resumed)

    def test_single_job_pause_and_reattach(self):
        self.launch_fixture()
        other=Manager(self.manager.root)
        self.assertTrue(other.status('test')['alive'])
        with self.assertRaises(Exception): other.start(RunRequest(name='other'))
        self.assertEqual(self.client.post('/api/runs',json={'name':'other'}).status_code,409)
        self.assertEqual(self.client.post('/api/runs/test/pause',json={}).status_code,200)
        self.wait_for(lambda:self.manager.status('test')['status']=='paused')
        self.assertEqual(self.client.post('/api/runs',json={'name':'test','action':'resume'}).status_code,409)

    def test_stop_process_group_and_exit_status(self):
        self.launch_fixture()
        self.assertEqual(self.client.post('/api/runs/test/stop',json={}).status_code,200)
        # Process death can be observed before the watcher persists its exit code.
        self.wait_for(lambda:self.manager.status('test').get('exit_code') is not None)
        self.assertEqual(self.manager.status('test')['status'], 'stopped')
        self.assertLess(self.manager.status('test')['exit_code'],0)

    def test_existing_run_bad_inputs_and_browser_protection(self):
        (self.manager.root/'occupied').mkdir()
        (self.manager.root/'occupied/manifest.json').write_text('{}')
        self.assertEqual(self.client.post('/api/runs',json={'name':'occupied'}).status_code,409)
        for body in ({'name':'../bad'},{'name':'fine','batch_size':0},{'name':'fine','seed':-1}):
            self.assertEqual(self.client.post('/api/runs',json=body).status_code,422)
        self.assertEqual(self.client.post('/api/runs',json={'name':'x'},headers={'Origin':'https://untrusted.example'}).status_code,403)
        self.assertEqual(self.client.get('/',headers={'Host':'untrusted.example'}).status_code,400)
        self.assertEqual(self.client.get('/api/runs/x/artifact/config.py').status_code,404)

    def test_stale_pid_cannot_control_another_process(self):
        _,state=self.manager.paths('stale')
        write_json(state/'control.json',{'pid':os.getpid(),'identity':'not-this-process','status':'running'})
        self.assertFalse(self.manager.status('stale')['alive'])
        self.assertEqual(self.client.post('/api/runs/stale/stop',json={}).status_code,409)

    def test_failed_child_reported(self):
        with patch.object(self.manager,'command',return_value=[sys.executable,'-c','raise SystemExit(7)']):
            self.manager.start(RunRequest(name='failure'))
        self.wait_for(lambda:self.manager.status('failure')['status']=='failed')
        self.assertEqual(self.manager.status('failure')['exit_code'],7)

    def test_telemetry_json_and_pause(self):
        with patch.dict(os.environ,{'FP_MONITOR_DIR':self.temp.name}):
            training_monitor.emit(epoch=1,batch=2)
            training_monitor.emit(phase='validation')
            state=json.loads((Path(self.temp.name)/'progress.json').read_text())
            self.assertEqual(state['epoch'],1)
            self.assertEqual(state['phase'],'validation')
            self.assertFalse(training_monitor.stop_requested())
            (Path(self.temp.name)/'pause.request').touch()
            self.assertTrue(training_monitor.stop_requested())


if __name__=='__main__': unittest.main()
