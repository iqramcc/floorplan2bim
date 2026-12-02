"""Run the local editor: python web2/run.py --checkpoint checkpoints/run/best.pt"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8001)
    p.add_argument('--reload', action='store_true', help='Development only; reloads the model after source edits')
    a = p.parse_args()
    if a.checkpoint:
        os.environ['FP_CHECKPOINT'] = str(a.checkpoint.expanduser().resolve())
    import uvicorn
    uvicorn.run('web2.backend:app', host=a.host, port=a.port, reload=a.reload,
                reload_dirs=[str(ROOT/'web2'),str(ROOT/'src')] if a.reload else None)
