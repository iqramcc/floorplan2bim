"""Start the dashboard and optionally launch preparation/training immediately."""
import argparse
import fcntl
import os
from pathlib import Path
import sys
import threading

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8003)
    parser.add_argument('--run',default='hrnet_baseline_seed8964')
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--epochs',type=int,default=80)
    parser.add_argument('--seed',type=int,default=8964)
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--cache-dir',type=Path)
    parser.add_argument('--runs-root',type=Path)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--no-train',action='store_true',help='Open dashboard without launching a job')
    parser.add_argument('--install-deps',action='store_true',help='Install training extras with torch versions constrained')
    args=parser.parse_args()
    if args.resume and args.prepare_only: parser.error('Choose resume or prepare-only')
    for attr,key in [('data_root','FP_CUBICASA_ROOT'),('cache_dir','FP_CACHE_DIR')]:
        if getattr(args,attr): os.environ[key]=str(getattr(args,attr).expanduser().resolve())
    from web3.backend import Manager,RunRequest,create_app
    import uvicorn
    manager=Manager(args.runs_root)
    lock=(manager.state_root/'server.lock').open('w')
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: raise SystemExit('A dashboard already manages this runs directory. Open http://127.0.0.1:8003')
    # Bind before launching work: a port collision must not start an invisible job.
    config=uvicorn.Config(create_app(manager),host='127.0.0.1',port=args.port,log_level='warning')
    sock=config.bind_socket()
    threading.Thread(target=manager.probe,daemon=True).start()
    if not args.no_train:
        try:
            manager.start(RunRequest(name=args.run,action='resume' if args.resume else 'prepare' if args.prepare_only else 'train',
                                    batch_size=args.batch_size,workers=args.workers,epochs=args.epochs,seed=args.seed,install_deps=args.install_deps))
        except Exception as exc:
            print('Job not started:',getattr(exc,'detail',str(exc)),flush=True)
    print(f'\nTraining Studio: http://127.0.0.1:{args.port}\nClosing the browser or dashboard does not stop training. Use its Pause/Stop controls.\n',flush=True)
    try: uvicorn.Server(config).run(sockets=[sock])
    finally:
        sock.close()
        lock.close()


if __name__=='__main__': main()
