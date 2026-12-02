"""Compatibility entry point; desktop and Jetson share scripts.train_pipeline."""
from scripts.train_pipeline import parse_args, configure, commands, main
from src.training_monitor import emit

if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        if not isinstance(exc, SystemExit) or exc.code not in (None, 0):
            emit('pipeline', state='failed', error=str(exc))
        raise
