"""Shared result paths. Only creating a run allocates a new directory."""
from datetime import datetime
import os
from pathlib import Path
import sys
import tempfile


CURRENT_MODEL = 'continuous_v7'


def results_root():
    return Path(os.environ.get('RKSIM_RESULTS') or Path.home() / 'RoboKeeperSim_results').expanduser().absolute()


def model_dir():
    return results_root() / CURRENT_MODEL


def previous_warm():
    root = results_root()
    archived = root / 'archive/continuous_v6/warm.pt'
    legacy = root / 'continuous_v6/warm.pt'
    return legacy if not archived.is_file() and legacy.is_file() else archived


def new_run(group, name, *, suffix=''):
    """Atomically reserve a directory even for simultaneous workers."""
    if group not in ('experiments', 'experiments/학습', 'experiments/기구', 'sim2real'):
        raise ValueError(group)
    if not name or name in ('.', '..') or Path(name).name != name:
        raise ValueError('Use one directory name for the run type')
    if '/' in suffix or '\0' in suffix:
        raise ValueError('Invalid directory suffix')
    parent = results_root() / group / name
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return Path(tempfile.mkdtemp(prefix=stamp + '_', suffix=suffix, dir=parent))


def output_path(explicit, tool, filename, *, group='experiments'):
    """Preserve explicit CLI paths. Announce automatic paths outside JSON stdout."""
    if explicit is not None:
        return Path(explicit)
    if not filename or Path(filename).name != filename or filename in ('.', '..'):
        raise ValueError('Use a file name inside the new run directory')
    path = new_run(group, tool) / filename
    print(f'저장 경로  {path}', file=sys.stderr)
    return path


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Create a separate output folder for a custom run.')
    parser.add_argument('name', help='Experiment name without path separators')
    parser.add_argument('--sim2real', action='store_true')
    args = parser.parse_args()
    try:
        print(new_run('sim2real' if args.sim2real else 'experiments', args.name))
    except ValueError as exc:
        parser.error(str(exc))
