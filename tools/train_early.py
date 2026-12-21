#!/usr/bin/env python3
"""Headless continuous-command PPO with fixed validation shots and atomic snapshots."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rk_sim.result_paths import model_dir
from rl.p2 import BATCH, Trainer, condition
from tools.train_monitor import comparable, history, improved, plateau, INTERVAL, VALIDATION_SHOTS, PATIENCE, MIN_SHOTS
from tools.rollouts import Collectors, batch_size, candidates, capacity, gpu_fault, resource_failure
from tools.training_gpu import training_gpu
from rk_sim.runner import ShotSequencer, make_engine

VALIDATION_SEED = 91001
REWARD_VERSION = 7


def checkpoint_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def summary(root, stats, stop_at):
    def fmt(value, spec):
        return '—' if value is None else format(value, spec)

    lines = ['# RoboKeeperSim 연속 구역 예측', '',
             f"갱신 {stats['time']} · {stats['state']} · 누적 {stats['shots']}슛 · PPO {stats['updates']}회",
             f"최근 {stats['n']}슛 · 첫 움직임 정답률 {stats['accuracy']} · 스캔 정답률 {stats['scan_accuracy']}",
             f"조기 {stats['early']} · 지연 {stats['late']} · 미발행 {stats['missing']} · 슛당 구역 변경 {stats['changes']:.2f}"]
    lines.append(f"수집 환경 {stats['workers']}개 · PPO 배치 {stats['batch_size']}슛 · 병렬 축소 {stats['reductions']}회")
    if stats['benchmark']:
        lines.append('초기 처리량 (슛/초)  ' + '  /  '.join(
            f"{k}개 {v:.3f}" for k, v in stats['benchmark'].items()))
    if stats.get('mean_reward') is not None:
        lines.append(f"평균 보상 {stats['mean_reward']:+.2f}")
    if stats.get('patience'):
        lines.append(f"검증 개선 정체 {stats['stale']}/{stats['patience']}회 · 최소 {stats['minimum']}슛 · 안정성 {stats['stable']}")
    if stop_at:
        lines.append(f"예정 종료 {datetime.fromtimestamp(stop_at):%Y-%m-%d %H시 %M분}")
    lines.extend(['', '## 고정 검증 결과', '',
                  '| 모델 | 학습 슛 | 첫 움직임 정답 | 스캔 정답률 | 발행률 | 슛당 변경 | 첫 명령 오차 (구역) | 킥 후 (ms) | 첫 움직임 후 (ms) | 조기 / 지연 / 미발행 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for title, file in [('최초 검증', 'initial'), ('최근', 'validation'), ('최고', 'best')]:
        path = root / (file + '.json')
        if path.exists():
            d = json.loads(path.read_text())
            lines.append(f"| {title} | {d['trained_shots']} | {d['correct']}/{d['shots']} ({d['accuracy']:.1%})"
                         f" | {fmt(d['scan_accuracy'], '.1%')} | {fmt(d['command_rate'], '.1%')}"
                         f" | {d['changes_per_shot']:.2f} | {fmt(d['first_error'], '.2f')}"
                         f" | {fmt(d['command_ms'], '.1f')} | {fmt(d['latency_ms'], '.1f')}"
                         f" | {d['early']} / {d['late']} / {d['missing']} |")
    if (root/'validation.json').exists():
        v = json.loads((root/'validation.json').read_text())
        if 'sparse_shots' in v:
            lines.extend(['', f"최근 검증 정시 발행 {v['on_time']}/{v['shots']} · 처음부터 끝까지 정답 유지 {v['stable_correct']}/{v['shots']}",
                          f"한 점 관측 {v['sparse_shots']}슛 중 정시 {v['sparse_on_time']} · 첫 정답 {v['sparse_correct']} · 지연 {v['sparse_late']}"])
        if 'first_four' in v:
            first = ' · '.join(f"{x['scan']}번째 {x['correct']}/{x['count']}" for x in v['first_four'])
            lines.extend([f"킥 전 지령 {v['stationary_commands']}회 / 정지 {v['stationary_scans']}스캔",
                          f"움직임 관측 후 구역 정답  {first}"])
    if stats['state'] == 'converged' and (root/'holdout.json').exists():
        h = json.loads((root/'holdout.json').read_text())
        if h.get('checkpoint_sha256') == checkpoint_hash(root/'best.pt'):
            v = h['summary']['learned']
            lines.extend(['', '## 독립 무작위 평가',
                          f"최고 모델 첫 정답 {v['correct']}/{v['shots']} ({v['accuracy']:.1%}) · 스캔 정답 {fmt(v['scan_accuracy'], '.1%')} · 정시 {v['on_time']}/{v['shots']}"])
    lines.extend(['', '첫 움직임은 ROI 안에 킥 이후 공 점이 들어온 첫 스캔입니다. 이때 처음 발행한 구역이 맞아야 첫 정답입니다.',
                  '스캔 정답률과 발행률은 첫 움직임부터 골라인 통과 전까지의 모든 스캔을 기준으로 합니다.',
                  '첫 명령 시간은 중앙값입니다. 첫 움직임보다 먼저 명령하면 음수입니다. 미발행은 시간과 구역 오차 평균에서 제외합니다.',
                  '최고 모델은 첫 정답 수에서 조기·미발행은 건당 2점, 지연은 1점을 뺀 점수로 고릅니다.',
                  '동점이면 조기가 적고, 정시 발행이 많고, 평균 보상이 높은 순입니다. 정시 발행이 전혀 없으면 제외합니다.'])
    tmp = root/'summary.tmp'
    tmp.write_text('\n'.join(lines) + '\n')
    os.replace(tmp, root/'summary.md')


def validate(trainer, shots, stop=lambda: False, pool=None):
    from tools.eval_early import evaluate_live

    if pool:
        result = pool.evaluate(trainer.root, VALIDATION_SEED, shots, stop)
    else:
        evaluator = Trainer(trainer.root, evaluate=True, write_log=False)
        evaluator.validation_progress = True
        try:
            result = evaluate_live(evaluator, VALIDATION_SEED, shots, stop)
        finally:
            evaluator.close()
    if result is not None:
        store_validation(trainer, result['summary']['learned'], result.get('shots'))


def store_validation(trainer, stats, rows=None):
    stats['simulated_motor'] = True
    stats.update(reward_version=REWARD_VERSION, trained_shots=trainer.total, time=datetime.now().isoformat(timespec='seconds'))
    root = trainer.root
    src = trainer.path if trainer.path.exists() else trainer.initial_path
    stats['checkpoint_sha256'] = checkpoint_hash(src)
    with (root/'validation.jsonl').open('a') as f:
        f.write(json.dumps(stats, allow_nan=False) + '\n')
    if not (root/'initial.json').exists() or not comparable(json.loads((root/'initial.json').read_text()), stats):
        write_json(root/'initial.json', stats)
    best = root/'best.json'
    previous = json.loads(best.read_text()) if best.exists() and (root/'best.pt').exists() else None
    if improved(stats, previous):
        shutil.copyfile(src, root/'best.tmp')
        os.replace(root/'best.tmp', root/'best.pt')
        write_json(best, stats)
        if rows is not None:
            write_json(root/'best_shots.json', dict(summary=stats, shots=rows))
    if rows is not None:
        write_json(root/'validation_shots.json', dict(summary=stats, shots=rows))
    write_json(root/'validation.json', stats)
    print('평가', stats, flush=True)


def already_validated(trainer, shots):
    """Reuse only a complete result for these exact weights and this protocol."""
    root = trainer.root
    if not all((root/name).is_file() for name in ('validation.json', 'validation.jsonl',
                                                 'validation_shots.json', 'best.json', 'best.pt')):
        return False
    last = json.loads((root/'validation.json').read_text())
    expected = dict(simulated_motor=True, seed=VALIDATION_SEED, shots=shots,
                    reward_version=REWARD_VERSION,
                    protocol='balanced' if shots == VALIDATION_SHOTS else 'random')
    if not comparable(last, expected) or last.get('trained_shots') != trainer.total:
        return False
    src = trainer.path if trainer.path.exists() else trainer.initial_path
    if last.get('checkpoint_sha256') != checkpoint_hash(src):
        return False
    report = json.loads((root/'validation_shots.json').read_text())
    return (last == report.get('summary') and len(report.get('shots', [])) == shots
            and history(root/'validation.jsonl', 1) == [last])


def run(root, *, stop_at=None, shots=None, validation_shots=0, interval=INTERVAL,
        workers=1, patience=PATIENCE, minimum=MIN_SHOTS, holdout=False, reuse_validation=False):
    """Resume an existing trainer for up to 'shots' additional completed shots."""
    stopping = False
    stop_file = os.environ.get('RKSIM_STOP_FILE')

    def stop(*_):
        nonlocal stopping
        stopping = True

    def due():
        return (stopping or (stop_at is not None and time.time() >= stop_at)
                or bool(stop_file and os.path.isfile(stop_file)))

    trainer = Trainer(root)
    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    engine = None
    checked = -1
    pool = None
    automatic = workers == 0
    limit = capacity() if workers != 1 else 1
    if validation_shots:
        limit = min(limit, interval)
    workers = min(workers or 1, limit)
    benchmark = {}
    reductions = 0
    convergence = plateau([], patience, minimum) if validation_shots else {}

    def report(state):
        stats = trainer.status()
        stats.pop('last', None)
        stats.update(convergence)
        stats.update(state=state, workers=getattr(pool, 'parallelism', workers), logical_workers=workers,
                     gpu_recoveries=getattr(pool, 'recoveries', 0), worker_limit=limit,
                     batch_size=batch_size(workers),
                     benchmark=benchmark, reductions=reductions, loss=trainer.loss, pid=os.getpid(),
                     time=datetime.now().isoformat(timespec='seconds'), seed=trainer.seed)
        write_json(root/'progress.json', stats)
        summary(root, stats, stop_at)
        print(stats['time'], state, trainer.total, '슛', stats['accuracy'], 'loss', trainer.loss, flush=True)

    def tune():
        nonlocal workers, reductions
        ceiling = max(1, min(limit, int(os.environ.get('RKSIM_AUTO_LIMIT', limit))))
        for trial in candidates(ceiling):
            if due():
                break
            workers = trial
            report('tuning')
            probe = Collectors(trial)
            try:
                rate = probe.benchmark(trainer, due)
            except Exception as exc:
                if trial == 1 or not (resource_failure(exc) or gpu_fault(exc)):
                    raise
                reductions += 1
                print(f'측정 중 {trial}개 환경 실패, 더 작은 구성 사용 ({exc})', flush=True)
                break
            finally:
                probe.close()
            if rate is None:
                break
            benchmark[trial] = rate
            print(f'환경 {trial}개 측정 {rate:.3f} 슛/초', flush=True)
        workers = max(benchmark, key=benchmark.get) if benchmark else 1

    def reduce_pool(exc):
        nonlocal workers, pool, reductions
        if workers <= 1 or not resource_failure(exc):
            raise exc
        previous_workers = workers
        pool.close()
        pool = None
        workers = min(max(1, workers // 2), capacity())
        reductions += 1
        print(f'수집 환경 {previous_workers} → {workers}개로 축소 후 재시도 ({exc})', flush=True)
        report('resizing')
        if not due():
            pool = Collectors(workers)

    def check():
        nonlocal checked, convergence, engine
        # The RGL scene is process-global. Release it before validating.
        trainer.save()
        if engine is not None:
            engine.destroy()
            engine = None
        write_json(root/'validation_progress.json', dict(done=0, shots=validation_shots))
        report('validating')
        while not due():
            try:
                validate(trainer, validation_shots, due, pool)
                break
            except Exception as exc:
                reduce_pool(exc)
                report('validating')
        checked = trainer.total
        if not due():
            convergence = plateau(history(root/'validation.jsonl'), patience, minimum)

    try:
        report('starting')
        if automatic:
            tune()
        print(f'수집 환경 {workers}개 / 한도 {limit}개 · PPO 배치 {batch_size(workers)}슛', flush=True)
        if (automatic or workers > 1) and not due():
            pool = Collectors(workers)
        report('starting')
        if validation_shots and not due():
            if reuse_validation and already_validated(trainer, validation_shots):
                checked = trainer.total
                convergence = plateau(history(root/'validation.jsonl'), patience, minimum)
                print(f'시작 모델의 동일한 {validation_shots}슛 검증을 확인했습니다.', flush=True)
            else:
                check()
        rng = np.random.default_rng(trainer.seed)
        while not due() and (shots is None or trainer.count < shots) and not convergence.get('converged'):
            if pool:
                n = batch_size(workers)
                if shots is not None:
                    n = min(n, shots-trainer.count)
                if validation_shots:
                    n = min(n, interval-trainer.total % interval)
                report('training')
                before = trainer.count
                try:
                    pool.collect(trainer, n, due)
                except Exception as exc:
                    # Never replay a group once the learner has begun committing it.
                    if trainer.count != before:
                        raise
                    reduce_pool(exc)
                    continue
            else:
                if engine is None:
                    # Resume with a new timing stream after each validation.
                    c = condition(trainer.seed + trainer.count)
                    engine = make_engine(c, seed=trainer.seed + trainer.count)
                    seq = ShotSequencer(engine, c, rng, log=lambda _: None, prediction_only=True)
                    seq.n_done = trainer.count
                    seq.record_visuals = False
                    seq.start_series(shots)
                key, frame = engine.step_to_next_frame()
                seq.on_frame(key, frame)
                before = trainer.count
                trainer.frame(seq, key, frame)
                seq.tick()
                if trainer.count == before:
                    continue
                if trainer.total % BATCH == 0 or trainer.count == 1:
                    report('training')
            if validation_shots and trainer.total % interval == 0 and not due():
                check()
                report('training')
        trainer.save()
        if validation_shots and checked != trainer.total and not due():
            check()
        if holdout and convergence.get('converged') and not due():
            from tools.eval_early import evaluate_holdout
            # Free all worker CUDA contexts before creating the independent test scene.
            if pool is not None:
                pool.close()
                pool = None
            report('holdout')
            evaluate_holdout(root, stop=due)
        report('converged' if convergence.get('converged') and not due() else 'stopped')
    except Exception:
        report('error')
        raise
    finally:
        try:
            trainer.close()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            if engine is not None:
                engine.destroy()
            if pool is not None:
                pool.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shots', type=int, help='Number of additional shots, including on resume')
    parser.add_argument('--until', type=datetime.fromisoformat, help='ISO 8601 stop time')
    parser.add_argument('--validation-shots', type=int, default=VALIDATION_SHOTS, help='Set to zero to disable validation')
    parser.add_argument('--interval', type=int, default=INTERVAL)
    parser.add_argument('--workers', type=int, help='0 benchmarks GPU/CPU-safe candidates. N requests up to N without benchmarking')
    parser.add_argument('--patience', type=int, default=PATIENCE)
    parser.add_argument('--reuse-validation', action='store_true',
                        help='Reuse a completed startup check with identical weights, seed and protocol')
    parser.add_argument('--holdout-on-convergence', action='store_true',
                        help='Evaluate best.pt on 1000 independent shots after plateau')
    parser.add_argument('--min-shots', type=int, default=MIN_SHOTS)
    args = parser.parse_args()
    if (args.workers or 0) < 0 or args.patience < 2 or args.min_shots < 0:
        parser.error('Invalid worker count or convergence settings')
    if args.interval <= 0 or args.validation_shots < 0 or (args.shots is not None and args.shots <= 0):
        parser.error('Invalid shot or validation count')
    root = model_dir()
    with training_gpu(args.workers) as workers:
        run(root, stop_at=args.until.timestamp() if args.until else None, shots=args.shots,
            validation_shots=args.validation_shots, interval=args.interval, workers=workers,
            patience=args.patience, minimum=args.min_shots, holdout=args.holdout_on_convergence,
            reuse_validation=args.reuse_validation)
