#!/usr/bin/env python3
"""실기 스택(launch/sim_stack.launch.py infer:=true publish_mode:=active)을 띄운 상태에서 슛을 여러 번 연속 실행한다.

슛 1회 절차(실기 레코더 상태기계에 맞춤):
  P1(≈8.5 m)에 공을 올려 hold_s 동안 정지 → launch → 골라인 통과 후 settle_s → 공 제거, 키퍼 0° 복귀 → 다음 슛.
표적은 골문 안에서 균일 추출(y ±1.25, 바닥 위 0.25~1.80 m), 속도 10~18 m/s. 모든 토픽을 JSONL 로 남기며 shot_id 를 붙인다.
사용:
  python3 tools/run_batch.py --n 10 --out results/batch_001.jsonl [--seed 1] [--hold 3.0] [--settle 3.5]
평가: python3 tools/evaluate_batch.py results/batch_001.jsonl
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

from rk_sim.result_paths import output_path
from rk_sim.engine import Engine  # noqa: E402
from rk_sim import ball as ballmod  # noqa: E402
from rk_sim.timing import AVAILABLE_PROFILES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--out')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--timing-profile', choices=AVAILABLE_PROFILES, default=None)
    ap.add_argument('--pattern', default=str(ROOT / 'config' / 'airy_pattern.npz'))
    ap.add_argument('--hold', type=float, default=3.0, help='P1 정지 시간 [s]')
    ap.add_argument('--settle', type=float, default=3.5, help='골라인 통과 뒤 대기 [s] (레코더 2 s 타임아웃 + 1 s 리셋)')
    ap.add_argument('--warmup', type=float, default=3.0, help='첫 슛 전 DIFOP 준비 대기 [s]')
    ap.add_argument('--speed', type=float, nargs=2, default=[10.0, 18.0])
    ap.add_argument('--y', type=float, nargs=2, default=[-1.25, 1.25])
    ap.add_argument('--h', type=float, nargs=2, default=[0.25, 1.80], help='바닥 위 통과 높이 범위 [m]')
    ap.add_argument('--targets', default=None, help='JSON 리스트 [[y, h, speed], ...] 로 표적을 직접 지정')
    ap.add_argument('--godot', action='store_true', help='Godot 뷰어 창')
    args = ap.parse_args()
    args.out = str(output_path(args.out, 'batch', 'shots.jsonl'))

    import rclpy
    from rk_sim.ros_bridge import SimBridge
    from record_topics import Rec

    rng = np.random.default_rng(args.seed)
    eng = Engine(args.pattern, seed=args.seed, timing_profile=args.timing_profile)
    floor_z = eng.scene.p['floor_z']
    goal_x = 0.0
    if args.targets:
        targets = json.loads(open(args.targets).read()) if Path(args.targets).exists() else json.loads(args.targets)
    else:
        targets = [[float(rng.uniform(*args.y)), float(rng.uniform(*args.h)), float(rng.uniform(*args.speed))] for _ in range(args.n)]

    rclpy.init()
    node = SimBridge(eng, publish_tf=False)
    rec = Rec(args.out)
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(rec)

    node.spin = lambda timeout: executor.spin_once(timeout_sec=timeout)   # 브리지 대기 중 레코더 콜백도 처리
    viewer = None
    if args.godot:
        from rk_sim.godot_link import GodotViewer
        viewer = GodotViewer(eng)
    shot_text = ['-']

    def run_until(t_end):
        while rclpy.ok() and eng.next_event_time() < t_end:
            key, fr = eng.step_to_next_frame()
            node.on_frame(key, fr)
            node.spin(0.0)
            if viewer is not None:
                viewer.on_frame(key, fr); viewer.state(dict(shot=shot_text[0])); viewer.poll()

    try:
        eng.remove_ball()
        run_until(eng.t + args.warmup)
        for i, (ty, th, sp) in enumerate(targets):
            p1 = np.array([8.5 + rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), floor_z + eng.ball_params.radius])
            target = np.array([goal_x, ty, floor_z + th])
            r = ballmod.solve_shot(p1, target, sp, 0.0, eng.ball_params, goal_x=goal_x, mode='fly')
            if not r['ok']:
                node.publish_event('shot_skip', dict(shot_id=i, reason='solve_failed', target=target.tolist()))
                continue
            plan = dict(shot_id=i, pos=p1.tolist(), vel=r['vel'].tolist(), spin_z=0.0, target=target.tolist(), speed_x=sp,
                        floor_z=float(eng.scene.p['floor_z']), ball_radius=float(eng.scene.p['ball_radius']),
                        t_cross=float(r['t_cross']), cross=r['cross'].tolist())
            eng.command_keeper(0.0)
            eng.place_ball(p1)
            shot_text[0] = f'#{i} 표적 y {ty:+.2f} h {th:.2f} v {sp:.1f}'
            node.publish_event('shot_place', dict(shot_id=i, plan=plan))
            run_until(eng.t + args.hold)
            t_launch = eng.t
            plan['t_launch'] = t_launch
            eng.launch_ball(p1, r['vel'], (0, 0, 0), t0=t_launch)
            node.publish_event('launch', dict(shot_id=i, plan=plan, t_launch_wall=node.wall_time_for(t_launch)))
            run_until(t_launch + r['t_cross'] + args.settle)
            eng.remove_ball()
            node.publish_event('shot_end', dict(shot_id=i))
            print(f'shot {i}: target y={ty:+.2f} h={th:.2f} v={sp:.1f}  cross=({r["cross"][1]:+.2f},{r["cross"][2]:+.2f})  '
                  f'keeper={eng.keeper.angle:+.1f}', flush=True)
        run_until(eng.t + 1.0)
    finally:
        if viewer is not None:
            viewer.close()
        rec.f.close()
        node.destroy_node()
        rec.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
