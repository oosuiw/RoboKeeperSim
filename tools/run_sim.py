#!/usr/bin/env python3
"""시나리오 실행기: YAML 시나리오 → 엔진 → (ROS 발행 | 파일 저장).

사용:
  python3 tools/run_sim.py scenarios/static_ball.yaml --ros            # 실시간, /lidar1/points /lidar2/points 발행
  python3 tools/run_sim.py scenarios/shot_center.yaml --ros --tf       # TF 도 발행 (실기 tf publisher 없이 볼 때)
  python3 tools/run_sim.py scenarios/shot_center.yaml --save out.npz   # ROS 없이 프레임·정답 저장 (헤드리스 배치)

시나리오 YAML:
  duration: 3.0                 # 초
  scene: {floor_z: -0.21, ...}  # scene.DEFAULT_PARAMS 덮어쓰기
  sensor: {beam_div_deg: 0.25, range_noise_sd: 0.01, chunk_blocks: 10}
  ball:
    mode: static | shot
    pos: [8.5, 0.0, -0.105]    # static: 중심. shot: 출발 중심
    on_ground: true            # z 를 scene.floor_z + ball_radius 로 계산
    vel: [-15, 0.5, 4.0]        # shot: 초기 속도 (또는 target + speed_x 로 solve)
    target: [0.0, -0.9, 0.8]    # shot(solve): 골라인 x=goal_x 통과점
    speed_x: 15.0
    spin_z: 0.0
    t_launch: 0.5
  keeper: {commands: [[1.2, -45.0]]}   # (시각, 화면 목표각) 스크립트 명령 (MLP 없이 시험할 때)
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rk_sim.engine import Engine  # noqa: E402
from rk_sim import ball as ballmod, scene as sc  # noqa: E402


def setup_engine(cfg, pattern):
    eng = Engine(pattern, scene_params=cfg.get('scene'), sensor_kw=cfg.get('sensor'),
                 timing_profile=cfg.get('timing_profile'), seed=int(cfg.get('seed', 0)))
    b = cfg.get('ball') or {}
    mode = b.get('mode', 'static')
    plan = dict(mode=mode)
    pos = np.array(b.get('pos', [8.5, 0.0, eng.scene.p['floor_z'] + eng.scene.p['ball_radius']]), dtype=float)
    if mode in ('static', 'shot'):
        if pos.shape != (3,) or not np.isfinite(pos).all():
            raise ValueError('ball.pos must contain three finite coordinates')
        if b.get('on_ground', False):
            pos[2] = eng.scene.p['floor_z'] + eng.scene.p['ball_radius']
    if mode == 'static':
        eng.place_ball(pos)
    elif mode == 'shot':
        if 'vel' in b:
            vel = np.asarray(b['vel'], float)
        else:
            r = ballmod.solve_shot(pos, np.asarray(b['target'], float), float(b['speed_x']), float(b.get('spin_z', 0.0)),
                                   eng.ball_params, goal_x=float(cfg.get('goal_x', 0.0)), mode=b.get('flight', 'fly'))
            if not r['ok']:
                raise SystemExit(f"shot solve failed: {r}")
            vel = r['vel']
            plan.update(t_cross=float(r['t_cross']), cross=r['cross'].tolist())
        plan.update(pos=pos.tolist(), vel=vel.tolist(), spin_z=float(b.get('spin_z', 0.0)), t_launch=float(b.get('t_launch', 0.5)))
        if b.get('place_before', False):
            eng.place_ball(pos)          # 실기 절차: P1 위치에 정지해 있다가 t_launch 에 출발
        else:
            eng.remove_ball()
    else:
        eng.remove_ball()
    return eng, plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scenario')
    ap.add_argument('--pattern', default=str(ROOT / 'config' / 'airy_pattern.npz'))
    ap.add_argument('--ros', action='store_true')
    ap.add_argument('--tf', action='store_true', help='/tf_static 도 발행')
    ap.add_argument('--rate', type=float, default=1.0, help='실시간 배속 (ROS 모드)')
    from rk_sim.timing import AVAILABLE_PROFILES
    ap.add_argument('--timing-profile', choices=AVAILABLE_PROFILES, default=None)
    ap.add_argument('--save', default=None, help='프레임·정답을 npz 로 저장 (헤드리스)')
    ap.add_argument('--duration', type=float, default=None)
    ap.add_argument('--godot', action='store_true', help='Godot 뷰어 창 (헤드리스 모드는 실시간으로 페이싱)')
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.scenario)) or {}
    if args.timing_profile is not None:
        cfg['timing_profile'] = args.timing_profile
    duration = args.duration or float(cfg.get('duration', 3.0))
    eng, plan = setup_engine(cfg, args.pattern)
    print('plan:', json.dumps(plan))
    keeper_cmds = sorted([(float(t), float(a)) for t, a in (cfg.get('keeper', {}) or {}).get('commands', [])])
    launched = plan['mode'] != 'shot'

    def launch_script():
        nonlocal launched
        if not launched:
            eng.launch_ball(plan['pos'], plan['vel'], (0, 0, plan['spin_z']), t0=plan['t_launch'])
            launched = True
            if node is not None:
                node.publish_event('launch', dict(plan=plan, t_launch_wall=node.wall_time_for(plan['t_launch'])))

    # Register before capturing a frame: scans overlap, so waiting for a later
    # frame's start to dispatch scripts can put commands into acquired history.
    if not launched:
        eng.schedule(plan['t_launch'], launch_script)
    for t, angle in keeper_cmds:
        eng.schedule(t, lambda t=t, angle=angle: eng.command_keeper(angle, t_cmd=t))

    saved = dict(frames=[], gt=[])
    node = None
    viewer = None
    if args.godot:
        from rk_sim.godot_link import GodotViewer
        viewer = GodotViewer(eng)
        viewer.rtf = args.rate
    if args.ros:
        import rclpy
        from rk_sim.ros_bridge import SimBridge
        rclpy.init()
        node = SimBridge(eng, publish_tf=args.tf, rate_scale=args.rate)
        try:
            t_end = duration
            if node.publish_tf:
                node.publish_static_tf()
            while rclpy.ok() and eng.next_event_time() < t_end:
                key, fr = eng.step_to_next_frame()
                node.on_frame(key, fr)
                rclpy.spin_once(node, timeout_sec=0.0)
                if viewer is not None:
                    viewer.on_frame(key, fr); viewer.state(dict(shot=plan.get('cross'))); viewer.poll()
            print('published:', node.n_pub)
        finally:
            node.destroy_node()
            try:
                rclpy.shutdown()
            except Exception:
                pass
    else:
        t0 = time.time()
        n = 0
        while eng.next_event_time() < duration:
            key, fr = eng.step_to_next_frame()
            n += 1
            if viewer is not None:
                viewer.on_frame(key, fr); viewer.state(dict(shot=plan.get('cross')))
                viewer.pace(fr.t_start + eng.sensors[key].p.frame_period)
                if not viewer.alive:
                    break
            if args.save:
                hit = fr.hit
                saved['frames'].append(dict(key=key, t=fr.t_start, xyz=fr.xyz[hit], entity=fr.entity[hit],
                                            blk_ring=np.stack(np.where(hit), 1), ts=fr.timestamp[hit], intensity=fr.intensity[hit]))
                saved['gt'].append(eng.ground_truth(fr.t_start))
            ball_hits = int((fr.entity == sc.BALL).sum())
            print(f"t={fr.t_start:6.3f} {key} hits {int(fr.hit.sum()):6d} ball {ball_hits:3d} keeper {eng.keeper.angle:+6.1f}")
        dt = time.time() - t0
        print(f'{n} frames in {dt:.2f}s ({n/dt:.1f} fps, {duration/dt:.2f}x realtime)')
        if args.save:
            np.savez_compressed(args.save, frames=np.array(saved['frames'], dtype=object), gt=np.array(saved['gt'], dtype=object), plan=json.dumps(plan))
            print('saved', args.save)
    if viewer is not None:
        viewer.close()
    eng.destroy()


if __name__ == '__main__':
    main()
