#!/usr/bin/env python3
"""record_topics.py 가 남긴 JSONL 하나(슛 1회)를 평가한다.

정답: /sim/events 의 launch 계획(골라인 통과점·시각) → 실기 angle_layout 규약의 구역(1~12)과 화면각.
예측: /robokeeper/infer/mlp_status 의 output_section·command_angle(모터각) 시계열, /robokeeper/infer/target_angle_deg.
차단: 공이 골라인(x=goal_x)을 지나는 순간 키퍼 화면각(/ground_truth/keeper_angle 최근값)으로 몸통 사각형을 놓고 공 원과 겹치는지.
시간: 출발(launch) 기준으로 추적기 첫 검출, 레코더 기록 시작, 첫 MLP 명령, 통과 시각.
사용: evaluate_shot.py results/shot_rec3.jsonl [--json out.json]
"""
import argparse, json, math

PIVOT_Z_BASE = -0.21 + 0.26        # 바닥 -0.21 + 피벗 높이 0.26 (scene DEFAULT_PARAMS)
BODY_HALF_W = 0.55 / 2
BODY_BELOW = 0.26                   # 피벗 아래로 뻗은 길이(바닥까지)
BODY_ABOVE = 2.30 - 0.26
BALL_R = 0.105


def screen_angle_deg(y, z_base):
    """피벗에서 본 (y, z) 의 수직 기준 각. + = +y."""
    return math.degrees(math.atan2(y, z_base - PIVOT_Z_BASE))


def zone_of(angle):
    a = max(-89.999, min(89.999, angle))
    return 6 - int(a // 15) if a >= 0 else 7 + int((-a) // 15)


def blocked(y, z_base, keeper_screen_deg):
    """몸통(폭 0.55, 피벗 아래 0.26·위 2.04) 을 화면각만큼 돌렸을 때 공 원(r 0.105) 과 겹치면 True."""
    th = math.radians(keeper_screen_deg)
    dy, dz = y, z_base - PIVOT_Z_BASE
    s = dy * math.sin(th) + dz * math.cos(th)         # 몸통 축 방향 성분
    w = dy * math.cos(th) - dz * math.sin(th)         # 축에 수직 성분
    ds = max(-BODY_BELOW - s, s - BODY_ABOVE, 0.0)
    dw = max(abs(w) - BODY_HALF_W, 0.0)
    return math.hypot(ds, dw) <= BALL_R, dict(s=s, w=w, clearance=math.hypot(ds, dw) - BALL_R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jsonl')
    ap.add_argument('--json', default=None)
    ap.add_argument('--goal-x', type=float, default=0.0)
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.jsonl)]
    launch = next((r for r in recs if r['kind'] == 'event' and r.get('ev') == 'launch'), None)
    if launch is None:
        raise SystemExit('launch 이벤트가 없다 (run_sim --ros 로 슛 시나리오를 돌렸는지 확인)')
    plan = launch['plan']
    t_launch_wall = launch.get('t_launch_wall') or launch['t_wall']   # 브리지가 계산한 벽시계 출발 시각
    cross = plan.get('cross')
    t_cross_wall = t_launch_wall + plan['t_cross'] if 't_cross' in plan else None
    out = dict(plan=plan)
    if cross:
        gt_angle = screen_angle_deg(cross[1], cross[2])
        out['gt'] = dict(cross_y=cross[1], cross_z=cross[2], screen_angle_deg=gt_angle, zone=zone_of(gt_angle))
    # 키퍼 각 시계열 (벽시계)
    keeper = [(r['t_wall'], r['deg']) for r in recs if r['kind'] == 'gt_keeper']
    gt_ball = [(r['t_wall'], r['x'], r['y'], r['z']) for r in recs if r['kind'] == 'gt_ball']
    objs = [r for r in recs if r['kind'] == 'objects' and r['n']]
    rec_pts = [r for r in recs if r['kind'] == 'record_point']
    status = []
    for r in recs:
        if r['kind'] == 'mlp_status':
            try:
                d = json.loads(r['s'])
            except ValueError:
                continue
            d['t_wall'] = r['t_wall']
            status.append(d)
    targets = [(r['t_wall'], r['deg']) for r in recs if r['kind'] == 'target']

    def rel(t):
        return None if t is None else round(t - t_launch_wall, 3)
    first_obj_flight = next((r['t_wall'] for r in objs if r['t_wall'] > t_launch_wall and r['objs'][0]['x'] < 7.8), None)
    out['timing_s_after_launch'] = dict(
        tracker_first_flight_detection=rel(first_obj_flight),
        recorder_first_record_point=rel(rec_pts[0]['t_wall']) if rec_pts else None,
        mlp_first_command=rel(next((s['t_wall'] for s in status if s.get('command_angle') is not None), None)),
        first_target_topic=rel(targets[0][0]) if targets else None,
        goal_line_cross=rel(t_cross_wall))
    # 예측 시계열
    out['mlp'] = [dict(t=rel(s['t_wall']), x=round(s['point'][0], 2) if s.get('point') else None, section=s.get('output_section'),
                       motor_angle=s.get('command_angle'), published=s.get('angle_published'), reason=s.get('reason'))
                  for s in status if s.get('point')]
    final = next((s for s in reversed(status) if s.get('command_angle') is not None), None)
    if final:
        out['mlp_final'] = dict(section=final.get('output_section') or final.get('predicted_section'),
                                screen_angle_deg=-final['command_angle'], motor_angle_deg=final['command_angle'])
        if 'gt' in out:
            out['mlp_final']['zone_correct'] = out['mlp_final']['section'] == out['gt']['zone']
            out['mlp_final']['angle_error_deg'] = round(out['mlp_final']['screen_angle_deg'] - out['gt']['screen_angle_deg'], 2)
    # 통과 순간 키퍼각과 차단
    if t_cross_wall is not None and keeper:
        k_at = min(keeper, key=lambda kv: abs(kv[0] - t_cross_wall))
        is_blk, geo = blocked(cross[1], cross[2], k_at[1])
        out['block'] = dict(keeper_screen_deg_at_cross=k_at[1], blocked=is_blk, clearance_m=round(geo['clearance'], 3),
                            keeper_final_deg=keeper[-1][1])
    out['counts'] = dict(objects_nonempty=len(objs), record_points=len(rec_pts), targets=len(targets))
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if a.json:
        json.dump(out, open(a.json, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
