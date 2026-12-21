"""Godot 사이드바·시작 화면 정의 (파이썬이 항목을 정하고 Godot form.gd 가 그린다). BeaconSim ui_schema 와 같은 형식.

항목 종류(t): int / float(min,max,step,fmt) / num / bool / choice(opts) / seg(opts) / text / note / info(id) /
  button(action) / group(label, items) / row(items) / presets. 공통: k 값 키('shot.speed'), label, tip, enable='key'|'!key'.
값 키 묶음: shot/keeper/sensor/scene/ros = 실행 조건(cond), test = 시험 설정, view = 화면(Godot 이 바로 적용), app = 기타.
"""
import os
import time

import numpy as np

from .evaluate import CRITERIA, CRITERIA_DEFAULT_VALUE, CRITERIA_KO, INT_CRITERIA
from .keeper import ACCEPT_DEG
from .runner import DEFAULT_COND, MODE_KO, SOURCE_KO
from . import shots as SP
from . import mocap
from .session import PRESETS

I = dict(bullseye=0xf140, stopwatch=0xf2f2, gauge=0xf625, sliders=0xf1de, eye=0xf06e, floppy=0xf0c7, info=0xf05a,
         clipboard=0xf46c, check=0xf058, bolt=0xf0e7, plug=0xf1e6, trash=0xf1f8, plus=0xf067, cube=0xf1b2, wifi=0xf1eb,
         play=0xf04b, stop=0xf04d, rotate=0xf2f9, folder=0xf07c, flag=0xf11e, hand=0xf256, terminal=0xf120, dot=0xf192,
         futbol=0xf1e3, person=0xf183, robot=0xf544, house=0xf015)
MODE_KO_ALL = dict(MODE_KO, p2='연속 지령')
GROUP_KO = {'shot': '슛', 'keeper': '키퍼', 'sensor': '센서', 'scene': '장면', 'ros': 'ROS', 'test': '시험'}
KEY_KO = {'auto': '자동 연속', 'n': '슛 횟수', 'seed': '시드', 'rand_seed': '시드 랜덤', 'x0': 'P1 x', 'x0_jitter': 'P1 x 흔들림',
          'y0_jitter': 'P1 y 흔들림', 'hold': 'P1 정지', 'settle': '통과 뒤 대기', 'interval': '슛 간격', 'warmup': '준비',
          'fixed': '고정 표적', 'y': '표적 y', 'h': '표적 높이', 'speed': '속도', 'speed_min': '속도 최소', 'speed_max': '속도 최대',
          'y_min': 'y 최소', 'y_max': 'y 최대', 'h_min': '높이 최소', 'h_max': '높이 최대', 'spin_rate': '회전 크기', 'mode': '궤적', 'level': '슛 수준', 'spin': '회전 유형',
          'lv_u12': '초등 포함', 'lv_hs': '고등 포함', 'lv_amateur': '아마추어 포함', 'lv_pro': '프로 포함', 'lv_custom': '직접 범위 포함',
          'kicker': '키커 표시', 'runup': '도움닫기 시간', 'deceive': '몸 방향 속임', 'kicker_clip': '키커 클립', 'kicker_foot': '차는 발',
          'kicker_h_min': '키 최소', 'kicker_h_max': '키 최대',
          'sp_knuckle': '무회전 포함', 'sp_straight': '직선 포함', 'sp_curve': '감아차기 포함', 'sp_topspin': '톱스핀 포함', 'sp_backspin': '백스핀 포함',
          'source': '명령 출처', 'ideal_delay': '이상 응답 지연', 'ideal_err': '이상 응답 구역 오차', 'over_limit': f'{ACCEPT_DEG:g}° 초과 명령', 'recovery_s': '복귀 대기', 'settle_s': '정착 시간',
          'tolerance': '정착 허용', 'target_rpm': '방어 RPM', 'return_rpm': '복귀 RPM', 'dead_time': '데드타임', 'v_max': '최고 속도', 'a_max': '최고 가속', 'limit': '목표각 한계',
          'ball_response': '공 반환 방식', 'empirical_ball': '실측 공 점군', 'beam_div': '빔 발산', 'n_sub': '서브레이', 'range_noise': '거리 잡음', 'chunk': '청크', 'timing': 'bag 타이밍',
          'timing_profile': '타이밍 측정 조건',
          'dropout_deg': '입사각 컷', 'lidar1': 'lidar1', 'lidar2': 'lidar2', 'floor_z': '바닥 z', 'goal_x': '골대 x',
          'goal_width': '골 폭', 'goal_height': '골 높이', 'goal_depth': '골 깊이', 'body_width': '몸통 폭', 'body_length': '몸통 길이',
          'body_front_x': '키퍼 앞면 X', 'body_depth': '키퍼 두께', 'pivot_height': '피벗 높이', 'ball_radius': '공 반지름', 'platform': '전방 단', 'rails': '앞 레일', 'wall_y': '측벽',
          'ceiling_z': '천장', 'wall_front_x': '전방 벽', 'enabled': 'ROS 발행', 'stack': '실기 스택', 'publish_mode': '발행 모드',
          'difop': 'DIFOP', 'wait_ready': 'P1 포착 대기', 'ready_timeout': '포착 대기 한도', 'criteria': '판정 기준', 'faults': '고장 주입'}
LIVE_GROUPS = {'shot', 'test'}         # 재시작 없이 다음 슛부터 반영되는 묶음
LIVE_KEYS = {('keeper', 'source'), ('keeper', 'ideal_delay'), ('keeper', 'ideal_err'),
             ('sensor', 'lidar1'), ('sensor', 'lidar2'), ('ros', 'wait_ready'), ('ros', 'ready_timeout')}

VIEW_DEFAULT = dict(kicker=True, lidar1=True, lidar2=True, ball_pts=True, zones=True, zone_fill=True, trail=True, cross=True, walls=True,
                    ceiling=False, body=True, labels=True, legend=True, follow=False, point_color=0, point_size=3.0,
                    reduce_motion=False, onboarded=False, ui_zoom=0.0, log_filter=0, sidebar_open=True, dash_open=True, cam_preset=0)
VIEW_LISTS = {'favorites': []}

QUICK = [
    ('전부 무작위', {'shot': {'fixed': False, 'level': 'random', 'spin': 'random'}}),
    ('프로 감아차기', {'shot': {'fixed': False, 'level': 'pro', 'spin': 'curve'}}),
    ('프로 무회전', {'shot': {'fixed': False, 'level': 'pro', 'spin': 'knuckle'}}),
    ('초등 직선', {'shot': {'fixed': False, 'level': 'u12', 'spin': 'straight'}}),
    ('고정 왼쪽 위', {'shot': {'fixed': True, 'y': -0.9, 'h': 0.8, 'speed': 24.0}}),
    ('이상 응답', {'keeper': {'source': 'ideal'}}),
    ('MLP (ROS)', {'keeper': {'source': 'ros'}, 'ros': {'enabled': True}}),
]


def _f(k, label, lo, hi, fmt='%.2f', step=0.01, **kw):
    return dict(t='float', k=k, label=label, min=lo, max=hi, fmt=fmt, step=step, **kw)


def _i(k, label, lo, hi, **kw):
    return dict(t='int', k=k, label=label, min=lo, max=hi, **kw)


def _b(k, label, **kw):
    return dict(t='bool', k=k, label=label, **kw)


def _card(title, icon, items, color='text'):
    return dict(title=title, icon=I[icon], color=color, items=items)


def tabs(be, mode=None, start=False):
    """mode: 'test' 면 시험 탭 추가. start=True 면 시작 화면용(버튼·정보 없음)."""
    dev = not start
    ic = chr
    lv_opts = [['random', ic(SP.I['dice'])]] + [[k, ic(SP.LEVELS[k]['icon'])] for k in SP.LEVEL_ORDER]
    sp_opts = [['random', ic(SP.I['dice'])]] + [[k, ic(SP.SPINS[k]['icon'])] for k in SP.SPIN_ORDER]
    lv_pool = [_b(f'shot.lv_{k}', f'{ic(SP.LEVELS[k]["icon"])}  {SP.LEVELS[k]["ko"]}' + (
        f'  —  {SP.LEVELS[k]["speed"][0]:.0f}±{SP.LEVELS[k]["speed"][1]:.0f} m/s ({SP.LEVELS[k]["speed"][2]:.0f}~{SP.LEVELS[k]["speed"][3]:.0f})'
        if SP.LEVELS[k]['speed'] else '  —  속도 최소~최대'), tip=SP.LEVELS[k]['src'], enable='shot.level==random') for k in SP.LEVEL_ORDER]
    sp_pool = [_b(f'shot.sp_{k}', f'{ic(SP.SPINS[k]["icon"])}  {SP.SPINS[k]["ko"]}  —  {SP.SPINS[k]["rate"][0]:.0f}~{SP.SPINS[k]["rate"][1]:.0f} rad/s',
                  tip=SP.SPINS[k]['src'], enable='shot.spin==random') for k in SP.SPIN_ORDER]
    tab_shot = [
        _card('슛 유형 (수준 · 회전)', 'bolt', [
            dict(t='seg', k='shot.level', label='수준  (' + ic(SP.I['dice']) + ' 무작위 · 초등 · 고등 · 성인 · 프로 · 직접)', opts=lv_opts,
                 tip='속도 분포. 문헌값(최대 인스텝 킥)은 docs/shot_profiles.md'),
            dict(t='group', label='무작위 수준 풀', items=lv_pool),
            _f('shot.speed_min', '직접: 속도 최소', 5, 35, '%.1f m/s', 0.5, enable='shot.level==custom'),
            _f('shot.speed_max', '직접: 속도 최대', 5, 35, '%.1f m/s', 0.5, enable='shot.level==custom'),
            dict(t='seg', k='shot.spin', label='회전  (' + ic(SP.I['dice']) + ' 무작위 · 무회전 · 직선 · 감아 · 톱 · 백)', opts=sp_opts,
                 tip='무회전은 너클(비정상 측력) 흔들림, 감아차기는 사이드스핀(마그누스), 톱/백스핀은 수직 휨. 회전 크기는 수준에 따라 배율(초등 0.6 ~ 프로 1.2)'),
            dict(t='group', label='무작위 회전 풀', items=sp_pool),
            _f('shot.spin_rate', '고정 표적 회전 크기 (0 = 유형 범위에서 추출)', 0, 120, '%.0f rad/s', 1, enable='shot.fixed'),
            dict(t='note', text='회전은 차는 사람이 노리고 차므로 표적 풀이에 포함, 너클 흔들림은 풀이에서 빼서 통과점이 표적에서 벗어난다(8.5 m 에서 3~16 cm)')]),
        _card('키커 (모션캡처)', 'person', [
            _b('shot.kicker', '키커 세우기 · 도움닫기', tip='CMU 모션캡처 킥 클립(assets/mocap/cmu)을 캡슐 뼈대로 라이다 장면에 넣는다. 킥 버튼 → 도움닫기 → 발 접촉 시각에 공 출발'),
            _f('shot.runup', '도움닫기 시간', 0.2, 3.0, '%.1f s', 0.1, enable='shot.kicker', tip='킥 명령부터 발 접촉까지. 클립 길이보다 길면 클립 처음부터'),
            _f('shot.deceive', '몸 방향 속임 (sd)', 0, 30, '%.0f°', 1, enable='shot.kicker', tip='키커 몸·도움닫기 방향 = 슛 수평 방향 + N(0, sd). 0 이면 몸이 슛 방향을 그대로 가리킨다'),
            dict(t='row', items=[_f('shot.kicker_h_min', '키 최소', 1.4, 2.1, '%.2f m', 0.01, enable='shot.kicker', expand=True),
                                 _f('shot.kicker_h_max', '키 최대', 1.4, 2.1, '%.2f m', 0.01, enable='shot.kicker', expand=True)]),
            dict(t='choice', k='shot.kicker_clip', label='클립', opts=[['random', '무작위']] + [[n, n] for n in mocap.clip_names()], enable='shot.kicker'),
            dict(t='seg', k='shot.kicker_foot', label='차는 발', opts=[['random', '무작위'], ['right', '오른발'], ['left', '왼발']], enable='shot.kicker'),
            dict(t='note', text='공은 바닥에 놓고 시작한다. 모션캡처 발의 접촉 높이는 클립에 따라 다를 수 있다')]),
        _card('슛 생성', 'futbol', (
            [_b('shot.auto', '자동 연속 슛 (개발)', tip='켜면 공 배치 → 킥 → 정리를 끝없이 반복. 시험 모드는 슛 횟수만큼 자동')] if mode != 'test' else []) + [
            _i('shot.seed', '시드', 0, 2 ** 31 - 1),
            _b('shot.rand_seed', '재시작할 때마다 시드 랜덤'),
            _b('shot.fixed', '고정 표적', tip='끄면 아래 범위에서 슛마다 균일 추출'),
            _f('shot.y', '표적 y', -1.4, 1.4, '%+.2f m', 0.05, enable='shot.fixed', tip='+ 는 base_link 왼쪽(구역 1~6 쪽)'),
            _f('shot.h', '표적 높이 (바닥 위)', 0.11, 1.9, '%.2f m', 0.05, enable='shot.fixed'),
            _f('shot.speed', '고정 속도 (x 성분)', 5, 35, '%.1f m/s', 0.5, enable='shot.fixed'),
            dict(t='group', label='무작위 표적 범위', items=[
                _f('shot.y_min', 'y 최소', -1.4, 1.4, '%+.2f m', 0.05, enable='!shot.fixed'),
                _f('shot.y_max', 'y 최대', -1.4, 1.4, '%+.2f m', 0.05, enable='!shot.fixed'),
                _f('shot.h_min', '높이 최소', 0.11, 1.9, '%.2f m', 0.05, enable='!shot.fixed'),
                _f('shot.h_max', '높이 최대', 0.11, 1.9, '%.2f m', 0.05, enable='!shot.fixed')]),
            dict(t='choice', k='shot.mode', label='궤적', opts=[['fly', '직접 비행'], ['bounce', '한 번 바운드'], ['roll', '굴림']])]),
        _card('P1 배치 · 타이밍', 'stopwatch', [
            dict(t='note', text='공 중심 높이는 바닥 높이 + 공 반지름으로 자동 설정'),
            _f('shot.x0', 'P1 x', 7.5, 9.0, '%.2f m', 0.05, tip='실기 추적기는 x 7.5~9.0 에서 정지 관측 뒤 x<7.8 통과 시 추적 시작'),
            _f('shot.x0_jitter', 'P1 x 흔들림', 0, 0.3, '%.2f m', 0.01),
            _f('shot.y0_jitter', 'P1 y 흔들림', 0, 0.3, '%.2f m', 0.01),
            _f('shot.hold', 'P1 정지 시간', 0.3, 10, '%.1f s', 0.1, tip='실기 레코더 P1 판정(3프레임 이상)과 DIFOP 준비'),
            _f('shot.settle', '통과 뒤 대기', 0.3, 10, '%.1f s', 0.1, tip='레코더 2 s 타임아웃 + 리셋'),
            _f('shot.interval', '슛 간격', 0, 10, '%.1f s', 0.1),
            _f('shot.warmup', '첫 슛 전 준비', 0, 15, '%.1f s', 0.5)]),
    ]
    if dev:
        tab_shot = [dict(t='row', items=[
            dict(t='button', label='① 공 배치 (P)', icon=I['futbol'], action='place', expand=True),
            dict(t='button', label='② 킥 (K)', icon=I['play'], action='kick', primary=True, expand=True),
            dict(t='button', label='치우기 (X)', icon=I['stop'], action='abort', expand=True)]),
            dict(t='note', text='수동: 배치 → 킥. 자동 연속(A)을 켜면 배치·킥·정리를 반복'),
            _card('현재 슛', 'info', [dict(t='info', id='shot')], 'muted')] + tab_shot
    tab_keeper = [
        _card('키퍼 명령', 'gauge', [
            dict(t='choice', k='keeper.source', label='명령 출처', radio=True, opts=[[k, v] for k, v in SOURCE_KO.items()],
                 tip='ROS: /robokeeper/infer/target_angle_deg (실기 MLP). 이상: 정답 구역 대표각을 지연 뒤 명령'),
            _f('keeper.ideal_delay', '이상 응답 지연', 0, 1.0, '%.3f s', 0.005, tip='출발 → 명령까지 (실기 MLP 첫 명령 0.11~0.17 s)'),
            _i('keeper.ideal_err', '이상 응답 구역 오차', -2, 2, slider=True)]),
        _card('응답 모델 (MD1K + 20:1)', 'robot', [
            _f('keeper.dead_time', '데드타임', 0, 0.2, '%.3f s', 0.001),
            _f('keeper.v_max', '최고 각속도', 100, 1500, '%.0f °/s', 10),
            _f('keeper.a_max', '최고 각가속도', 1000, 30000, '%.0f °/s²', 100),
            dict(t='note', text='실측(무부하 ±80°): 첫 움직임 29 ms, 목표 통과 265 ms, 오버슈트 3.5°. 기본값은 이를 재현하는 임시값')]),
        _card('키퍼 각도 사이클', 'rotate', [
            _f('keeper.limit', '목표각 한계 (±)', 30, ACCEPT_DEG, '%.1f°', 0.5,
               tip=f'기본 목표각 한계와 최대 몸통 회전각은 ±{ACCEPT_DEG:g}°'),
            dict(t='seg', k='keeper.over_limit', label=KEY_KO['over_limit'], opts=[['fault', 'FAULT'], ['clamp', '클램프']],
                 tip=f'구역 1·12는 ±{ACCEPT_DEG:g}°로 명령한다. 이 범위를 넘는 명령은 FAULT 처리하거나 목표각 한계로 클램프한다'),
            _f('keeper.recovery_s', '마지막 명령 뒤 복귀 대기', 0, 5, '%.1f s', 0.1, tip='recovery_duration_s. DEFEND 유지 시간'),
            _f('keeper.settle_s', '0° 정착 → IDLE', 0, 5, '%.1f s', 0.1, tip='idle_duration_s'),
            _f('keeper.tolerance', '정착 허용 오차', 0.2, 5, '%.1f°', 0.1),
            dict(t='row', items=[_i('keeper.target_rpm', '방어 RPM', 50, 3000, expand=True), _i('keeper.return_rpm', '복귀 RPM', 50, 3000, expand=True)]),
            dict(t='note', text='복귀 속도 = 최고 각속도 × 복귀 RPM / 방어 RPM. 전이 판정은 실기 피드백 폴링(50 Hz) 틱')]),
    ]
    tab_sensor = [
        _card('Airy 모델', 'wifi', [
            dict(t='choice', k='sensor.ball_response', label='공 반환 방식', opts=[
                ['auto', '자동 (기존 설정)'], ['raycast', '광선 추적'],
                ['empirical', '실측 보정'], ['kick_v2', '킥 직후 보정 v2 (실험)'],
                ['kick_v3', '킥 직후 세로폭 보정 v3 (실험)']],
                tip='자동은 환경 변수 또는 기존 실측 설정을 따릅니다. 보정은 둘레 69 cm, 바닥 0 m 전용'),
            _b('sensor.empirical_ball', '자동 모드 실측 보정', tip='둘레 69 cm, 바닥 0 m 전용. 정지·비행 중 공의 빔별 반환 보정'),
            _f('sensor.beam_div', '빔 발산 반각', 0, 0.6, '%.2f°', 0.01, tip='서브레이 원뿔 반각. strongest 반환 선택'),
            _i('sensor.n_sub', '서브레이 수', 1, 13, slider=True),
            _f('sensor.range_noise', '거리 잡음 σ', 0, 0.05, '%.3f m', 0.001),
            dict(t='choice', k='sensor.chunk', label='청크 (블록)', opts=[[15, '15 (60 fps)'], [30, '30 (77 fps)'], [60, '60 (89 fps)']],
                 tip='움직이는 물체를 몇 블록마다 다시 놓는지. 작을수록 정확, 느림'),
            _f('sensor.dropout_deg', '입사각 컷', 60, 90, '%.0f°', 1)]),
        _card('타이밍 (bag 측정)', 'stopwatch', [
            dict(t='choice', k='sensor.timing_profile', label='측정 조건', opts=[
                ['historical_20261110', '11/10 기록 · 결손 포함'],
                ['recent_20261201', '12/01 기록 · 타이밍 측정']],
                 tip='비교할 실기 기록과 같은 날짜의 조건을 선택'),
            _b('sensor.timing', '측정 타이밍 변동 적용', tip='선택한 기록의 헤더 흔들림과 수신 지연 분포를 적용'),
            dict(t='note', text='12/01 기록은 원시 점군 결손 미측정으로 결손을 생략한 조건. 끄면 변동 없이 선택 조건의 평균 지연 적용')]),
        _card('발행 (고장 주입)', 'bolt', [
            _b('sensor.lidar1', 'lidar1 발행'),
            _b('sensor.lidar2', 'lidar2 발행'),
            dict(t='note', text='끄면 그 센서 점군을 내보내지 않음 (실기 타이밍 모니터가 stale 로 판정하는지 확인)')], 'warn'),
    ] + ([_card('센서 정보', 'info', [dict(t='info', id='engine')], 'muted')] if dev else [])
    tab_scene = [
        _card('골대 · 몸통', 'cube', [
            _f('scene.goal_x', '골대 기둥 x', -0.5, 0.5, '%+.2f m', 0.01, tip='골라인은 x = 0 (실기 규약). 기둥은 그 뒤'),
            _f('scene.goal_width', '골 폭', 2.0, 4.0, '%.2f m', 0.01),
            _f('scene.goal_height', '골 높이', 1.5, 2.5, '%.2f m', 0.01),
            _f('scene.goal_depth', '골 깊이 (뒤로)', 0.5, 3.0, '%.2f m', 0.05),
            _f('scene.body_front_x', '키퍼 앞면 X', -0.5, 0.5, '%+.2f m', 0.01, tip='라이다 TF 기준으로 필드 방향이 +X입니다.'),
            _f('scene.body_depth', '키퍼 두께', 0.005, 0.4, '%.3f m', 0.005),
            _f('scene.body_width', '몸통 폭', 0.3, 1.0, '%.2f m', 0.01),
            _f('scene.body_length', '몸통 길이', 1.5, 3.0, '%.2f m', 0.01),
            _f('scene.pivot_height', '피벗 높이', 0.1, 0.6, '%.2f m', 0.01),
            _f('scene.ball_radius', '공 반지름', 0.05, 0.15, '%.3f m', 0.001)]),
        _card('실내', 'house', [
            _f('scene.floor_z', '바닥 z (base_link)', -0.5, 0.0, '%.2f m', 0.01, tip='기본 0 m: 라이다 빔 발사 원점이 바닥 위 5 cm. 바닥을 바꾸면 센서와의 상대 높이도 달라짐'),
            _f('scene.wall_y', '측벽 |y|', 2.0, 8.0, '%.1f m', 0.1),
            _f('scene.ceiling_z', '천장 z', 2.0, 6.0, '%.1f m', 0.1),
            _f('scene.wall_front_x', '전방 벽 x', 9.5, 20.0, '%.1f m', 0.1),
            _b('scene.platform', '전방 단 (링 0 가림 재현)', tip='x 1.6~2.3, z 0.094 수평판. lidar2 는 무시'),
            _b('scene.rails', '골대 앞 바닥 레일', tip='bag 에서 x 0~1.8, y ±1.5 에 보이던 고반사 바')]),
    ]
    tab_ros = [
        _card('ROS 2', 'plug', [
            _b('ros.enabled', '/lidar1, /lidar2 점군 발행', tip='켜면 실시간 페이싱(헤더 + 117 ms 발행). 끄면 화면 속도로만 진행'),
            _b('ros.difop', 'DIFOP 패킷 1 Hz (레코더 준비 검사)'),
            _b('ros.wait_ready', '킥 전 레코더 P1 포착 대기'),
            _f('ros.ready_timeout', 'P1 포착 대기 한도', 0, 20, '%.0f s', 1, enable='ros.wait_ready')]),
        _card('실기 스택', 'terminal', [
            _b('ros.stack', '시작할 때 실기 스택 자동 실행', tip='launch/sim_stack.launch.py infer:=true (TF·교차 발행·타이밍 모니터·인지·레코더·MLP)'),
            dict(t='seg', k='ros.publish_mode', label='MLP 발행 모드', opts=[['active', 'active (키퍼 조종)'], ['shadow', 'shadow (관찰만)']])] +
              ([dict(t='row', items=[dict(t='button', label='스택 시작', icon=I['play'], action='stack_start', expand=True),
                                     dict(t='button', label='스택 종료', icon=I['stop'], action='stack_stop', expand=True)]),
                dict(t='info', id='stack')] if dev else [])),
    ]
    tab_view = [
        _card('표시', 'eye', [
            dict(t='row', items=[_b('view.lidar1', 'lidar1 점군', expand=True), _b('view.lidar2', 'lidar2 점군', expand=True)]),
            dict(t='seg', k='view.point_color', label='점 색', opts=[[0, '세기'], [1, '센서'], [2, '정답 라벨']]),
            _f('view.point_size', '점 크기', 1, 6, '%.0f px', 1),
            _b('view.ball_pts', '공에 맞은 점 강조'),
            _b('view.zones', '12구역 선 · 골문 틀'),
            _b('view.zone_fill', '구역 채움 (정답 초록 · 현재 지령 보라)' if mode == 'p2' else '구역 채움 (정답 초록 · 명령 보라)'),
            _b('view.trail', '공 궤적'),
            _b('view.cross', '통과 예정점'),
            _b('view.body', '키퍼 몸통'),
            _b('view.kicker', '키커 뼈대'),
            _b('view.walls', '벽'),
            _b('view.ceiling', '천장'),
            _b('view.labels', '3D 라벨'),
            _b('view.legend', '범례'),
            _b('view.follow', '공 따라가기 (F)'),
            dict(t='presets')]),
        _card('화면', 'sliders', [
            _b('view.reduce_motion', '움직임 줄이기'),
            _b('view.ui_zoom_auto', 'UI 배율 자동'),
            _f('view.ui_zoom', 'UI 배율', 0.7, 2.0, '%.2f', 0.05, enable='!view.ui_zoom_auto'),
            dict(t='button', label='처음 사용 안내', icon=I['info'], action='onboarding')]),
    ]
    tab_save = [
        _card('결과', 'floppy', [
            dict(t='note', text='시험 결과: ~/RoboKeeperSim_results/experiments/gui/<실행>/ (report.md · result.json · shots.csv · scenario.yaml)'),
            dict(t='note', text='회귀: ~/RoboKeeperSim_results/experiments/regress/<실행>/report.md'),
            dict(t='row', items=[dict(t='button', label='결과 폴더', icon=I['folder'], action='open_results', expand=True),
                                 dict(t='button', label='시나리오 폴더', icon=I['folder'], action='open_scenarios', expand=True)]),
            dict(t='info', id='results')]),
        _card('토픽 기록', 'terminal', [
            dict(t='note', text='ROS 발행 중이면 정답(/ground_truth/*)·이벤트(/sim/events)·MLP 상태를 세션 폴더의 topics.jsonl 로 남긴다 (시험 모드)')]),
    ]
    if mode == 'p2' and dev:
        evaluation = be.p2.evaluate
        cards = [
            _card('고정 모델 평가' if evaluation else '실시간 PPO 학습', 'bullseye', [
                dict(t='info', id='progress'),
                dict(t='button', label='평가 종료' if evaluation else '저장하고 종료',
                     icon=I['house'] if evaluation else I['floppy'], action='home')]),
            _card('첫 이동 스캔과 연속 지령', 'gauge', [
                dict(t='info', id='accuracy'),
                dict(t='note', text='공이 처음 움직인 스캔에서 구역을 맞혔는지 봅니다. 이동 전 출력, 지연, 누락은 오답으로 셉니다.')]),
            _card('비행 중 공 인지 · GT 대조', 'eye', [
                dict(t='info', id='perception'),
                dict(t='note', text='대표점은 공 확률이 가장 높은 점입니다. 킥 전 공 점을 고르면 실패로 셉니다.')]),
            _card('채점 기준', 'flag', [
                dict(t='note', text='ROI 점군에서 움직임을 감지하면 매 스캔마다 지령을 냅니다. 초록은 정답, 보라는 최신 지령입니다. 가상 모터만 회전하며 차단 여부는 채점하지 않습니다.'),
                dict(t='note', text='첫 이동부터 정답은 +10, +8, +6, +4, +2, 이후 +1점입니다. 오답은 해당 점수의 절반을 잃습니다.'),
                dict(t='note', text='이동 전 지령은 −5점입니다. 구역을 크게 바꿀수록 감점이 커지며 전부 맞히면 +5점입니다.')])]
        return [dict(id='p2', label='연속 지령 평가' if evaluation else '연속 지령 학습', icon=I['bolt'], cards=cards),
                dict(id='view', label='보기', icon=I['eye'], cards=tab_view)]
    out = [dict(id='shot', label='슛', icon=I['futbol'], cards=tab_shot),
           dict(id='keeper', label='키퍼', icon=I['robot'], cards=tab_keeper),
           dict(id='sensor', label='센서', icon=I['wifi'], cards=tab_sensor),
           dict(id='scene', label='장면', icon=I['cube'], cards=tab_scene),
           dict(id='ros', label='ROS', icon=I['plug'], cards=tab_ros)]
    if mode == 'test':
        out.append(dict(id='test', label='시험', icon=I['clipboard'], cards=tab_test(be)))
    if dev:
        out.append(dict(id='view', label='보기', icon=I['eye'], cards=tab_view))
        out.append(dict(id='save', label='저장', icon=I['floppy'], cards=tab_save))
    return out


def tab_test(be):
    crit = []
    for k, (label, dflt, is_int, ros_only) in CRITERIA.items():
        num = dict(t='num', k=f'test.crit.{k}', min=0, max=10000, step=1 if is_int else 0.01, enable=f'test.crit_on.{k}', w=110)
        crit.append(dict(t='row', items=[_b(f'test.crit_on.{k}', label, expand=True), num]))
    faults = []
    for i, _ in enumerate(be.test.get('faults') or []):
        faults.append(dict(t='row', items=[
            dict(t='choice', k=f'test.faults.{i}.sensor', opts=[['lidar1', 'lidar1'], ['lidar2', 'lidar2']], w=110),
            dict(t='num', k=f'test.faults.{i}.t0', min=0, max=1000, step=1, suffix='번', w=90),
            dict(t='note', text='~'),
            dict(t='num', k=f'test.faults.{i}.t1', min=0, max=1000, step=1, suffix='번', w=90),
            dict(t='button', label='', icon=I['trash'], action='fault_del', arg=i, w=40)]))
    return [
        _card('시험 정보', 'clipboard', [
            dict(t='text', k='test.name', label='이름'),
            dict(t='text', k='test.description', label='설명'),
            _i('test.n', '슛 횟수', 1, 500),
            dict(t='note', text='슛 횟수만큼 자동으로 쏘고 끝나면 리포트. 도중에 "시험 종료"를 누르면 참고용 결과')]),
        _card('판정 기준', 'check', [dict(t='note', text='값은 예시입니다. 요구사항에 맞춰 조정하세요. (ROS) 표시는 ROS 연동일 때만 판정')] + crit, 'ok'),
        _card('센서 고장 주입', 'bolt', faults + [
            dict(t='button', label='고장 추가', icon=I['plus'], action='fault_add'),
            dict(t='note', text='슛 번호 구간(t0 ≤ 번호 < t1) 동안 해당 센서 점군을 발행하지 않음')], 'warn'),
    ]


def values(be):
    out = {}
    for g, d in be.cond.items():
        for k, v in d.items():
            out[f'{g}.{k}'] = v
    for k, dflt in VIEW_LISTS.items():
        out[f'view.{k}'] = list(be.view.get(k, dflt))
    out['quick'] = [] if getattr(be, 'p2', None) is not None else [q[0] for q in QUICK]
    for k, v in be.view.items():
        out[f'view.{k}'] = v
    out['view.ui_zoom_auto'] = be.view.get('ui_zoom', 0.0) <= 0
    t = be.test
    out['test.name'] = t.get('name', '')
    out['test.description'] = t.get('description', '')
    out['test.n'] = int(t.get('n', 10))
    crit = t.get('criteria') or {}
    for k in CRITERIA:
        out[f'test.crit_on.{k}'] = k in crit
        out[f'test.crit.{k}'] = crit.get(k, CRITERIA_DEFAULT_VALUE[k])
    for i, f in enumerate(t.get('faults') or []):
        out[f'test.faults.{i}.sensor'] = f.get('sensor', 'lidar1')
        out[f'test.faults.{i}.t0'] = float(f.get('t0', 0))
        out[f'test.faults.{i}.t1'] = float(f.get('t1', 0))
    out['regress.ros'] = be.regress_ros
    return out


def _coerce(cur, v):
    if isinstance(cur, bool):
        return bool(v)
    if isinstance(cur, int):
        return int(round(float(v)))
    if isinstance(cur, float):
        return float(v)
    return v


def set_value(be, key, v):
    """값 키 하나 반영. 반환: 'cond'|'live'|'view'|'test'|None (어떤 묶음이 바뀌었는지)."""
    g, _, k = key.partition('.')
    if g in be.cond:
        if k not in be.cond[g]:
            return None
        be.cond[g][k] = _coerce(be.cond[g][k], v)
        if g == 'shot' and k in ('speed_min', 'speed_max', 'y_min', 'y_max', 'h_min', 'h_max'):
            a, b_ = k.replace('_max', '_min'), k.replace('_min', '_max')
            if be.cond[g][a] > be.cond[g][b_]:
                be.cond[g][a if k == b_ else b_] = be.cond[g][k]
        return 'live' if (g in LIVE_GROUPS or (g, k) in LIVE_KEYS) else 'cond'
    if g == 'view':
        if k == 'ui_zoom_auto':
            if v:
                be.view['ui_zoom'] = 0.0
            return 'view'
        if k in VIEW_LISTS:
            be.view[k] = list(v)
        else:
            be.view[k] = _coerce(VIEW_DEFAULT.get(k, v), v) if k in VIEW_DEFAULT else v
        return 'view'
    if g == 'test':
        _set_test(be, k, v)
        return 'test'
    if g == 'regress' and k == 'ros':
        be.regress_ros = bool(v)
        return 'view'
    return None


def _set_test(be, name, v):
    t = be.test
    if name in ('name', 'description'):
        t[name] = str(v)
    elif name == 'n':
        t['n'] = max(1, int(round(float(v))))
    elif name.startswith('crit_on.'):
        k = name.split('.', 1)[1]
        crit = t.setdefault('criteria', {})
        if v:
            crit.setdefault(k, CRITERIA_DEFAULT_VALUE[k])
        else:
            crit.pop(k, None)
    elif name.startswith('crit.'):
        k = name.split('.', 1)[1]
        crit = t.setdefault('criteria', {})
        if k in crit:
            crit[k] = int(round(float(v))) if k in INT_CRITERIA else float(v)
    elif name.startswith('faults.'):
        _, i, f = name.split('.')
        faults = t.setdefault('faults', [])
        i = int(i)
        if i < len(faults):
            faults[i][f] = str(v) if f == 'sensor' else float(v)


def summary_rows(be, mode_sel):
    from .response_mode import response_mode
    c = be.cond
    s, k, se, sc, r = c['shot'], c['keeper'], c['sensor'], c['scene'], c['ros']
    lvs = ('무작위 수준(' + '/'.join(SP.LEVELS[k]['ko'].split(' ')[0] for k in SP.LEVEL_ORDER if s.get('lv_' + k, True)) + ')') if s['level'] == 'random' else SP.LEVELS[s['level']]['ko']
    sps = ('무작위 회전(' + '/'.join(SP.SPINS[k]['ko'].split(' ')[0] for k in SP.SPIN_ORDER if s.get('sp_' + k, True)) + ')') if s['spin'] == 'random' else SP.SPINS[s['spin']]['ko']
    tgt = (f'고정 y {s["y"]:+.2f} h {s["h"]:.2f} {s["speed"]:.0f} m/s · {sps}' if s['fixed']
           else f'무작위 y {s["y_min"]:+.2f}~{s["y_max"]:+.2f} · h {s["h_min"]:.2f}~{s["h_max"]:.2f} · {lvs} · {sps}')
    rows = [['futbol', '슛', f'{tgt} · {MODE_KO.get(s["mode"], s["mode"])} · P1 {s["x0"]:.1f} m 정지 {s["hold"]:.1f} s · 시드 {"랜덤" if s["rand_seed"] else s["seed"]}'],
            ['robot', '키퍼', f'{SOURCE_KO.get(k["source"], k["source"])}' + (f' · 지연 {k["ideal_delay"]:.3f} s' if k['source'] in ('ideal', 'auto') else '')
             + f' · 데드타임 {k["dead_time"] * 1e3:.0f} ms · {k["v_max"]:.0f} °/s · ±{k["limit"]:g}° · 복귀 +{k["recovery_s"]:g} s'],
            ['wifi', '센서', f'발산 {se["beam_div"]:.2f}° × {se["n_sub"]} · 잡음 {se["range_noise"] * 100:.1f} cm · 청크 {se["chunk"]} · bag 타이밍 {"켬" if se["timing"] else "끔"}'
             + {'empirical': ' · 실측 공 점군', 'kick_v2': ' · 킥 보정 v2',
                'kick_v3': ' · 킥 세로폭 보정 v3'}.get(response_mode(se), '')
             + ('' if se['lidar1'] and se['lidar2'] else ' · 발행 ' + ('lidar1 ' if se['lidar1'] else '') + ('lidar2' if se['lidar2'] else ''))],
            ['cube', '장면', f'바닥 {sc["floor_z"]:+.2f} · 골 {sc["goal_width"]:.2f}×{sc["goal_height"]:.2f} (깊이 {sc["goal_depth"]:.1f}) · 몸통 {sc["body_width"]:.2f}×{sc["body_length"]:.2f} 피벗 {sc["pivot_height"]:.2f}'],
            ['plug', 'ROS', ('발행 켬' + (' · 실기 스택 자동 (' + r['publish_mode'] + ')' if r['stack'] else '') + (' · P1 포착 대기' if r['wait_ready'] else '')) if r['enabled'] else '발행 끔 (단독)']]
    if mode_sel == 'test':
        t = be.test
        rows.append(['stopwatch', '시험', f'슛 {t.get("n", 10)}회 · 기준 {len(t.get("criteria") or {})}개 · 고장 {len(t.get("faults") or [])}건'])
    return rows


def change_labels(changes):
    return [f'{GROUP_KO.get(g, g)} {KEY_KO.get(k, k)}' for g, k in changes]


def mode_state(be):
    from .session import list_scenarios, is_regress_yaml
    building = be.building
    out = {'type': 'mode', 'mode': be.mode, 'mode_sel': be.mode_sel, 'prev_mode': be.prev_mode, 'mode_ko': MODE_KO_ALL,
           'robot_ready': True, 'robot_busy': False, 'building': building, 'ros': be.ros_available, 'ros_domain': be.ros_domain,
           'presets': [[n, d] for n, d, _ in PRESETS], 'summary': summary_rows(be, be.mode_sel), 'changes': change_labels(be.changes()),
           'changed_keys': [f'{g}.{k}' for g, k in be.changes()], 'build_stage': list(be.build_stage) if building else None,
           'test_name': be.test.get('name', '')}
    s = be.session
    if s is not None:
        out['session'] = {'name': s.test.get('name', ''), 'duration': float(s.n), 'done': s.done,
                          'ok': bool(s.result['ok']) if s.result else None, 'n_iv': int(s.met.result().get('manual', 0)), 'progress': s.progress()}
    r = be.test_result
    if r is not None:
        m = r['metrics']
        out['result'] = {
            'ok': bool(r['ok']), 'name': r['scenario']['name'], 'reason': r['reason'], 'complete': bool(r['complete']),
            'dir': r['dir'], 'sim_time': m.get('sim_time_s'),
            'rows': [[CRITERIA_KO.get(k, k), str(w), '-' if g is None else str(g), st] for k, w, g, st in r['rows']],
            'metrics': (f'슛 {m["n_shots"]} · 차단 {m["blocked"]} · 구역 일치 {m["zone_ok"]} · 첫 명령 평균 {m["first_cmd_mean"]} s · '
                        f'공 점수 {m["ball_pts_mean"]} · P1 {m["p1_ready"]} · 수동 개입 {m["manual"]}회'),
            'interventions': int(m.get('manual') or 0)}
        out['result_new'] = be.result_new
        be.result_new = False
    if be.mode_sel == 'regress' or be.mode == 'regress' or be.regress is not None:
        sc = []
        for f in list_scenarios():
            if not is_regress_yaml(f):
                continue
            info_ = be.scenario_info(f)
            sc.append({'path': f, 'name': info_.get('name') or os.path.basename(f), 'desc': info_.get('description') or '',
                       'duration': info_.get('n'), 'user': False, 'sel': be.regress_sel.get(f, True)})
        out['scenarios'] = sc
        rr = be.regress
        if rr is not None:
            done = sum(r_[1] in ('PASS', 'FAIL') for r_ in rr.rows)
            errs = [ln for ln in rr.lines if 'Error' in ln or 'Traceback' in ln]
            out['regress'] = {'running': rr.running, 'done': done, 'total': len(rr.files), 'elapsed': round(time.time() - rr.t0),
                              'rows': [list(r_) for r_ in rr.rows], 'npass': sum(r_[1] == 'PASS' for r_ in rr.rows), 'code': rr.code,
                              'report': rr.report, 'out': rr.out, 'err': errs[-1][:200] if errs else ''}
    return out


def info(be):
    if getattr(be, 'p2', None) is not None:
        p = be.p2.status()
        progress = [f"학습 누적 {p['shots']}슛 · 업데이트 {p['updates']}회",
                    f"이번 실행 {p['count']}슛 · " + ('8슛마다 자동 저장' if p['training'] else '모델 고정')]
        if getattr(be, '_learner', None) is not None:
            from tools.train_monitor import INTERVAL, VALIDATION_SHOTS
            if be.p2.evaluate:
                progress.append(f"자동 검증 {p['count']}/{VALIDATION_SHOTS}슛 · 종료 후 학습 재개")
            else:
                progress.append(f"다음 검증까지 {INTERVAL - p['shots'] % INTERVAL}슛 · 성능 정체 시 자동 종료")
        d = be.p2.diagnostics()
        return dict(progress=progress, accuracy=[
            f"최근 {p['n']}슛 · 첫 이동 스캔 정답률 {p['accuracy']}",
            f"스캔 정답률 {p['scan_accuracy']} · 슛당 변경 {p['changes']:.1f}회",
            f"이동 후 스캔 지령 출력률 {p['emit_rate']}",
            f"이동 전 {p['early']}슛 · 지연 {p['late']}슛 · 누락 {p['missing']}슛"],
            perception=[
            f"킥 후 공 점 검출 {d['detected']}/{d['scans']}스캔 · ROI 누락 {d['roi_misses']}",
            f"대표점 일치 {d['top']}/{d['scans']} · 공 점 검출 {d['tp']}/{d['raw']}",
            f"공 이외의 점을 공으로 판정 {d['fp']}점",
            f"p95 전처리 {d['roi_ms']:.2f} ms · 추론 포함 {d['predict_ms']:.2f} ms"])
    out = {}
    eng = be.engine
    if eng is not None:
        s1 = eng.sensors['lidar1']
        out['engine'] = [f'백엔드 {s1.backend} · 청크 {s1.chunk_blocks} 블록 · 서브레이 {s1.n_sub} · 발산 {np.degrees(s1.beam_div):.2f}°',
                         f'프레임 계산 {be.frame_ms:.1f} ms (평균) · 심 {eng.t:.1f} s',
                         f'타이밍 모델 {"켬" if eng.timing.enabled else "끔"} · 위상 {eng.phase["lidar2"] * 1e3:.2f} ms']
    seq = be.seq
    if seq is not None:
        st = seq.status()
        sh = st.get('shot')
        if sh:
            l1 = f'#{sh["id"]} 표적 y {sh["y"]:+.2f} h {sh["h"]:.2f} · {sh["speed"]:.1f} m/s → 정답 구역 {sh["gt_zone"]} ({sh["gt_angle"]:+.1f}°)'
            l2 = (f'통과 키퍼 {sh["keeper_at_cross"]:+.1f}° · {"차단" if sh["blocked"] else "실점"} · 여유 {sh["clearance"]:+.3f} m'
                  if sh.get('keeper_at_cross') is not None else f'{st["phase_ko"]}' + (f' · 통과 예정 t {sh["t_cross"]:.2f}' if sh.get('t_cross') else ''))
            l3 = (f'명령 {sh["n_cmd"]}회 · 첫 명령 {sh["first_cmd_s"]:.3f} s · 구역 {sh["zone_cmd"]}' if sh.get('n_cmd') else '명령 없음') + f' · 출처 {st["src_ko"]}'
            out['shot'] = [l1, l2, l3]
        else:
            out['shot'] = [st['phase_ko'] + (f' · 완료 {st["n_done"]}' if st['n_done'] else ''), f'출처 {st["src_ko"]}']
    out['stack'] = be.stack_lines()
    out['results'] = be.results_lines()
    return out
