"""GPU entity fixtures; production physics, engine and scan times are used."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rk_sim.ball import BallParams
from rk_sim.engine import Engine
from rk_sim.keeper import KeeperModel
from rk_sim.timing import TimingModel
from rk_sim.world import WorldTimeline

ROOT = Path(__file__).resolve().parents[1]


def airy_types():
    tree = ast.parse((ROOT/'rk_sim/airy.py').read_text())
    wanted = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in ('AiryPattern', 'AiryFrame'):
            wanted.append(node)
        elif isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in ('N_RINGS', 'POINT_DTYPE') for t in node.targets):
            wanted.append(node)
    from rk_sim.airy_geometry import BLOCK_S, load_calibration, ray_table
    namespace = dict(np=np, BLOCK_S=BLOCK_S, load_calibration=load_calibration, ray_table=ray_table)
    exec(compile(ast.Module(body=wanted, type_ignores=[]), 'production Airy types', 'exec'), namespace)
    return namespace['AiryPattern'], namespace['AiryFrame']


class Scene:
    def __init__(self):
        self.p = dict(floor_z=-.21, goal_x=-.1, body_x=-.3, body_width=.55,
                      body_depth=.2, body_length=2.3, pivot_height=.26,
                      ball_radius=.105, wall_front_x=12.3)
        self.pivot = np.array([-.3, 0., .05])
        self.ball_center = None
        self.kicker_pose = None
        self.set_keeper_angle(0.)

    def set_keeper_angle(self, angle):
        self.keeper_angle = angle
        a = np.radians(-angle)
        self.T_body = np.eye(4)
        self.T_body[:3, :3] = [[1., 0., 0.], [0., np.cos(a), -np.sin(a)], [0., np.sin(a), np.cos(a)]]

    def set_ball(self, position):
        self.ball_center = np.array(position)

    def hide_ball(self):
        self.ball_center = None

    def hide_kicker(self):
        self.kicker_pose = None

    def ensure_kicker(self, radius):
        pass

    def set_kicker_pose(self, pose):
        self.kicker_pose = np.asarray(pose)


class Sensor:
    def __init__(self, key, engine, chunk=15):
        Pattern, self.Frame = airy_types()
        self.p = Pattern(ROOT/'config/airy_pattern.npz', key)
        self.key, self.engine = key, engine
        self.samples = []
        blocks = np.flatnonzero(self.p.valid_mask().any(axis=1))
        self.mid = []
        for run in np.split(blocks, np.flatnonzero(np.diff(blocks) > 1) + 1):
            for start in range(run[0], run[-1] + 1, chunk):
                self.mid.append((start + min(start+chunk, run[-1]+1)-1) * .5 * self.p.block_dt)

    def capture(self, t0, scene_update):
        for mid in self.mid:
            t = t0 + mid
            scene_update(t)
            self.samples.append((t, self.engine.scene.keeper_angle))
        frame = self.Frame(1 if self.key == 'lidar1' else 2, 'airy_link', t0, self.p.n_blocks)
        frame.timestamp[:] = t0 + self.p.block_times()[:, None]
        return frame


def engine(profile='historical_20261110', seed=1):
    # Skip only Engine.__init__'s GPU allocations, not its production methods.
    e = Engine.__new__(Engine)
    e.scene = Scene()
    e.keeper = KeeperModel()
    e.ball_params = BallParams()
    e.events = []
    e.net_x = -1.1
    e.before_observation = None
    e._world = WorldTimeline(e.keeper, e.ball_params, e._collide_body, e._retire_ball)
    e.kicker = None
    e.kicker_t0, e.kicker_c0, e._kicker_frame = None, 0., -1
    e._kicker_times, e._kicker_states = [0.], [(None, None, 0.)]
    e.timing = TimingModel(profile=profile, seed=seed)
    e.period = e.timing.period
    e.next_frame = dict(lidar1=0., lidar2=e.timing.phase)
    e.sensors = {k: Sensor(k, e) for k in e.next_frame}
    return e
