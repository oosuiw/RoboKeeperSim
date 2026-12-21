"""Opt-in real GPU checks: RKSIM_GPU_TESTS=1 python3 -m pytest tests/test_airy_gpu.py."""
import os
from pathlib import Path
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get('RKSIM_GPU_TESTS') != '1', reason='Explicit GPU run required')
ROOT = Path(__file__).resolve().parents[1]


def test_cad_upper_bore_and_front_stay_fixed_in_lidar_frame():
    from rk_sim.engine import Engine
    engine = Engine(ROOT/'config/airy_pattern.npz', timing_enabled=False)
    try:
        scene = engine.scene
        vertices, _ = scene.geoms['body']
        # The upper Ø35 mm bore is centered on the local X axis.
        rim = vertices[np.isclose(np.linalg.norm(vertices[:, 1:], axis=1), .0175)]
        assert len(rim) >= 16
        for angle in (-75., 0., 75.):
            scene.set_keeper_angle(angle)
            rotation, pivot = scene.T_body[:3, :3], scene.T_body[:3, 3]
            np.testing.assert_allclose((rim @ rotation.T + pivot).mean(axis=0),
                                       [.0825, 0., scene.p['floor_z'] + .26], atol=1e-6)
            world = vertices @ rotation.T + pivot
            assert world[:, 0].max() == pytest.approx(.10)
            assert world[:, 0].min() == pytest.approx(.065)
    finally:
        engine.destroy()


@pytest.mark.parametrize('backend', ['python', 'cpp'])
def test_default_floor_ball_at_8p5m_is_seen_with_5cm_optical_height(backend):
    from rk_sim.engine import Engine
    from rk_sim.scene import BALL
    engine = Engine(ROOT/'config/airy_pattern.npz', sensor_kw=dict(backend=backend), timing_enabled=False)
    try:
        floor = engine.scene.p['floor_z']
        radius = engine.scene.p['ball_radius']
        assert floor == 0.
        assert radius == pytest.approx(.69 / (2 * np.pi))
        assert engine.ball_params.radius == radius
        center = np.array([8.5, 0., floor + radius])
        engine.place_ball(center)
        from rk_sim.airy_geometry import RZ_M
        for sensor in engine.sensors.values():
            nominal = sensor.T_bs @ [0., 0., RZ_M, 1.]
            assert nominal[2] - floor == pytest.approx(.05, abs=1e-12)
        for _ in range(4):
            _, frame = engine.step_to_next_frame()
            ball = frame.entity == BALL
            assert ball.any(), 'A grounded 8.5m ball disappeared from the default scene'
            assert frame.hit[ball].all()
            assert np.all((frame.distance[ball] > 8.2) & (frame.distance[ball] < 8.8))
            np.testing.assert_allclose(engine.scene.ball_center, center)
        assert engine.scene.pivot[2] - floor == pytest.approx(engine.scene.p['pivot_height'])
    finally:
        engine.destroy()


@pytest.mark.parametrize('key', ['lidar1','lidar2'])
@pytest.mark.parametrize('backend', ['python','cpp'])
def test_gpu_uses_sdk_optical_origin_and_direction_against_known_plane(key,backend):
    from rk_sim import airy,rgl
    from rk_sim.airy_geometry import sdk_points
    rgl.configure_logging()
    p=airy.AiryPattern(ROOT/'config/airy_pattern.npz',key)
    # Front plane x=3, large enough for selected near-axis rays.
    mesh=rgl.Mesh(np.array([[3.,-50.,-50.],[3.,50.,-50.],[3.,50.,50.],[3.,-50.,50.]]),
                  np.array([[0,2,1],[0,3,2]]))
    entity=rgl.Entity(mesh,entity_id=6)
    sensor=airy.AirySensor(p,np.eye(4),int(key[-1]),f'airy{key[-1]}_link',backend=backend,
                          range_noise_sd=0.,beam_div_deg=0.,dropout_incident_deg=180.)
    try:
        frame=sensor.capture(10.)
        selected=p.valid_mask() & (p.dir[...,0]>.8)
        expected_range=(3.-p.origins[...,0])/p.dir[...,0]
        assert selected.sum()>3000 and frame.hit[selected].all()
        xyz,distance,_=sdk_points(expected_range,p.azimuth_units,p.calibration)
        # Float32 GPU tracing can cross one 5mm quantization boundary.
        error=abs(frame.distance[selected]-distance[selected])
        assert error.max()<=.00501 and (error>1e-6).mean()<.005
        np.testing.assert_allclose(frame.xyz[selected,0],3.,atol=.0026)
        np.testing.assert_array_equal(frame.ring[0],p.ring_order)
        from rk_sim.airy_geometry import CHANNEL_US
        np.testing.assert_allclose(frame.timestamp[0]-10.,CHANNEL_US.astype(float)/1e6,atol=1e-14)
    finally:
        sensor.destroy();entity.destroy();mesh.destroy()


@pytest.mark.parametrize('key', ['lidar1','lidar2'])
@pytest.mark.parametrize('width', [0.,.2])
def test_python_cpp_return_the_same_sphere_hits_with_rotating_origins(key,width):
    from rk_sim import airy,rgl,scene
    rgl.configure_logging()
    p=airy.AiryPattern(ROOT/'config/airy_pattern.npz',key)
    mesh=rgl.Mesh(*scene.icosphere_mesh(.105,3));entity=rgl.Entity(mesh,entity_id=6)
    sensors=[airy.AirySensor(p,np.eye(4),int(key[-1]),f'airy{key[-1]}_link',backend=b,
                            range_noise_sd=0.,beam_div_deg=width) for b in ('python','cpp')]
    try:
        for center in ([1.,0.,.105],[3.,0.,.3],[5.,-.5,1.5],[8.5,0.,.105],[8.5,0.,.3],[8.5,.5,.7]):
            pose=np.eye(4);pose[:3,3]=center;entity.set_transform(pose)
            a,b=[s.capture(0.) for s in sensors]
            np.testing.assert_array_equal(a.hit,b.hit)
            assert a.hit.any()
            np.testing.assert_array_equal(a.entity[a.hit],b.entity[b.hit])
            np.testing.assert_allclose(a.distance[a.hit],b.distance[b.hit],atol=.00501)
    finally:
        for sensor in sensors:sensor.destroy()
        entity.destroy();mesh.destroy()


@pytest.mark.parametrize('key',['lidar1','lidar2'])
@pytest.mark.parametrize('backend',['python','cpp'])
def test_training_range_crop_reconstructs_gpu_surface_xyz_in_base_link(key,backend):
    from rk_sim import airy,rgl
    from rl.common import load_crop_index,frame_points
    rgl.configure_logging()
    ci=load_crop_index();c=ci[key];sensor_id=int(key[-1])
    pattern=airy.AiryPattern(ROOT/'config/airy_pattern.npz',key)
    mesh=rgl.Mesh(np.array([[3.,-50.,-50.],[3.,50.,-50.],[3.,50.,50.],[3.,-50.,50.]]),np.array([[0,2,1],[0,3,2]]))
    entity=rgl.Entity(mesh,entity_id=6)
    sensor=airy.AirySensor(pattern,c['T'],sensor_id,f'airy{sensor_id}_link',backend=backend,
                          range_noise_sd=0.,beam_div_deg=0.,dropout_incident_deg=180.)
    try:
        frame=sensor.capture(0.)
        select=np.ix_(c['blocks'],c['rings'])
        distance=frame.distance[select].T
        encoded=np.where(np.isfinite(distance),np.rint(distance*1000.),0).astype(np.uint32)
        actual,valid=frame_points(encoded,sensor_id-1,ci)
        expected=frame.xyz[select].transpose(1,0,2)
        np.testing.assert_array_equal(valid,np.isfinite(expected).all(axis=-1))
        assert valid.sum()>3000
        expected=expected@c['T'][:3,:3].astype(np.float32).T+c['T'][:3,3].astype(np.float32)
        np.testing.assert_allclose(actual[valid],expected[valid],atol=2e-6,rtol=0)
    finally:
        sensor.destroy();entity.destroy();mesh.destroy()


def test_local_window_delivery_retains_every_valid_beam_and_20hz():
    from rk_sim.airy import AiryPattern
    from rk_sim.engine import Engine
    from rl.p2_input import observe
    from rl.scan_data import _compact
    pattern = ROOT / 'config/airy_pattern.npz'
    engine = Engine(pattern, sensor_kw=dict(window_delivery=True, empirical_ball=True))
    try:
        engine.place_ball([8.5, 0., engine.ball_params.radius])
        times = []
        for i in range(4):
            key, frame = engine.step_to_next_frame()
            full = AiryPattern(pattern, key)
            sensor = engine.sensors[key]
            end = sensor.p.n_blocks
            assert end < full.n_blocks and not full.valid_mask()[end:].any()
            np.testing.assert_array_equal(full.valid_mask()[:end], sensor.valid)
            assert frame.timestamp.max() <= frame.t_emit <= engine.t + 1.e-9
            assert frame.t_emit < frame.t_start + full.frame_period
            assert frame.t_start == pytest.approx(.05*i, abs=.001)
            times.append(frame.t_emit)
            view = _compact(frame, sensor.T_bs)
            a, _ = observe(frame, sensor.T_bs, key)
            b, _ = observe(view, sensor.T_bs, key)
            np.testing.assert_allclose(a, b, atol=1.e-5)
        np.testing.assert_allclose(np.diff(times), .05, atol=.001)
    finally:
        engine.destroy()
