"""Opt-in real GPU checks: RKSIM_GPU_TESTS=1 python3 -m pytest tests/test_airy_gpu.py."""
import os
from pathlib import Path
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get('RKSIM_GPU_TESTS') != '1', reason='Explicit GPU run required')
ROOT = Path(__file__).resolve().parents[1]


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
