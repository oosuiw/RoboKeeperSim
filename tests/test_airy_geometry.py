"""Sensor geometry checked against saved native SDK output, without GPU or ROS."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rk_sim.airy_geometry import RXY_M, RZ_M, difop_packet, load_calibration, ray_table, sdk_points

ROOT = Path(__file__).resolve().parents[1]


def test_saved_sdk_points_are_reproduced_without_fitting_a_ball_center():
    fixture = json.loads((ROOT/'tests/data/airy_sdk_points.json').read_text())
    for point in fixture['points']:
        sensor = load_calibration(f'lidar{point["source"]}')
        xyz, _, valid = sdk_points(np.full((1, 96), point['range_units'] * .005),
                                   np.full((1, 96), point['azimuth_units']), sensor)
        assert valid.all()
        assert np.array_equal(xyz[0, point['channel']], np.asarray(point['xyz'], np.float32))


@pytest.mark.parametrize('key', ['lidar1', 'lidar2'])
def test_rotating_origin_channel_angles_and_interpolation(key):
    sensor = load_calibration(key)
    az, origin, direction, rings = ray_table(sensor, 900)
    assert np.array_equal(az[0, ::8], [18023, 18025, 18027, 18029, 18032, 18034,
                                     18038, 18041, 18044, 18048, 18052, 18056])
    assert np.allclose(np.linalg.norm(direction, axis=-1), 1.)
    assert np.allclose(np.hypot(origin[..., 0], origin[..., 1]), RXY_M)
    assert np.all(origin[..., 2] == RZ_M)
    assert np.allclose(np.degrees(np.arcsin(direction[..., 2])), sensor['vertical_deg'])
    assert sorted(rings.tolist()) == list(range(96))


@pytest.mark.parametrize('key', ['lidar1', 'lidar2'])
def test_difop_advertises_the_same_calibration_used_by_rays(key):
    sensor = load_calibration(key)
    packet = difop_packet(sensor, 1234.25)
    assert len(packet) == 1248 and packet[292:298].hex() == sensor['serial_hex']
    assert packet[300] == sensor['return_mode']
    assert int.from_bytes(packet[303:309], 'big') == 1234
    assert int.from_bytes(packet[309:313], 'big') == 250000
    for offset, name in ((468, 'vertical_deg'), (756, 'horizontal_deg')):
        a = np.frombuffer(packet[offset:offset + 288], np.uint8).reshape(96, 3)
        ticks = a[:, 1].astype(int) * 256 + a[:, 2]
        ticks *= np.where(a[:, 0] == 0, 1, -1)
        assert np.array_equal(ticks, np.rint(np.asarray(sensor[name]) * 100))


def test_distance_code_limit_and_nonfinite_values_do_not_create_hits():
    sensor = load_calibration('lidar1')
    distance = np.full((1, 96), 8.501)
    distance[0, :4] = [0., np.nan, np.inf, 81.92]
    xyz, encoded, valid = sdk_points(distance, np.zeros((1, 96)), sensor)
    assert not valid[0, :4].any()
    assert np.isnan(xyz[0, :4]).all()
    assert encoded[0, 4] == np.float32(1700) * np.float32(.005)


def test_sparse_subray_selection_does_not_multiply_infinity_by_zero():
    tree = ast.parse((ROOT/'rk_sim/airy.py').read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'AirySensor']
    namespace = dict(np=np, rgl=SimpleNamespace(XYZ_VEC3_F32=1, DISTANCE_F32=8, RAY_IDX_U32=6,
                                               ENTITY_ID_I32=7, INCIDENT_ANGLE_F32=23))
    exec(compile(tree, 'production AirySensor', 'exec'), namespace)
    sensor = namespace['AirySensor'].__new__(namespace['AirySensor'])
    sensor.n_sub, sensor.return_mode = 7, 'strongest'
    sensor._refl_lut = np.ones(64)
    beam, distance, entity, incident, weight = sensor._select_returns(
        np.array([0, 8]), np.array([8., 7.]), np.array([6, 6]), np.array([0., 0.]), 2)
    assert beam.tolist() == [0, 1]
    assert distance.tolist() == [8., 7.]
    assert np.isfinite(incident).all() and (weight > 0).all()


def test_simulator_mounts_use_requested_equal_heights():
    from rk_sim.engine import DEFAULT_MOUNTS
    assert DEFAULT_MOUNTS['lidar1']['xyz'] == [0., .19, .05]
    assert DEFAULT_MOUNTS['lidar2']['xyz'] == [.004201279999114283, -.18870097375652406, .05]
    assert DEFAULT_MOUNTS['lidar2']['rpy'] == [.009391437767053822, .000956327653796718, .004774611179757409]
    launch = (ROOT/'launch/sim_stack.launch.py').read_text()
    assert "HERE.parent / 'config/sim_dual_lidar_calibration.yaml'" in launch


def test_checked_in_asset_and_runtime_use_the_same_sdk_rays():
    from sensing_fixtures import airy_types
    Pattern, _ = airy_types()
    with np.load(ROOT/'config/airy_pattern.npz') as asset:
        for key in ('lidar1', 'lidar2'):
            p = Pattern(ROOT/'config/airy_pattern.npz', key)
            np.testing.assert_array_equal(p.directions(), asset[f'{key}_dir'])
            np.testing.assert_array_equal(p.origins, asset[f'{key}_origins'])
            np.testing.assert_array_equal(p.ring_order, asset[f'{key}_ring_order'])
            assert p.block_dt == float(asset[f'{key}_block_dt_s'])


def test_sdk_scan_window_has_the_correct_boundary_and_seam():
    from sensing_fixtures import airy_types
    Pattern, _ = airy_types()
    p = Pattern(ROOT/'config/airy_pattern.npz')
    # SDK raw azimuth is clockwise; the output's -90 boundary is excluded.
    horizontal = int(round(p.calibration['horizontal_deg'][0]*100))
    p.azimuth_units = np.zeros((5,96),dtype=np.int64)
    p.azimuth_units[:,0] = np.array([9000,8999,27000,26999,36000])-horizontal
    assert p.valid_mask()[:,0].tolist() == [False,True,True,False,True]


def test_minimum_range_quantization_and_wrap_match_saved_sdk_rules():
    sensor = load_calibration('lidar1')
    distance = np.full((1,96),.205)
    distance[0,:6] = [.195,.2,.201,.2024,.2026,81.915]
    xyz,encoded,valid = sdk_points(distance,np.full((1,96),36016),sensor)
    assert valid[0,:6].tolist() == [False,False,False,False,True,True]
    assert np.isnan(xyz[0,:4]).all()
    assert encoded[0,4] == np.float32(41)*np.float32(.005)
