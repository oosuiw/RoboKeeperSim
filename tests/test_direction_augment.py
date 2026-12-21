"""Offline augmentation keeps the production feature and supervision contracts."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rl.p2_input import observe
from tools.direction_augment import _ORIGIN, augment_episode


def scan(sensor='lidar1', count=70):
    xyz = np.array([np.full(count, 8.4), np.linspace(-.3, .3, count),
                    np.full(count, .16)]).T
    frame = SimpleNamespace(xyz=xyz, timestamp=np.linspace(-.07, -.06, count),
                            ring=np.arange(count) % 8, t_emit=0.)
    points, _ = observe(frame, np.eye(4), sensor)
    return dict(points=points, labels=torch.arange(count) % 2,
                entity=torch.arange(count) % 2 * 2 + 6, stamp_ms=torch.arange(count),
                moving_count=2, acquired=[.12, .27], target=8, sensor=sensor)


@pytest.mark.parametrize('sensor', ['lidar1', 'lidar2'])
def test_ray_displacement_alignment_and_recomputed_geometry(sensor):
    src = scan(sensor)
    orig = copy.deepcopy(src)
    row, = augment_episode([src], 42)
    ids = row['stamp_ms']
    assert 0 < len(ids) < len(src['points'])
    for key in ('labels', 'entity'):
        assert torch.equal(row[key], src[key][ids])
    for key in ('acquired', 'moving_count', 'target'):
        assert row[key] == src[key]
    for key in ('points', 'labels', 'entity', 'stamp_ms'):
        assert torch.equal(src[key], orig[key])
    x, y = row['points'], src['points'][ids]
    assert torch.equal(x[:, 3:6], y[:, 3:6])
    xyz = x[:, :3].numpy() * [9., 1., 1.]
    prev = y[:, :3].numpy() * [9., 1., 1.]
    assert not np.array_equal(xyz, prev)
    cross = np.cross(xyz - _ORIGIN[sensor], prev - _ORIGIN[sensor])
    np.testing.assert_allclose(cross, 0., atol=1.e-6)
    frame = SimpleNamespace(xyz=xyz, timestamp=x[:, 3].numpy() / 10.,
                            ring=np.rint(x[:, 4].numpy() * 95), t_emit=0.)
    expected, _ = observe(frame, np.eye(4), sensor)
    torch.testing.assert_close(x, expected, atol=1.e-5, rtol=1.e-5)


def test_labels_and_future_never_affect_point_perturbation():
    src = scan()
    changed = dict(src, target=-1, labels=1-src['labels'], moving_count=0, acquired=[])
    a = augment_episode([src, scan('lidar2')], 657)[0]
    b = augment_episode([changed], 657)[0]
    assert torch.equal(a['points'], b['points'])
    assert not torch.equal(a['points'], augment_episode([src], 658)[0]['points'])
    assert torch.equal(src['points'], augment_episode([src], 657, 0.)[0]['points'])
    for strength in (-1, np.inf, np.nan):
        with pytest.raises(ValueError, match='strength'):
            augment_episode([src], 657, strength)


def test_empty_input_and_lost_last_return_produce_masked_padding():
    src = scan(count=1)
    row, = augment_episode([src], 42, 200.)
    assert row['points'].shape == (1, 13)
    assert not row['points'].any()
    assert row['labels'].tolist() == row['entity'].tolist() == [0]
    assert not len(row['stamp_ms'])
    assert row['moving_count'] == 2 and row['target'] == 8
    assert not augment_episode([row], 43)[0]['points'].any()
    empty = {k: v[:0] if isinstance(v, torch.Tensor) else v for k, v in row.items()}
    padded, = augment_episode([empty], 43)
    assert padded['points'].shape == (1, 13) and len(padded['labels']) == 1
    assert not len(padded['stamp_ms'])


def test_deep_is_paired_and_spatially_limited_without_using_object_labels():
    row = scan()
    row['points'][:10, 0] = .75
    row['points'][10:20, 2] = .75
    normal, = augment_episode([row], 28)
    deep, = augment_episode([row], 28, deep=True)
    other, = augment_episode([dict(row, labels=1-row['labels'], target=4)], 28, deep=True)
    assert torch.equal(deep['points'], other['points'])
    assert torch.equal(normal['stamp_ms'], deep['stamp_ms'])
    far = deep['stamp_ms'] >= 20
    assert torch.equal(normal['points'][~far, :6], deep['points'][~far, :6])
    assert (normal['points'][far, 0] - deep['points'][far, 0]).abs().max() * 9 > .02
