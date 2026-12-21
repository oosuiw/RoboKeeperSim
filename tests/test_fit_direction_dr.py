import copy

import pytest
import torch

from tools.fit_direction_dr import crop, encode, run, check_splits, load_head
from test_ball_direction import policy
from rl.p2 import VERSION, Trainer, geometry_id


def example(zone):
    gen = torch.Generator().manual_seed(zone)
    rows = []
    for i in range(16):
        points = torch.zeros(8, 13)
        points[:, 0] = (.93 - max(0, i-9)*.08)
        points[:, 1] = torch.randn(8, generator=gen) * .04
        points[:, 2] = .16
        points[:, 4] = torch.arange(8) / 95.
        points[:, 5] = 1 if i % 2 else -1
        rows.append(dict(points=points, labels=torch.ones(8), target=zone if i>=10 else -1,
                         moving_count=8 if i>=10 else 0))
    return rows


def test_direction_features_are_causal_and_label_free():
    net = policy()
    a = example(4)
    b = copy.deepcopy(a)
    for i, row in enumerate(b):
        row['labels'].zero_()
        if i >= 10:
            row['target'] = 2
        if i > 10:
            row['points'][:, 1] += .3
    assert len(crop(a)) == 14
    for mode in ('clean', 'deep'):
        x, y, age = encode(net.direction, [a], mode, 8)
        other, other_y, _ = encode(net.direction, [b], mode, 8)
        assert not torch.equal(y, other_y)
        assert torch.equal(x[age == 0], other[age == 0])
    with pytest.raises(ValueError, match='observed shot'):
        crop(a[:10])


def test_direction_training_guards_and_frozen_state(tmp_path):
    src = tmp_path / 'single.pt'
    net = policy()
    state = dict(version=VERSION, geometry=geometry_id(), model=net.state_dict())
    torch.save(state, src)
    assert not next(load_head(state).selector.parameters()).requires_grad
    train, dev = tmp_path / 'shot_101_0.pt', tmp_path / 'shot_102_0.pt'
    torch.save(example(2), train)
    torch.save(example(7), dev)
    with pytest.raises(ValueError, match='Repeated'):
        check_splits([train], [train])
    out = tmp_path / 'candidate.pt'
    info = run(src, out, [train], [dev], steps=2)
    assert info['rank'][0]
    tr = Trainer(tmp_path, checkpoint=out, evaluate=True, write_log=False)
    try:
        for key, value in tr.net.state_dict().items():
            if not key.startswith(('direction.model.', 'direction.extra.')):
                assert torch.equal(value, state['model'][key])
    finally:
        tr.close()
    with pytest.raises(FileExistsError):
        run(src, out, [train], [dev], steps=2)
