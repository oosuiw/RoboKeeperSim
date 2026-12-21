from types import SimpleNamespace

import pytest
torch = pytest.importorskip('torch')

from rl.ball_direction import BallDirection
from rl.p2 import Policy
from rl.roi_semantic import (CLASSES, KickEvidence, SemanticPoints, SemanticStream,
                             evidence, load_points, temporal_input)
from rl.zone_control import ZoneActor, file_digest
from tools.train_roi_onset import summarize


def scan():
    p = torch.zeros(3, 13)
    p[:2, :3] = torch.tensor([[.91, 0., .14], [.95, .17, .52]])
    p[:2, 5] = 1
    return p


def test_warm_probability_padding_and_checkpoint_identity(tmp_path):
    net = Policy()
    p = scan()
    seg = SemanticPoints(net)
    prob, h = seg.step(p)
    torch.testing.assert_close(prob[:2, 0], net.ball(net.encoder(p[:2])).flatten().sigmoid())
    assert not prob[2].any() and len(h[0]) == 2
    assert all(not a.requires_grad for a in seg.encoder.parameters())
    base, ck = tmp_path/'gate.pt', tmp_path/'seg.pt'
    base.write_bytes(b'first')
    torch.save(dict(classes=CLASSES, gate_hash=file_digest(base), model=seg.state_dict()), ck)
    load_points(net, base, ck)
    base.write_bytes(b'second')
    with pytest.raises(ValueError, match='Incompatible'):
        load_points(net, base, ck)


def test_history_never_matches_padding_or_crosses_a_dropped_scan():
    x = scan()
    _, state = temporal_input(x)
    x[0, 0] -= .01
    y, state = temporal_input(x, state)
    assert y[0, 13].item() == pytest.approx(-.36, abs=1e-5)
    assert y[0, 17] and not y[0, 22]
    z, new = temporal_input(x, state, interval=.10)
    assert not z[:, 13:].any() and len(new) == 1
    _, empty = temporal_input(x*0)
    assert not temporal_input(x, empty)[0][:, 13:].any()


def test_onset_stream_is_causal_and_counts_early_separately():
    net = KickEvidence().eval()
    x = torch.randn(3, 10, 20)
    state, result = None, []
    for step in x.split(1, dim=1):
        pred, state = net(step, state)
        result.append(pred)
    torch.testing.assert_close(net(x)[0], torch.cat(result, 1))
    logit = torch.tensor([[1., 1.], [-1., 1.], [-1., -1.]])
    assert summarize(logit, torch.ones_like(logit, dtype=torch.bool), torch.ones(3)) == dict(
        on_time=1, early=1, late_or_missing=1)
    dummy = temporal_input(scan()*0)[0]
    assert not evidence(dummy, torch.rand(3,3)).any()


@pytest.mark.parametrize('independent', [True, False])
def test_rejected_person_and_neighbour_fields_do_not_enter_direction(independent):
    d = BallDirection()
    d.select = lambda p: (p[:, 2] < .3) & (p[:, 5] != 0)
    stream = SemanticStream.__new__(SemanticStream)
    stream.gate = SimpleNamespace(direction=d)
    stream.independent_selector = independent
    stream.actor = ZoneActor(d)
    stream.segment = lambda x: torch.stack((.3-x[:, 2], x[:, 2]-.3,
                                            x[:, 2]*0.-10.), dim=1)*10
    def replay(with_person):
        stream.reset()
        stream.previous = 2  # Compare directions after a common start signal.
        commands = []
        for i in range(5):
            p = scan()
            p[0, 0] -= .05*i
            if with_person:
                p[1, 1] += .13*i
                p[:, 6:] += 10.
            else:
                p = p[:1]
            commands.append(stream.step(p))
        return commands, stream.direction_state
    a, state_a = replay(False)
    b, state_b = replay(True)
    assert a == b and all(1 <= z <= 12 for z in b)
    torch.testing.assert_close(state_a, state_b)
    stream.reset()
    assert stream.previous == -1 and not stream.history and stream.motion is None


def test_limited_motion_evidence_cannot_override_strong_rest_and_can_veto():
    from rl.roi_semantic import fuse_motion
    prior = torch.tensor([-4., -.8, .5, 1.])
    aux = torch.tensor([7., 2., -2., 2.])
    torch.testing.assert_close(fuse_motion(prior, aux, 4., 1.), torch.tensor([-3., .2, -7.5, 2.]))
    torch.testing.assert_close(fuse_motion(prior, aux, 4.), torch.tensor([20., 7.2, -7.5, 9.]))
