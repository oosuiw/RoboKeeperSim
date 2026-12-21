import pytest
torch = pytest.importorskip('torch')
from rl.zone_reward import p3_reward
from rl.zone_control import rollout
from tools.train_p3 import stop_reason, PATIENCE


def test_bundled_p3_models_load():
    from pathlib import Path
    from tools.encode_p3 import fingerprints
    from tools.train_p3 import setup
    from rl.live_p3 import LivePolicy

    bundle = Path(__file__).resolve().parents[1] / "models/p3"
    hashes = fingerprints(bundle)
    policy = LivePolicy(bundle / "observer.pt", bundle / "gate.pt", bundle / "policy.pt")
    policy.actor = setup(bundle, hashes)
    assert policy.actor.first_count > 0


def test_rewards_and_reversal():
    def score(a, p=-1, age=0, old=-1):
        return p3_reward(*map(torch.tensor, (a, 4, p, age, old))).item()
    assert [score(a) for a in range(4, 8)] == [15, 7, -2, -8]
    assert score(4, age=1) == 10 and score(4, age=2) == 6
    assert score(4, 5, 1) == 15 and score(5, 4, 1) == -10
    assert score(4, 5, 2, 4) == 7
    assert score(4, age=-1) == -12
    assert score(7, 5, 2) < score(7, 6, 2)


def test_private_p2_context_has_no_reward_or_change_cost():
    class Actor:
        def __call__(self, obs):
            return obs.new_zeros((len(obs), 12))
    x = torch.zeros(5, 21)
    shots = [dict(features=x, first=2, start=2, p2=7, target=0),
             dict(features=x, first=2, start=3, p2=8, target=0)]
    b, cmds, ret = rollout(Actor(), shots, reward_mode='p3', auxiliary=True)
    assert cmds == [[0, 0, 0], [0, 0]] and ret == [31., 16.]
    assert b['obs'][0, -12+7] == 1 and b['obs'][3, -12+8] == 1
    assert b['age'].tolist() == [0, 1, 2, 1, 2]
    assert b['done'].tolist() == [False, False, True, False, True]
    assert not b['next_obs'][b['done']].any()
    torch.testing.assert_close(b['utilities'][:, 0], b['reward'])


def test_plateau_needs_minimum_exposure_and_stability():
    rows = [dict(first_exact=.55, reward=35., score=1.)] * PATIENCE
    assert not stop_reason(rows, 10, 5)
    assert not stop_reason(rows, 9, 6)
    assert stop_reason(rows, 10, 6) == 'plateau'
    assert not stop_reason(rows[:-1] + [dict(rows[0], reward=45.)], 10, 6)
