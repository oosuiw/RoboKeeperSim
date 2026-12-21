"""Isolation, causal timing and real-versus-sim metrics for ball detection."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from rl.ball_presence import (BallObserver, Membership, StartNet, encoded, scan_features,
                              semantic_front, spatial)
from tools.eval_ball_presence import onset_stats, simulation
from tools.prepare_ball_presence import sequence
from tools.train_ball_start import measure


def scan():
    x = torch.zeros(4,13)
    x[:3, :3] = torch.tensor([[.93, 0., .3], [.94, .03, .16], [.94, -.01, .18]])
    x[:3, 5] = -1.
    return x


def deterministic(tmp_path):
    # Force all nonempty inputs to trigger, so the wrapper must still gate
    # padding and terminate each start pulse after exactly one scan.
    front, net, start = semantic_front(), Membership(), StartNet()
    with torch.no_grad():
        for module in (net, start):
            for param in module.parameters():
                param.zero_()
        net.net[-1].bias[0] = 10.
        start.read.bias.fill_(8.)
    path = tmp_path/'observer.pt'
    torch.save(dict(format='ball-presence-v1', front=front.state_dict(),
                    membership=net.state_dict(), motion=start.state_dict(),
                    thresholds=(.5,0.,3.)), path)
    return BallObserver(path)


def test_mask_and_one_start_per_episode(tmp_path):
    observer = deterministic(tmp_path)
    p = scan()
    for _ in range(2):
        observer.reset()
        for empty in (p[:0], p*0.):
            out = observer.step(empty)
            assert not out.shot_started and not out.ball_seen and not out.in_flight
            assert out.ball_mask.shape == (len(empty),)
        out = observer.step(p)
        assert out.ball_mask.tolist() == [True,True,True,False]
        assert out.ball_seen and out.shot_started and out.in_flight
        missing = observer.step(p[:0], interval=.1)
        assert not missing.shot_started and not missing.ball_seen and missing.in_flight
        assert not observer.step(p).shot_started
        assert not hasattr(out, 'zone') and not hasattr(out, 'position')
    with pytest.raises(ValueError):
        observer.step(p, interval=-1)
    with pytest.raises(ValueError):
        observer.step(torch.zeros(2,14))


def test_stream_and_batch_temporal_model_are_identical():
    torch.manual_seed(44)
    net = StartNet().eval()
    x = torch.randn(3,14,26)
    expected = net(x)[0]
    state, output = None, []
    for f in x.split(1,1):
        p,state = net(f,state)
        output.append(p)
    torch.testing.assert_close(torch.cat(output,1),expected)
    x[:,7:] = 123.
    torch.testing.assert_close(net(x)[0][:,:7], expected[:,:7])
    shifted = x.clone()
    shifted[:,:,:3] += torch.tensor([1.,.4,.5])
    torch.testing.assert_close(net(shifted)[0], net(x)[0],atol=1e-5,rtol=1e-5)


def test_scan_representation_and_gap():
    front, net = semantic_front(), Membership()
    p = scan()
    x,h = spatial(p)
    moved = p.clone()
    moved[:3,0] -= .03
    y,_ = spatial(moved,h)
    gap,_ = spatial(moved,h,.10)
    assert y[0,17] == 1 and not gap[:,13:23].any()
    perm = torch.tensor([2,1,3,0])
    def feat(x):
        q = net(encoded(front,x)).softmax(1)
        return scan_features(x,q,torch.zeros(len(x),dtype=torch.long),1)
    torch.testing.assert_close(feat(x),feat(spatial(p[perm])[0]))
    torch.testing.assert_close(feat(x),feat(spatial(p[:3])[0]))


def test_no_ball_synthesis_removes_all_ball_points_even_with_motion():
    p = scan()
    rows = [dict(points=p,entity=torch.tensor([6,6,6,0]),moving_count=3,ms=50*i) for i in range(6)]
    x,y,lengths,first = sequence(rows,np.random.default_rng(8),absent=True)
    assert first == len(lengths) and not (y==0).any()
    assert not ((x[:,0]>.5)&(x[:,5]!=0)).any()


def test_evaluation_distinguishes_early_late_and_quiet(tmp_path):
    r = onset_stats([dict(first=2,n=3,start=1),dict(first=1,n=3,start=2),
                     dict(first=2,n=3,start=3),dict(first=3,n=3,start=3)])
    assert (r['early'],r['late'],r['miss'],r['quiet'],r['false_start']) == (1,1,1,1,0)
    model=deterministic(tmp_path)
    x,_=spatial(scan())
    path=tmp_path/'shot.pt'
    torch.save(dict(metadata=[dict(case='test',seed=42,path='sim')],
                    sequences=[(x,torch.tensor([0,1,2,-1]),[4],0)]),path)
    with pytest.raises(ValueError,match='leakage'):
        simulation(model,path,{42})
    metrics=simulation(model,path,set())
    assert metrics['frames']['first_hit']==1
    assert metrics['points']['counts']==[[1,0],[2,0]]
    assert metrics['onset']['exact']==1


def test_calibration_counts_missed_motion_and_false_detections():
    q=torch.tensor([[[4.,8.],[4.,8.]], [[4.,-8.],[4.,-8.]]])
    valid=torch.ones(2,2,dtype=torch.bool)
    d=measure(q,valid,torch.ones(2,2),torch.tensor([[0.,0.],[1.,1.]]),
              torch.tensor([2,1]),(.5,0.,3.))
    assert d['false']==2 and d['early']==1 and d['late']==1


def test_physical_filter_keeps_close_ball_and_does_not_cross_scan_boundaries():
    from rl.ball_presence import consistent_returns
    p = scan()
    p[:,5] = 1.
    p[:,0] = torch.tensor([.2, 8.4, .2, .23])/9
    q = torch.tensor([.99, .96, .99, .95])
    out = consistent_returns(p, q, torch.tensor([0,0,1,1]), 2)
    torch.testing.assert_close(out, torch.tensor([0.,.96,.99,.95]))
    q[1] = .1
    torch.testing.assert_close(consistent_returns(p,q,torch.zeros(4,dtype=torch.long),1),q)


def test_adaptive_stream_does_not_trigger_on_first_ever_observation(tmp_path):
    deterministic(tmp_path)
    file=tmp_path/'observer.pt'
    state=torch.load(file,weights_only=True)
    state.update(companion=state['membership'],adaptive=True,cold_cut=0.)
    torch.save(state,file)
    observer=BallObserver(file)
    p=scan()
    first=observer.step(p)
    assert first.ball_seen and not first.shot_started
    assert observer.step(p).shot_started
    assert not observer.step(p).shot_started
    observer.reset()
    assert not observer.step(p).shot_started
    for _ in range(4):
        assert not observer.step(p[:0]).ball_seen
    assert not observer.step(p).shot_started
