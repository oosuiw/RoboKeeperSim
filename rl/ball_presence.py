"""Causal ball membership and shot onset only. No zone or actuator policy."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from .p2_input import CHANNELS
from .roi_semantic import temporal_input


def spatial(p, history=(), interval=.05):
    """Local shape, sparse-scan context and two past scans. Never fit a centre."""
    if not len(p):
        p = p.new_zeros((1, CHANNELS))
    x, history = temporal_input(p, history, interval)
    xyz = p[:, :3].detach().numpy().astype(float)*[9.,1.,1.]
    valid = p[:,5].numpy()!=0
    geom = np.zeros((len(p), 10), np.float32)
    if valid.any():
        v = xyz[valid]
        d, ix = cKDTree(v).query(v, k=16, distance_upper_bound=.55)
        near = np.isfinite(d)
        delta = v[np.minimum(ix,len(v)-1)]-v[:,None]
        delta[~near]=0
        small = (d<.30)
        local = delta.copy()
        local[~small] = 0
        # Shape descriptors are invariant to a translation of the shot.
        geom[valid] = np.column_stack((np.minimum(d[:,[1,4]],.55)*4,
            small.sum(1)/10,near.sum(1)/16,np.ptp(local,axis=1)*5,
            np.ptp(delta,axis=1)*2))
    return torch.cat((x, torch.from_numpy(geom)),1),history


class Membership(nn.Module):
    """A point classifier with a frozen, previously trained semantic front end."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(36,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),
                                 nn.Linear(48,32),nn.SiLU(),nn.Linear(32,3))

    def forward(self, feat):
        return self.net(feat)


def encoded(front, x):
    logits = front(x[:,:23])
    return torch.cat((x, (logits-logits.mean(1,keepdim=True)).clamp(-12,12)*.15),1)


@dataclass(frozen=True)
class Detection:
    ball_mask: torch.Tensor
    ball_probability: torch.Tensor
    ball_seen: bool
    shot_started: bool
    in_flight: bool


def scan_features(x, probs, group, count):
    """Point evidence for motion. No fitted object, track or regression target."""
    valid=(x[:,5]!=0).float()
    ball,person,bg=probs.unbind(1)
    def total(v):
        return v.new_zeros((count,*v.shape[1:])).index_add_(0,group,v)
    def peak(v):
        return v.new_zeros(count).scatter_reduce_(0,group,v,reduce='amax')
    w=ball.square()*valid
    mass=total(w)
    def pool(v):
        return total(w[:,None]*v)/mass.clamp_min(.02)[:,None]
    shape=torch.stack((x[:,0]*9,x[:,1],x[:,2]),1)
    moment=pool(shape)
    spread=pool((shape-moment[group]).square()).sqrt()
    low=person.square()*valid*torch.exp(-(x[:,2]/.55)**4)
    changes=pool(x[:,[13,14,15,16,17,18,19,20,21,22,25,26]])
    signals=torch.stack((mass.log1p(),peak(ball*valid),total(low).log1p(),
                         total(low*x[:,16])/total(low).clamp_min(.02),
                         total(bg*valid).log1p(),total(valid).log1p(),
                         peak(person*valid),total(x[:,5])/total(valid).clamp_min(1)),1)
    return torch.cat((moment,spread,changes,signals),1)


class StartNet(nn.Module):
    """A causal two-task detector. Movement uses only changes in return statistics."""
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(26))
        self.register_buffer('scale',torch.ones(26))
        self.memory=nn.GRU(23+26*3,48,batch_first=True)
        self.read=nn.Linear(48,2)

    def forward(self,frames,state=None):
        standard=(frames-self.mean)/self.scale
        x=torch.cat((frames[:,:,:3], standard[:,:,3:].clamp(-8,8)),2)
        context,h=(x[:,:1].expand(-1,4,-1),None) if state is None else state
        joint=torch.cat((context,x),1)
        # The absolute location is not fed to either output.
        changes=[]
        for lag in (1,2,4):
            diff=x-joint[:,4-lag:-lag]
            raw=diff[:,:,:3]
            changes.append(torch.cat(((raw*12).clamp(-6,6),diff[:,:,3:]),2))
        features=torch.cat([x[:,:,3:],*changes],2)
        y,h=self.memory(features,h)
        return self.read(y),(joint[:,-4:].clone(),h)


def semantic_front():
    from types import SimpleNamespace
    from .roi_semantic import SemanticPoints
    # Load only the frozen point encoder. No controller, actor or direction weights.
    return SemanticPoints(SimpleNamespace(
        encoder=nn.Sequential(nn.Linear(CHANNELS,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU()),
        ball=nn.Linear(32,1)))


def consistent_returns(x,ball,group,count):
    """Reject near-field ghosts in a single-ball scene, not a near flying ball.

    A whole Airy revolution is 100 ms. Even 40 m/s plus 0.5 m for the
    surface and range spread cannot cover two depth bands over 4.5 m apart.
    Only apply this to a near-field foreground with a strong distant
    return. There is no fixed cutoff on the distance of an isolated ball.
    """
    valid=x[:,5]!=0
    depth=x[:,0]*9
    strong=(ball>=.9)&valid
    far=depth.new_zeros(count).scatter_reduce_(0,group,depth*strong,reduce='amax')
    ghost=(far[group]-depth>4.5)&(depth*4<far[group])
    return ball.masked_fill(ghost | ~valid,0.)


class BallObserver:
    """Call once per ROI scan. Reset at a new independent shot or stream."""
    def __init__(self, checkpoint):
        ck=torch.load(Path(checkpoint),weights_only=True,map_location='cpu')
        ck = ck.get('onset_model', ck)  # A joint snapshot stores both policies atomically.
        if ck['format']!='ball-presence-v1':
            raise ValueError('Unexpected observer weights')
        self.front,self.net,self.motion=semantic_front(),Membership(),StartNet()
        for net,key in ((self.front,'front'),(self.net,'membership'),(self.motion,'motion')):
            net.load_state_dict(ck[key])
            net.requires_grad_(False).eval()
        self.adaptive=ck.get('adaptive',False)
        self.companion=None
        if 'companion' in ck:
            self.companion=Membership().requires_grad_(False).eval()
            self.companion.load_state_dict(ck['companion'])
        self.confirm_margin = ck.get('confirm_margin')  # Legacy observers start immediately.
        self.confirm_read = ck.get('confirm_read')
        self.thresholds=ck['thresholds']
        self.cold_cut=ck.get('cold_cut',self.thresholds[1])
        self.reset()

    def reset(self):
        self.history=()
        self.memory=None
        self.fired=False
        self.confirmed=False
        self.rejected=self.revoked=self.still_scans=0
        self.recent=()

    def classify(self,x,group=None,count=1):
        feat=encoded(self.front,x)
        q=self.net(feat).softmax(1)
        if self.companion is None:
            return q
        # Two of three training stages must support a ball point.
        # The semantic encoder is shared, so these votes are correlated.
        early=self.front(x[:,:23]).softmax(1)[:,0]
        general=self.companion(feat).softmax(1)[:,0]
        ball=torch.stack((q[:,0],early,general),1).median(1).values
        if self.adaptive:
            # Do not vote against valid returns merely because the previous
            # sweep was missing. The separate frame detector still has a veto.
            ball=torch.where(x[:,17]>0,ball,torch.maximum(q[:,0],general))
            if group is None:
                group=torch.zeros(len(x),dtype=torch.long)
            ball=consistent_returns(x,ball,group,count)
        rest=q[:,1:]/q[:,1:].sum(1,keepdim=True).clamp_min(1.e-20)
        return torch.cat((ball[:,None],(1-ball[:,None])*rest),1)

    @torch.inference_mode()
    def step(self,points,interval=.05):
        if points.device.type!='cpu' or points.ndim!=2 or points.shape[1]!=CHANNELS:
            raise ValueError('Expected CPU ROI features from p2_input.observe')
        if not np.isfinite(interval) or interval<=0:
            raise ValueError('Expected a positive interval in seconds')
        n=len(points)
        x,self.history=spatial(points,self.history,interval)
        q=self.classify(x)
        group=torch.zeros(len(x),dtype=torch.long)
        f=scan_features(x,q,group,1)
        logits,self.memory=self.motion(f[None],self.memory)
        present,begin=logits[0,0]
        prob=q[:n,0]*(x[:n,5]!=0)
        point_cut,seen_cut,start_cut=self.thresholds
        if not bool(x[:,17].any()):
            seen_cut=self.cold_cut
        seen=bool((prob>=point_cut).any()) and bool(present>=seen_cut)
        mask=(prob>=point_cut)&seen
        supported=not self.adaptive or any(self.recent)
        confirm = None
        if self.confirm_read is not None and self.fired and not self.confirmed:
            hidden = self.memory[1][0, 0]
            confirm = float(hidden @ self.confirm_read[:-1] + self.confirm_read[-1]) - start_cut
        start=self._trigger(seen, supported, float(begin)-start_cut, confirm)
        self.recent=(*self.recent[-3:],seen)
        return Detection(mask,prob,seen,start,self.fired)

    def _trigger(self, seen, supported, margin, confirm=None):
        """P2 is provisional. P3 can confirm, cancel, or become a fresh P2."""
        if self.confirm_margin is None:
            start = seen and supported and not self.fired and margin >= 0.
            self.fired |= start
            return start
        if self.confirmed:
            # Occlusion alone cannot cancel an active flight.
            self.still_scans = self.still_scans + 1 if seen and margin < -3. else 0
            if self.still_scans < 2:
                return False
            self.fired = self.confirmed = False
            self.still_scans = 0
            self.revoked += 1
        if self.fired:
            if seen and (margin if confirm is None else confirm) >= self.confirm_margin:
                self.confirmed = True
                return False
            self.rejected += 1
        self.fired = seen and supported and margin >= 0.
        return self.fired
