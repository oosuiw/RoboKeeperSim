"""Causal, point-level ball/kicker/background classifier. No object coordinates."""
import copy

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from .p2_input import CHANNELS

CLASSES = ('ball', 'person', 'background')


def temporal_input(points, history=(), interval=.05):
    """Two earlier ROI scans only. Missing history differs from an exact match."""
    if points.ndim != 2 or points.shape[1] != CHANNELS:
        raise ValueError('Expected ROI features from p2_input.observe')
    if not .025 <= interval <= .075:
        history = ()
    xyz = points[:, :3].detach().cpu().numpy().astype(float) * [9., 1., 1.]
    valid = points[:, 5].detach().cpu().numpy() != 0
    aux = np.zeros((len(points), 10), np.float32)
    for i, old in enumerate(reversed(history[-2:])):
        if len(old) and len(xyz):
            dist, ids = cKDTree(old).query(xyz)
            aux[:, 5*i:5*i+3] = np.clip((xyz-old[ids])*4, -2., 2.)
            aux[:, 5*i+3] = np.minimum(dist*10, 3)
            aux[:, 5*i+4] = 1
    return torch.cat((points, points.new_tensor(aux)), 1), (*history[-1:], xyz[valid])


class SemanticPoints(nn.Module):
    """Warm-start from the binary encoder. Learn only a three-way residual."""
    def __init__(self, gate):
        super().__init__()
        self.encoder = copy.deepcopy(gate.encoder).requires_grad_(False)
        self.ball = copy.deepcopy(gate.ball).requires_grad_(False)
        self.refine = nn.Sequential(nn.Linear(32 + CHANNELS + 10, 64), nn.SiLU(),
                                    nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 3))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, data):
        h = self.encoder(data[:, :CHANNELS])
        logit = self.ball(h)
        # At initialisation p(ball) equals the previous binary probability.
        other = torch.full_like(logit, -np.log(2.))
        return torch.cat((logit, other, other), 1) + self.refine(torch.cat((h, data), 1))

    @torch.no_grad()
    def step(self, points, history=(), interval=.05):
        x, history = temporal_input(points, history, interval)
        return self(x).softmax(-1) * (points[:, 5:6] != 0), history


def load_points(gate, gate_path, path):
    from .zone_control import file_digest
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if ck['gate_hash'] != file_digest(gate_path) or tuple(ck['classes']) != CLASSES:
        raise ValueError('Incompatible perception weights')
    model = SemanticPoints(gate)
    model.load_state_dict(ck['model'])
    return model.eval().requires_grad_(False)


def evidence(x, probabilities):
    """Per-frame soft ball and lower-body evidence, used only for onset."""
    depth = 9*x[:, 0]
    height = x[:, 2]
    low = torch.exp(-(height/.55).pow(4))
    distance = ((8.42-depth)*5).clamp(-2, 4)
    near = ((8.42-depth)*2).clamp(-1, 1)
    valid = (x[:, 5] != 0).float()
    changes = torch.stack([x[:, 16], x[:, 21]], 1)
    stats = []
    for w in (probabilities[:, 0], probabilities[:, 1]*low):
        w = w.square()*valid
        mass = w.sum()
        shape = torch.stack([near, height, x[:, 1].abs(), distance,
                             changes[:, 0], changes[:, 1]], 1)
        part = torch.cat([mass.log1p()[None], w.max()[None],
                          (w[:, None]*shape).sum(0)/mass.clamp_min(1.e-4),
                          (w[:, None]*changes).amax(0)])
        stats.append(part)
    return torch.cat(stats)


class KickEvidence(nn.Module):
    """Causal classifier of first ball motion. No next-position target."""
    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(20))
        self.register_buffer('scale', torch.ones(20))
        self.memory = nn.GRU(20*3, 32, batch_first=True)
        self.readout = nn.Linear(32, 1)

    def forward(self, x, state=None):
        x = ((x-self.mean)/self.scale).clamp(-6, 6)
        prev, hidden = (x[:, :1].expand(-1, 2, -1), None) if state is None else state
        seq = torch.cat([prev, x], 1)
        delta = torch.cat((x, x-seq[:, 1:-1], x-seq[:, :-2]), 2)
        h, hidden = self.memory(delta, hidden)
        return self.readout(h).squeeze(-1), (seq[:, -2:].clone(), hidden)


@torch.no_grad()
def prior_step(gate, points, state=None):
    # The original warm-start onset path, with no direction computation.
    memory, past = state or (None, ())
    mix = gate.onset.motion.mixture
    current = mix.frame(points, gate.ball(gate.encoder(points)).flatten())
    support = mix.support(current, past[-2], past[-4]) if len(past) == 4 else None
    logits, _, _, memory = gate.onset.step(points, memory, support=support)
    return logits[1:].logsumexp(0)-logits[0], (memory, (*past[-3:], current))


def fuse_motion(prior, auxiliary, mix, max_advance=float('inf')):
    # Bound positive evidence only. Auxiliary evidence can still veto a feint.
    return prior + (mix*auxiliary.clamp(-6., 6.)).clamp_max(max_advance)


class SemanticStream:
    """Drop-in offline scan interface. Call reset between independent shots."""
    def __init__(self, gate_path, controller, points_path, onset_path, *, independent_selector=False):
        self.independent_selector = independent_selector
        from .zone_control import file_digest, load_actor, load_perception
        self.gate = load_perception(gate_path)
        self.actor = load_actor(self.gate, file_digest(gate_path), controller)
        self.segment = load_points(self.gate, gate_path, points_path)
        state = torch.load(onset_path, map_location='cpu', weights_only=True)
        if state['points_hash'] != file_digest(points_path):
            raise ValueError('Onset model belongs to a different point classifier')
        self.onset = KickEvidence().eval().requires_grad_(False)
        self.onset.load_state_dict(state['model'])
        self.mix = state['mix']
        self.max_advance = state.get('max_advance', float('inf'))
        self.reset()

    def reset(self):
        self.history, self.clouds = (), []
        self.prior = self.motion = self.direction_state = None
        self.older = self.previous = -1
        self.probabilities = None

    @torch.no_grad()
    def step(self, points, interval=.05):
        from .zone_control import greedy_command, observation
        from .zone_detail import selected_detail
        if not len(points):
            points = points.new_zeros((1, CHANNELS))
        x, self.history = temporal_input(points, self.history, interval)
        prob = self.segment(x).softmax(-1) * (points[:, 5:6] != 0)
        self.probabilities = prob
        active = self.previous >= 0
        if not active:
            old, self.prior = prior_step(self.gate, points, self.prior)
            extra, self.motion = self.onset(evidence(x, prob).view(1, 1, -1), self.motion)
            score = fuse_motion(old, extra.squeeze(), self.mix, self.max_advance)
            active = bool(score >= 0) and bool((points[:, 5]!=0).any())
        # No person scores, neighbour features or prior commands enter the
        # direction readout as LiDAR data. Preserve the existing actuator policy.
        direction = self.gate.direction
        # For strict isolation, retain the independent six-feature selector.
        # This also removes indirect effects of neighbours on the ball mask.
        selected = (direction.select(points) if self.independent_selector
                    else (prob[:, 0] >= .5) & (points[:, 5] != 0))
        ball = points[selected, :6]
        self.clouds = [*self.clouds[-8:], ball]
        index = torch.zeros(len(points), dtype=torch.long, device=points.device)
        summary = direction.summarize(points, selected, index, 1)
        features, self.direction_state = direction.features(summary[None], self.direction_state)
        if not active:
            return 0
        current = features.reshape(1, 21)
        if self.actor.detail_dim:
            current = torch.cat((current, selected_detail(self.clouds)[-1:]), 1)
        prev, older = torch.tensor([self.previous]), torch.tensor([self.older])
        act = greedy_command(self.actor(observation(current, prev)), prev, older,
                             getattr(self.actor, 'reversal_margin', 0.))
        self.older, self.previous = self.previous, int(act.item())
        return self.previous+1
