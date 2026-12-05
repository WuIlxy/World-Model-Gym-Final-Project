"""Closed-loop policy agent and goal-conditioned planning agent."""
import contextlib
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.training.jepa import amp_dtype
from assignment.training.training.policy import load_policy


class LatentPolicyAgent:
    """Closed-loop controller that samples action chunks from the diffusion-forcing policy.

    Call step(frame) at every block boundary (every STRIDE=5 control steps) with the tiled
    (128, 256, 3) uint8 RGB frame; returns the (STRIDE, 25) float32 raw actions in [-1, 1]
    for that block.
    """

    def __init__(self, policy_path, device='cuda', generate=None, execute=1, n_steps=10, lag=0, seed=0,
                 world_model=None):
        from assignment.training.training.jepa import load_model
        self.policy, info = load_policy(policy_path, device)
        wm_path = Path(world_model or info['encoder'])
        if not wm_path.exists():
            raise FileNotFoundError(
                f"World-model checkpoint not found at '{wm_path}'. Pass world_model='path/to/model.pt' "
                f"or set ckpt['info']['encoder'] in '{policy_path}' to your local world-model file."
            )
        self.encoder, _ = load_model(wm_path, device)
        self.device, self.info = str(device), info
        self._device_type = torch.device(device).type
        self._amp_dtype = amp_dtype()
        self.generate = generate or self.policy.cfg.horizon
        self.execute, self.n_steps, self.lag = execute, n_steps, lag
        if not 1 <= execute <= self.generate <= self.policy.cfg.horizon:
            raise ValueError('need 1 <= execute <= generate <= horizon')
        self.z_mean = torch.tensor(info['z_mean'], device=device)
        self.z_std = torch.tensor(info['z_std'], device=device)
        self.a_mean = np.asarray(info['action_mean'], np.float32)
        self.a_std = np.asarray(info['action_std'], np.float32)
        self.generator = torch.Generator(device).manual_seed(seed)
        self.reset()

    def _autocast(self):
        if self._device_type == 'cuda':
            return torch.autocast('cuda', self._amp_dtype)
        return contextlib.nullcontext()

    def reset(self, seed=None):
        """Start an episode. Passing a seed (e.g. the scene seed) makes the episode's samples
        independent of which episodes this agent ran before."""
        if seed is not None:
            self.generator.manual_seed(int(seed))
        self.history, self.queue = [], []

    @torch.no_grad()
    def step(self, frame):
        x = torch.from_numpy(np.ascontiguousarray(frame)).to(self.device)[None, None]
        with self._autocast():
            z = self.encoder.encode(x)[0, 0].float()
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        if not self.queue:
            ctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            blocks = self.policy.sample(torch.stack(ctx)[None], self.generate, self.n_steps, self.lag,
                                        self.generator)[0, :self.execute].cpu().numpy()
            raw = np.clip(blocks*self.a_std+self.a_mean, -1, 1).reshape(-1, STRIDE, RAW_ACTION_DIM)
            self.queue = list(raw)
        return self.queue.pop(0)


class GoalPlanningAgent(LatentPolicyAgent):
    """Test-time planner that scores candidate policy chunks with the latent world model.

    At each replanning step:
      1. Encode the current tiled RGB frame I_k into a latent z_k in R^192 and advance the
         subgoal index m whenever ||z_k - g_m||_2^2 < tau * ||g_m - g_{m-1}||_2^2.
      2. Draw `candidates` chunks of `generate` action blocks from the policy.
      3. Roll each candidate chunk forward in the world model from the last C<=3 real frame
         latents (and the action blocks executed between them) to predict latents z_hat.
      4. Execute the first `execute` blocks of the candidate whose final predicted latent
         z_hat_{k+generate} is closest in squared L2 distance to the active subgoal g_m.

    Goals are an ordered subgoal sequence; the index advances monotonically
    while ||z - g_m||_2^2 < tau * ||g_m - g_{m-1}||_2^2, with g_{-1} the latent of init_frame.
    Call reset(goal_frames, init_frame, seed) per episode and step(frame) every STRIDE steps.

    Planner extensions (defaults reproduce the baseline exactly). With d_j(x) = ||x - g_j||^2 / gap_j:
      H1 cost='traj': C = sum_t w_t min_{j=m..m+lookahead} [d_j(z_hat_t) - beta*(j-m)],
         w_t = gamma^(H-1-t), normalized.
      H2 track='window': j* = argmin_{j in [m-back, m+fwd]} d_j(z) over [init, g_0..g_M-1];
         if d_{j*}(z) < tau the proposed index is j*+1 (else m); switch after `hold` equal proposals.
      H4 refine='cem': `iters` rounds in the policy's initial-noise space; keep the `elites`
         lowest-cost noises and perturb them as sqrt(1-sigma^2) x + sigma eps (stays N(0, I)).
    """

    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25,
                 cost='final', lookahead=0, beta=0., gamma=1.,
                 track='mono', back=2, fwd=2, hold=1,
                 refine=None, iters=1, elites=4, sigma=.5, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        if cost not in ('final', 'traj') or track not in ('mono', 'window') or refine not in (None, 'cem'):
            raise ValueError(f'bad planner config: cost={cost} track={track} refine={refine}')
        self.candidates, self.tau = candidates, tau
        self.cost, self.lookahead, self.beta, self.gamma = cost, lookahead, beta, gamma
        self.track, self.back, self.fwd, self.hold = track, back, fwd, hold
        self.refine, self.iters, self.elites, self.sigma = refine, iters, elites, sigma
        self.goals = None

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        if goal_frames is not None and init_frame is None:
            raise ValueError('init_frame is required with goal_frames')
        super().reset(seed)
        self.frames, self.executed, self.index = [], [], 0
        self.last_distance = self.goals = self.gap = None
        self.proposal, self.streak = 0, 0
        if goal_frames is not None:
            self.goals = self._encode(np.asarray(goal_frames))
            self.init = self._encode(np.asarray(init_frame)[None])
            prev = torch.cat([self.init, self.goals[:-1]])
            self.gap = (self.goals-prev).square().sum(-1)
            # ponytail: floor at 10% of the median gap so near-duplicate subgoals can't blow up d_j.
            self.ngap = self.gap.clamp(min=.1*float(self.gap.median()))

    def goal_index(self, z):
        if self.track == 'window':
            return self._window_index(z)
        while self.index < len(self.goals)-1 and \
                (z-self.goals[self.index]).square().sum() < self.tau*self.gap[self.index]:
            self.index += 1
        return self.index

    @torch.no_grad()
    def _encode(self, frames):
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device)[:, None]
        with self._autocast():
            return self.encoder.encode(x)[:, 0].float()

    def _window_index(self, z):
        """H2: target the subgoal after the nearest reached anchor in [m-back, m+fwd]; can move back."""
        last = len(self.goals)-1
        anchors, gaps = torch.cat([self.init, self.goals]), torch.cat([self.ngap[:1], self.ngap])
        # Anchor position p holds subgoal p-1 (p=0 is the init frame); being at subgoal p-1 targets subgoal p.
        lo, hi = max(self.index-self.back, -1)+1, min(self.index+self.fwd, last)+1
        d = (anchors[lo:hi+1]-z).square().sum(-1)/gaps[lo:hi+1]
        p = int(d.argmin())
        proposal = min(lo+p, last) if d[p] < self.tau else self.index
        self.streak = self.streak+1 if proposal == self.proposal else 1
        self.proposal = proposal
        if self.streak >= self.hold:
            self.index = proposal
        return self.index

    def _score(self, pred, m):
        """(n, H, D) imagined latents -> (n,) cost, lower is better."""
        if self.cost == 'final':
            return (pred[:, -1]-self.goals[m]).square().sum(-1)
        js = torch.arange(m, min(m+self.lookahead, len(self.goals)-1)+1, device=pred.device)
        d = (pred[:, :, None]-self.goals[js]).square().sum(-1)/self.ngap[js]
        c = (d-self.beta*(js-m)).min(-1).values
        w = self.gamma**torch.arange(pred.size(1)-1, -1, -1, device=pred.device, dtype=pred.dtype)
        return (c*w).sum(-1)/w.sum()

    def _imagine(self, blocks):
        """Roll candidate chunks (n, H, A) forward from the last C real latents -> (n, H, D)."""
        n = len(blocks)
        # Pair the C-1 earlier context frames with the C-1 blocks executed after them,
        # and the current frame with the n candidate chunks of length `generate`.
        past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
        acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
        with self._autocast():
            pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                        self.encoder.action_encoder(acts), blocks.size(1))
        return pred.float()

    def _denoise(self, ctx, x):
        """policy.sample's Euler loop with the frozen policy, started from the given noise x."""
        h, lag, n_steps = x.size(1), self.lag, self.n_steps
        offset = torch.arange(h, device=x.device)*lag
        for s in range(n_steps+(h-1)*lag):
            t_now = (1-(s-offset)/n_steps).clamp(0, 1)
            t_next = (1-(s+1-offset)/n_steps).clamp(0, 1)
            if not (t_now > t_next).any():
                continue
            v = self.policy(ctx, x, t_now.expand(len(x), h)).float()
            x = x+(t_next-t_now)[None, :, None]*v
        return x

    def _cem(self, ctx, m):
        """H4: refine in noise space. Returns chunks sorted by cost, best first."""
        n = self.candidates
        shape = (n, self.generate, self.policy.cfg.action_dim)
        x = torch.randn(shape, device=self.device, generator=self.generator)
        keep = None
        for it in range(self.iters):
            if it:
                elite = keep[0][torch.arange(n, device=self.device) % len(keep[0])]
                eps = torch.randn(shape, device=self.device, generator=self.generator)
                x = (1-self.sigma**2)**.5*elite+self.sigma*eps
            b = self._denoise(ctx.expand(n, -1, -1), x)
            c = self._score(self._imagine(b), m)
            if keep is not None:
                x, b, c = torch.cat([keep[0], x]), torch.cat([keep[1], b]), torch.cat([keep[2], c])
            top = c.argsort()[:self.elites]
            keep = x[top], b[top], c[top]
        self.last_distance = keep[2]
        return keep[1]

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames+[z])[-ctx:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        m = self.goal_index(z)
        if not self.queue:
            pctx = torch.stack([self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history)[None]
            n, best = self.candidates, 0
            if self.refine == 'cem':
                blocks = self._cem(pctx, m)
            else:
                blocks = self.policy.sample(pctx.expand(n, -1, -1), self.generate, self.n_steps,
                                            self.lag, self.generator)
                if n > 1:
                    self.last_distance = self._score(self._imagine(blocks), m)
                    best = int(self.last_distance.argmin())
            raw = np.clip(blocks[best, :self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        return block
