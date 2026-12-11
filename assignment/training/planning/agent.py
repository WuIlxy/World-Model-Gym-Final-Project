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
         w_t = gamma^(H-1-t), normalized; agg='min' uses min_t c_t instead (best progress along the chunk).
      H2 track='window': j* = argmin_{j in [m-back, m+fwd]} d_j(z) over [init, g_0..g_M-1];
         if d_{j*}(z) < tau the proposed index is j*+1 (else m); switch after `hold` equal proposals.
      H3 candidates=N, execute=E: plain settings.
      H4 refine='cem': `iters` rounds in the policy's initial-noise space; keep the `elites`
         lowest-cost noises and perturb them as sqrt(1-sigma^2) x + sigma eps (stays N(0, I)).
      H5 warm=True: the unexecuted tail of the last plan (padded by holding its last block) competes
         with the new candidates; it is kept if its imagined cost is lower.
      H6 surprise=k: e = ||z - z_hat_expected||^2. If e > k * median(recent e), treat it as a slip or
         collapse: re-index immediately with twice the backward window (H2), drop the warm plan, and
         use `boost` x candidates for the next `boost_steps` replans.
      H7 calib=a: b <- b + a (z - z_hat_expected); b is added to every imagined latent before scoring.
      P2 consensus=k: among the k lowest-cost candidates, execute the one whose first `execute` blocks are
         closest to their mean (action medoid).
      P3 noise=s: start the policy's sampler (and CEM) from N(0, s^2 I) instead of N(0, I).
      P5 dwell=T: if the subgoal index has not changed for T consecutive blocks, advance it by one.
      P6 clip=True: imagine the actions that will actually run. The executed raw actions are clipped to
         [-1, 1], but by default candidates are imagined unclipped.
      P7 regress=l: penalize candidates whose imagined end looks like an earlier stage than now. Stage =
         the nearest anchor (init frame, then g_0..g_M-1) by d_j within [m+1-back, m+1+fwd], for the
         current latent (q_now) and each candidate's final latent (q_end). Cost += l * u * max(0, q_now - q_end),
         with u = gap_m for cost='final' (so l=1 makes one stage of regress cost one subgoal gap) and 1 for 'traj'.
      P8 stuck=K: explore when stuck. At each replan, progress is d_m(z) of the current frame. If the subgoal index
         has not changed and d_m(z) has not dropped by `stuck_gain` below its best for K replans, the next
         `explore_steps` replans add (explore_boost-1) x candidates drawn at `explore_noise` next to the usual ones,
         and the world model ranks them all. Exploring ends early on progress (new index or a stuck_gain drop).
    """

    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25,
                 cost='final', lookahead=0, beta=0., gamma=1., agg='mean',
                 track='mono', back=2, fwd=2, hold=1,
                 refine=None, iters=1, elites=4, sigma=.5,
                 warm=False, surprise=0., boost=2, boost_steps=10, calib=0.,
                 consensus=1, noise=1., dwell=0, clip=False, regress=0.,
                 stuck=0, stuck_gain=.05, explore_noise=1., explore_boost=2, explore_steps=10, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        if cost not in ('final', 'traj') or agg not in ('mean', 'min') or track not in ('mono', 'window') \
                or refine not in (None, 'cem'):
            raise ValueError(f'bad planner config: cost={cost} agg={agg} track={track} refine={refine}')
        if stuck and (int(explore_boost) < 2 or int(explore_steps) < 1):
            raise ValueError(f'stuck={stuck} needs explore_boost >= 2 and explore_steps >= 1')
        self.candidates, self.tau = candidates, tau
        self.cost, self.lookahead, self.beta, self.gamma, self.agg = cost, lookahead, beta, gamma, agg
        self.track, self.back, self.fwd, self.hold = track, back, fwd, hold
        self.refine, self.iters, self.elites, self.sigma = refine, iters, elites, sigma
        self.warm, self.surprise, self.boost, self.boost_steps, self.calib = warm, surprise, boost, boost_steps, calib
        self.consensus, self.noise, self.dwell = consensus, noise, dwell
        self.clip, self.regress = bool(clip), float(regress)
        self.stuck, self.stuck_gain, self.explore_noise = int(stuck), float(stuck_gain), float(explore_noise)
        self.explore_boost, self.explore_steps = int(explore_boost), int(explore_steps)
        # P6: the raw action bounds [-1, 1] in the policy's normalized action units.
        self.clip_bounds = tuple(torch.as_tensor((v-self.a_mean)/self.a_std, device=self.device)
                                 for v in (-1., 1.))
        self.goals = None

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        if goal_frames is not None and init_frame is None:
            raise ValueError('init_frame is required with goal_frames')
        super().reset(seed)
        self.frames, self.executed, self.index = [], [], 0
        self.last_distance = self.goals = self.gap = None
        self.proposal, self.streak, self.since = 0, 0, 0
        self.plan = self.expect = None
        self.bias, self.errors, self.boost_left, self.surprises = 0., [], 0, 0
        self.q_now = self.penalty = None
        self.regress_changed, self.clip_sum, self.clip_calls = 0, 0., 0
        self.stuck_m, self.best_d, self.stalled, self.explore_left = -1, float('inf'), 0, 0
        self.explores, self.explore_decisions, self.decisions = 0, 0, 0
        self.explore_picked, self.explore_counted = 0, 0
        if goal_frames is not None:
            self.goals = self._encode(np.asarray(goal_frames))
            self.init = self._encode(np.asarray(init_frame)[None])
            prev = torch.cat([self.init, self.goals[:-1]])
            self.gap = (self.goals-prev).square().sum(-1)
            # ponytail: floor at 10% of the median gap so near-duplicate subgoals can't blow up d_j.
            self.ngap = self.gap.clamp(min=.1*float(self.gap.median()))

    def goal_index(self, z, surprised=False):
        before = self.index
        if self.track == 'window':
            self._window_index(z, surprised)
        else:
            while self.index < len(self.goals)-1 and \
                    (z-self.goals[self.index]).square().sum() < self.tau*self.gap[self.index]:
                self.index += 1
        self.since = 0 if self.index != before else self.since+1
        if self.dwell and self.since >= self.dwell and self.index < len(self.goals)-1:
            self.index, self.since = self.index+1, 0
        return self.index

    @torch.no_grad()
    def _encode(self, frames):
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device)[:, None]
        with self._autocast():
            return self.encoder.encode(x)[:, 0].float()

    def _window_index(self, z, surprised=False):
        """H2: target the subgoal after the nearest reached anchor in [m-back, m+fwd]; can move back."""
        last = len(self.goals)-1
        back, hold = (2*self.back, 1) if surprised else (self.back, self.hold)
        anchors, gaps = torch.cat([self.init, self.goals]), torch.cat([self.ngap[:1], self.ngap])
        # Anchor position p holds subgoal p-1 (p=0 is the init frame); being at subgoal p-1 targets subgoal p.
        lo, hi = max(self.index-back, -1)+1, min(self.index+self.fwd, last)+1
        d = (anchors[lo:hi+1]-z).square().sum(-1)/gaps[lo:hi+1]
        p = int(d.argmin())
        proposal = min(lo+p, last) if d[p] < self.tau else self.index
        self.streak = self.streak+1 if proposal == self.proposal else 1
        self.proposal = proposal
        if self.streak >= hold:
            self.index = proposal
        return self.index

    def _observe(self, z):
        """H6/H7: compare z with what the executed plan predicted. Returns True on a surprise."""
        if self.expect is None:
            return False
        r = z-self.expect
        self.bias = self.bias+self.calib*r
        e = float(r.square().sum())
        recent = self.errors[-50:]
        self.errors.append(e)
        return bool(self.surprise) and len(recent) >= 10 and e > self.surprise*float(np.median(recent))

    def diagnostics(self):
        """Per-episode counters of the active extensions, merged into the eval JSON's episode record."""
        d = {}
        if self.surprise:
            d['surprises'] = self.surprises
        if self.regress:
            d['regress_changed'] = self.regress_changed
        if self.clip:
            d['clip_frac'] = round(self.clip_sum/max(self.clip_calls, 1), 6)
        if self.stuck:
            d['explores'] = self.explores
            d['explore_frac'] = round(self.explore_decisions/max(self.decisions, 1), 4)
            if self.explore_counted:
                d['explore_picked'] = round(self.explore_picked/self.explore_counted, 4)
        return d

    def _explore(self, z, m):
        """P8: called once per replan; True if this replan explores."""
        if not self.stuck:
            return False
        d = float((z-self.goals[m]).square().sum()/self.ngap[m])
        if m != self.stuck_m:
            self.stuck_m, self.best_d, self.stalled, self.explore_left = m, d, 0, 0
        elif d < self.best_d-self.stuck_gain:
            self.best_d, self.stalled, self.explore_left = d, 0, 0
        elif self.explore_left == 0:
            self.stalled += 1
            if self.stalled >= self.stuck:
                self.explores, self.explore_left, self.stalled = self.explores+1, self.explore_steps, 0
        if self.explore_left > 0:
            self.explore_left -= 1
            self.explore_decisions += 1
            return True
        return False

    def _count_explore_pick(self, best, base):
        """P8 diagnostic, per exploring replan (plain sampling only; CEM reorders candidates): did one of the
        extra explore-noise candidates (index >= base) win? Separates 'extras never win' from 'extras win
        but do not help'. With equally good extras the expected share is extra/(base+extra)."""
        self.explore_counted += 1
        self.explore_picked += int(best >= base)

    def _noise(self, n, extra=0):
        """Initial sampler noise for n candidates at `noise`, plus `extra` at `explore_noise` (P8)."""
        shape = (self.generate, self.policy.cfg.action_dim)
        x = self.noise*torch.randn(n, *shape, device=self.device, generator=self.generator)
        if extra:
            x = torch.cat([x, self.explore_noise*torch.randn(extra, *shape, device=self.device,
                                                             generator=self.generator)])
        return x

    def _executable(self, blocks):
        """P6: (n, H, A) normalized chunks -> what the environment will execute (raw actions clipped to [-1, 1])."""
        if not self.clip:
            return blocks
        lo, hi = self.clip_bounds
        clipped = torch.maximum(torch.minimum(blocks, hi), lo)
        self.clip_sum += float((clipped != blocks).float().mean())
        self.clip_calls += 1
        return clipped

    def _progress(self, z, m):
        """P7: stage of latent(s) z (..., D) = index of the nearest anchor in [m+1-back, m+1+fwd].
        Anchor 0 is the initial frame and anchor p is subgoal p-1, as in _window_index."""
        anchors, gaps = torch.cat([self.init, self.goals]), torch.cat([self.ngap[:1], self.ngap])
        lo, hi = max(m+1-self.back, 0), min(m+1+self.fwd, len(anchors)-1)
        d = (z[..., None, :]-anchors[lo:hi+1]).square().sum(-1)/gaps[lo:hi+1]
        return lo+d.argmin(-1)

    def _score(self, pred, m):
        """(n, H, D) imagined latents -> (n,) cost, lower is better (P7 regress penalty included)."""
        cost = self._base_score(pred, m)
        if self.regress and self.q_now is not None:
            behind = (self.q_now-self._progress(pred[:, -1], m)).clamp(min=0).to(cost.dtype)
            unit = self.ngap[m] if self.cost == 'final' else 1.
            self.penalty = self.regress*unit*behind
            cost = cost+self.penalty
        return cost

    def _base_score(self, pred, m):
        if self.cost == 'final':
            return (pred[:, -1]-self.goals[m]).square().sum(-1)
        js = torch.arange(m, min(m+self.lookahead, len(self.goals)-1)+1, device=pred.device)
        d = (pred[:, :, None]-self.goals[js]).square().sum(-1)/self.ngap[js]
        c = (d-self.beta*(js-m)).min(-1).values
        if self.agg == 'min':
            return c.min(-1).values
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
        return pred.float()+self.bias if self.calib else pred.float()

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

    def _cem(self, ctx, m, n, extra=0):
        """H4: refine in noise space. Returns (chunks, imagined latents, costs) of the elites, best first."""
        x = self._noise(n, extra)
        n, shape = len(x), x.shape
        keep = None
        for it in range(self.iters):
            if it:
                elite = keep[0][torch.arange(n, device=self.device) % len(keep[0])]
                eps = self.noise*torch.randn(shape, device=self.device, generator=self.generator)
                x = (1-self.sigma**2)**.5*elite+self.sigma*eps
            b = self._executable(self._denoise(ctx.expand(n, -1, -1), x))
            p = self._imagine(b)
            c = self._score(p, m)
            new = x, b, p, c
            if keep is not None:
                new = tuple(torch.cat([k, v]) for k, v in zip(keep, new))
            top = new[3].argsort()[:self.elites]
            keep = tuple(v[top] for v in new)
        return keep[1:]

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames+[z])[-ctx:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        surprised = not self.queue and self._observe(z)
        if surprised:
            self.surprises += 1
            self.plan, self.boost_left = None, self.boost_steps
        m = self.goal_index(z, surprised)
        if self.regress:
            self.q_now = self._progress(z, m)
        if not self.queue:
            self.penalty = None
            pctx = torch.stack([self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history)[None]
            n = self.candidates*(self.boost if self.boost_left > 0 else 1)
            self.boost_left = max(self.boost_left-1, 0)
            self.decisions += 1
            extra = self.candidates*(self.explore_boost-1) if self._explore(z, m) else 0
            pred = cost = None
            if self.refine == 'cem':
                blocks, pred, cost = self._cem(pctx, m, n, extra)
            else:
                # Same draws and Euler loop as policy.sample; noise=1 reproduces it exactly.
                x = self._noise(n, extra)
                n = len(x)
                blocks = self._executable(self._denoise(pctx.expand(n, -1, -1), x))
                if n > 1:
                    pred = self._imagine(blocks)
                    cost = self._score(pred, m)
            best = 0 if cost is None else int(cost.argmin())
            if self.penalty is not None and self.refine != 'cem':
                self.regress_changed += int(best != int((cost-self.penalty).argmin()))
            if self.consensus > 1 and cost is not None and len(cost) > 1:
                top = cost.argsort()[:self.consensus]
                a0 = blocks[top, :self.execute].flatten(1)
                best = int(top[(a0-a0.mean(0)).square().sum(-1).argmin()])
            warm_took = False
            if self.warm and self.plan is not None:
                tail = torch.cat([self.plan[self.execute:], self.plan[-1:].expand(self.execute, -1)])[None]
                tail_pred = self._imagine(tail)
                tail_cost = self._score(tail_pred, m)
                if cost is None or tail_cost[0] < cost[best]:
                    blocks, pred, cost, best, warm_took = tail, tail_pred, tail_cost, 0, True
            if extra and self.refine != 'cem' and not warm_took:
                self._count_explore_pick(best, len(blocks)-extra)
            self.plan, self.last_distance = blocks[best], cost
            self.expect = None if pred is None else pred[best, self.execute-1]
            raw = np.clip(blocks[best, :self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        return block
