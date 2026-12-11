"""Simulator oracle for the goal planner (analysis only; it uses privileged simulator state).

At a replan, each candidate chunk is run in the simulator, its end frame is encoded, and the simulator is
rewound. Per candidate it logs the imagined cost, the real cost ||z_end - g_m||^2 and the task progress
(boxes placed, tower height).

Modes:
  log       the planner acts; every --every-th replan is also simulated and logged
  act-real  execute the candidate with the lowest real cost
  act-task  execute the candidate with the most boxes placed, then the highest tower (within HEIGHT_TOL),
            then the lowest real cost

Same scenes, seeds, horizon and metric as evaluate.py.
  python -m assignment.training.planning.oracle checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
      --world-model checkpoints/jepa/smwm-c3/model.pt --goals dataset/goals/scripted-val300-every80/goals.npz \
      --config '{"noise":0.6}' --mode log --every 5 --scenes 50 --sample-seeds 0 --workers 16 --out-dir runs/oracle
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import time

import mujoco
import numpy as np

from assignment.training.planning.evaluate import code_version, init_worker, make_agent, scene_goal_frames, summarize, tag


def snapshot(tenv):
    e = tenv.env
    from assignment.training.data.task import STATE_SPEC
    state = np.empty(mujoco.mj_stateSize(e.model, STATE_SPEC))
    mujoco.mj_getState(e.model, e.data, state, STATE_SPEC)
    return dict(state=state, targets=e.targets.copy(), elapsed=e.elapsed_steps, history=list(e.history),
                status=e.status, warnings=e.data.warning.number.copy(),
                task=(tenv.steps, tenv.hold, tenv.members.copy(), tenv.phi, tenv.levels.copy(), tenv.ground.copy()))


def restore(tenv, snap):
    e = tenv.env
    from assignment.training.data.task import STATE_SPEC
    mujoco.mj_setState(e.model, e.data, snap['state'], STATE_SPEC)
    mujoco.mj_forward(e.model, e.data)
    e.targets, e.elapsed_steps, e.status = snap['targets'].copy(), snap['elapsed'], snap['status']
    e.history.clear()
    e.history.extend(snap['history'])
    e.data.warning.number[:] = snap['warnings']
    tenv.steps, tenv.hold, members, tenv.phi, levels, ground = snap['task']
    tenv.members, tenv.levels, tenv.ground = members.copy(), levels.copy(), ground.copy()


class Oracle:
    """agent.chooser that simulates the candidates, logs them and picks per mode."""

    def __init__(self, mode, every, tenv, agent, horizon):
        self.mode, self.every, self.tenv, self.agent, self.horizon = mode, every, tenv, agent, horizon
        self.replans, self.records, self.step, self.placed, self.height = 0, [], 0, 0, 0.

    def frame_latent(self):
        frame = np.concatenate(list(self.tenv.env.render()), axis=1)
        return self.agent._encode(frame[None])[0]

    def roll(self, actions, goal):
        placed = most = None
        height, ok = None, True
        try:
            for a in actions:
                _, _, terminated, _, info = self.tenv.step(a)
                placed, height = int(info['placed']), float(info['height'])
                most = placed if most is None else max(most, placed)
                if terminated:
                    break
            real = float((self.frame_latent()-goal).square().sum())
        except RuntimeError:
            ok, real = False, None
        return dict(real=real, placed=placed, most=most, height=height, ok=ok)

    def __call__(self, blocks, cost, m, best):
        from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
        self.replans += 1
        if self.mode == 'log' and self.replans % self.every:
            return best
        n_steps = blocks.size(1)*STRIDE
        env = self.tenv.env
        if min(self.horizon-self.step, env.max_steps-env.elapsed_steps)-1 < n_steps:
            return best
        a = self.agent
        raw = np.clip(blocks.cpu().numpy()*a.a_std+a.a_mean, -1, 1).reshape(len(blocks), n_steps, RAW_ACTION_DIM)
        goal, snap = a.goals[m], snapshot(self.tenv)
        rolls = []
        for chunk in raw:
            rolls.append(self.roll(chunk, goal))
            restore(self.tenv, snap)
        real = [r['real'] for r in rolls]
        ok = [i for i, r in enumerate(rolls) if r['ok']]
        pick = best
        if ok and self.mode == 'act-real':
            pick = min(ok, key=lambda i: real[i])
        elif ok and self.mode == 'act-task':
            pick = task_pick(rolls, ok, real)
        self.records.append(dict(
            step=self.step, m=int(m), gap=round(float(a.ngap[m]), 4), planner=int(best), pick=int(pick),
            placed_now=self.placed, height_now=round(self.height, 4),
            wm=[round(float(c), 4) for c in cost.tolist()],
            real=[None if r is None else round(r, 4) for r in real],
            placed=[r['placed'] for r in rolls], most=[r['most'] for r in rolls],
            height=[None if r['height'] is None else round(r['height'], 4) for r in rolls],
            ok=[r['ok'] for r in rolls]))
        return pick


HEIGHT_TOL = .005  # m; rollouts of the same tower settle differently by under 1 mm, so treat that as a tie


def task_pick(rolls, ok, real):
    """Most boxes placed; among those, towers within HEIGHT_TOL of the highest; then the lowest real cost."""
    most = max(rolls[i]['placed'] for i in ok)
    top = [i for i in ok if rolls[i]['placed'] == most]
    tall = max(rolls[i]['height'] for i in top)
    return min((i for i in top if rolls[i]['height'] >= tall-HEIGHT_TOL), key=lambda i: real[i])


def run_episode(job):
    kind, checkpoint, world_model, config, seed, task_kwargs, resolution, goals, sample_seed, mode, every = job
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    agent = make_agent(kind, checkpoint, world_model, config)
    episode_seed = seed + 1_000_000*sample_seed
    goal_frames, init_frame = scene_goal_frames(goals, seed)
    agent.reset(goal_frames, init_frame, episode_seed)
    task = TaskConfig(**task_kwargs)
    env = StackTaskEnv(task, seed)
    env.reset(('init', seed))
    env.env.resolution = resolution
    oracle = Oracle(mode, every, env, agent, task.horizon)
    agent.chooser = oracle
    max_placed, info, success, start, agent_s = 0, {}, False, time.time(), 0.
    stage_steps = []
    try:
        for step in range(task.horizon):
            oracle.step = step
            if step % STRIDE == 0:
                frame = np.concatenate(list(env.env.render()), axis=1)
                t0 = time.time()
                block = agent.step(frame)
                agent_s += time.time()-t0
            _, _, terminated, truncated, info = env.step(block[step % STRIDE])
            oracle.placed, oracle.height = int(info['placed']), float(info['height'])
            while len(stage_steps) < info['placed']:
                stage_steps.append(step+1)
            max_placed = max(max_placed, info['placed'])
            if terminated or truncated:
                success = bool(info['success'])
                break
    finally:
        agent.chooser = None
        env.close()
    return dict(scene_seed=seed, success=success, steps=step+1, max_placed=int(max_placed),
                goal_index=agent.index, goals=len(goal_frames), final_count=int(info.get('count', 0)),
                stage_steps=stage_steps, grasp_steps=0, lifted_steps=0, ground_falls=0,
                agent_s=round(agent_s, 1), seconds=round(time.time()-start, 1), oracle=oracle.records)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--world-model', type=Path, required=True)
    p.add_argument('--goals', type=Path, required=True)
    p.add_argument('--config', default='{"noise":0.6}', help='JSON planner kwargs')
    p.add_argument('--mode', choices=('log', 'act-real', 'act-task'), default='log')
    p.add_argument('--every', type=int, default=5, help='log mode: evaluate every N-th replan')
    p.add_argument('--split', default='val')
    p.add_argument('--start-seed', type=int, default=100000)
    p.add_argument('--first-scene', type=int, default=0, help='Skip this many split scenes (to shard across machines)')
    p.add_argument('--scenes', type=int, default=50)
    p.add_argument('--target-count', type=int, default=4)
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--resolution', type=int, default=128)
    p.add_argument('--sample-seeds', type=int, nargs='+', default=[0])
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--out-dir', type=Path, required=True)
    args = p.parse_args()
    from assignment.training.data.signals import scene_split
    seeds, seed = [], args.start_seed
    while len(seeds) < args.first_scene+args.scenes:
        if scene_split(seed) == args.split:
            seeds.append(seed)
        seed += 1
    seeds = seeds[args.first_scene:]
    task = dict(target_count=args.target_count, horizon=args.horizon, terminate_on_ground=False)
    config = json.loads(args.config)
    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=init_worker,
                             initargs=(ctx.Value('i', 0), [0])) as pool:
        for sample_seed in args.sample_seeds:
            name = (f'oracle-{args.mode}{args.every if args.mode == "log" else ""}.{tag(config)}.{args.split}'
                    f'.scenes{args.first_scene}-{args.first_scene+args.scenes}.sample{sample_seed}')
            t0 = time.time()
            jobs = [('goal', str(args.checkpoint), str(args.world_model), config, s, task, args.resolution,
                     str(args.goals), sample_seed, args.mode, args.every) for s in seeds]
            results = list(pool.map(run_episode, jobs))
            summary = summarize(results, args.target_count)
            summary['mean_max_placed'] = float(np.mean([r['max_placed'] for r in results]))
            report = dict(code=code_version(), mode=args.mode, every=args.every, config=config, split=args.split,
                          sample_seed=sample_seed, seeds=[seeds[0], seeds[-1]], task=task, summary=summary,
                          wall_s=round(time.time()-t0, 1), episodes=results)
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir/f'{name}.json').write_text(json.dumps(report))
            print(json.dumps(dict(mode=args.mode, config=config, sample_seed=sample_seed,
                                  mean_max_placed=summary['mean_max_placed'], wall_s=report['wall_s'])), flush=True)


if __name__ == '__main__':
    main()
