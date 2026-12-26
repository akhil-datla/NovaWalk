"""Proximal Policy Optimization (PPO) for a policy with a memory, in one file."""
import json
import os
import pickle
import time
from pathlib import Path

# JAX normally grabs 75% of the GPU at startup. Leave room for Warp, which does the physics.
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.55")

import jax                        # noqa: E402
import jax.numpy as jp           # noqa: E402
import numpy as np                # noqa: E402
import optax                      # noqa: E402

from .env import CRITIC_SIZE, Env  # noqa: E402
from .policy import BODY_SIZE, EYE, HEAD, MEMORY, average, both_sides, decide, look, network, remember   # noqa: E402
from .vision import VIEW_SIZE     # noqa: E402

CFG = dict(num_envs=4096, unroll=24, epochs=4, minibatches=4, lr=5e-4, gamma=0.99, lam=0.95,
           clip=0.2, entropy=0.004, target_kl=0.012, critic=(384, 256, 128), init_std=0.5)


# ---- tiny neural networks --------------------------------------------------------
def layer(rng, a, b, scale):
    return jax.nn.initializers.orthogonal(scale)(rng, (a, b)), jp.zeros(b)


def init_actor(rng):
    k = jax.random.split(rng, 6)
    x = BODY_SIZE + EYE + MEMORY
    p = {}
    p["eye_w"], p["eye_b"] = layer(k[0], VIEW_SIZE, EYE, np.sqrt(2))
    p["gate_w"], p["gate_b"] = layer(k[1], x, 2 * MEMORY, 1.0)
    p["gate_b"] = p["gate_b"].at[:MEMORY].set(-1.0)          # start out remembering
    p["new_w"], p["new_b"] = layer(k[2], x, MEMORY, 1.0)
    p["head_w"], p["head_b"] = layer(k[3], BODY_SIZE + MEMORY, HEAD, np.sqrt(2))
    p["out_w"], p["out_b"] = layer(k[4], HEAD, 8, 0.01)
    return p


def init_critic(rng, sizes):
    keys = jax.random.split(rng, len(sizes))
    return [layer(k, a, b, 1.0 if i == len(sizes) - 2 else np.sqrt(2)) for i, (k, a, b) in enumerate(zip(keys, sizes[:-1], sizes[1:]))]


def critic(layers, st, x):
    x = Stats.scale(st, x)
    for i, (w, b) in enumerate(layers):
        x = x @ w + b
        if i < len(layers) - 1:
            x = jax.nn.elu(x)
    return x[..., 0]


def act(params, st, obs, memory):
    """The policy's preferred action and its new memory. The same function as on the robot."""
    return network(params["actor"], obs, *Stats.for_policy(st), memory, jp)


def log_prob(mean, log_std, a):
    return jp.sum(-0.5 * ((a - mean) / jp.exp(log_std)) ** 2 - log_std - 0.5 * jp.log(2 * jp.pi), -1)


class Stats:
    """Running mean and variance, used to scale the network inputs."""
    @staticmethod
    def init(n):
        return jp.zeros(n), jp.ones(n), jp.array(1e-2)

    @staticmethod
    def update(st, x):
        mean, var, count = st
        x = x.reshape(-1, x.shape[-1])
        n, m, v = x.shape[0], x.mean(0), x.var(0)
        tot, d = count + n, m - mean
        return mean + d * n / tot, (var * count + v * n + d ** 2 * count * n / tot) / tot, tot

    @staticmethod
    def scale(st, x):
        return jp.clip((x - st[0]) / jp.sqrt(st[1] + 1e-4), -5, 5)

    @staticmethod
    def for_policy(st):
        """The distance picture already runs from 0 to 1, so it stays as it is."""
        n = VIEW_SIZE
        return jp.concatenate([st[0], jp.zeros(n)]), jp.concatenate([jp.sqrt(st[1] + 1e-4), jp.ones(n)])


def save_policy(path, params, stats):
    mean, std = Stats.for_policy(stats)
    out = dict(obs_mean=mean, obs_std=std, **params["actor"])
    np.savez(path, **{k: np.asarray(v, np.float32) for k, v in out.items()})


class Plateau:
    """Notices when training stops paying off. Every `block` steps it compares the course score with the best one so far."""

    def __init__(self, block=50_000_000, patience=3, gain=0.01):
        self.block, self.patience, self.gain = block, patience, gain
        self.scores, self.best, self.waited, self.blocks = [], -1.0, 0, 0

    def update(self, row):
        """Give it every log line. Returns True once nothing has improved for `patience` blocks."""
        self.scores.append((row["level"] / 9 + row["hard_finished"] / max(row["hard_done"], 1e-9)) / 2)
        if row["steps"] < (self.blocks + 1) * self.block:
            return False
        score, self.scores, self.blocks = float(np.mean(self.scores)), [], row["steps"] // self.block
        better = score > self.best + self.gain
        self.best, self.waited = max(score, self.best), 0 if better else self.waited + 1
        print(f"          course score {score:.3f}, best {self.best:.3f}" + ("" if better else f"  (no progress for {self.waited} of {self.patience} checks)"), flush=True)
        return self.waited >= self.patience


def train(steps=250_000_000, seed=0, out="policies", log_every=10, max_minutes=None, cfg=None, resume=False):
    c = {**CFG, **(cfg or {})}
    out = Path(out)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    env = Env(c["num_envs"], seed)
    n_env = c["num_envs"]
    rng = jax.random.PRNGKey(seed)
    rng, k_a, k_c, k_dr, k_rs = jax.random.split(rng, 5)
    params = dict(actor=init_actor(k_a), critic=init_critic(k_c, (CRITIC_SIZE, *c["critic"], 1)),
                  log_std=jp.full(8, np.log(c["init_std"])))
    opt = optax.inject_hyperparams(lambda learning_rate: optax.chain(
        optax.clip_by_global_norm(1.0), optax.adam(learning_rate)))(learning_rate=c["lr"])

    # One slightly different robot per environment.
    fields, seen, extras = jax.vmap(env.randomize)(jax.random.split(k_dr, n_env))
    axes = jax.tree.map(lambda _: None, env.model).replace(**{k: 0 for k in fields})
    models = env.model.replace(**fields)
    v_pack = jax.vmap(env.pack)
    zero = jp.zeros(4)
    first_critic = jax.vmap(lambda s, p: env.critic_obs(s, p, 0., 0., zero))

    def rollout(params, stats, carry, rng):
        def one(carry, k):
            s, cobs, memory, tick = carry
            obs = v_pack(s)
            mean, memory2 = act(params, stats[0], obs, memory)
            a = mean + jp.exp(params["log_std"]) * jax.random.normal(k, mean.shape)
            s2, r, fell, tout, next_cobs, info = env.step(models, axes, extras, seen, s, a, tick)
            done = fell | tout
            fresh = jp.where(done[:, None], first_critic(s2, seen), next_cobs)
            memory2 = jp.where(done[None, :, None], 0.0, memory2)          # a new start, a blank memory
            tr = dict(obs=obs, cobs=cobs, a=a, logp=log_prob(mean, params["log_std"], a), r=r, mean=mean,
                      v=critic(params["critic"], stats[1], cobs), nv=critic(params["critic"], stats[1], next_cobs), fell=fell, done=done)
            return (s2, fresh, memory2, tick + 1), (tr, jax.tree.map(jp.mean, info))
        return jax.lax.scan(one, carry, jax.random.split(rng, c["unroll"]))

    def advantages(tr):
        def back(g, t):
            delta = t["r"] + c["gamma"] * t["nv"] * (1 - t["fell"]) - t["v"]
            g = delta + c["gamma"] * c["lam"] * (1 - t["done"]) * g
            return g, g
        _, adv = jax.lax.scan(back, jp.zeros(n_env), tr, reverse=True)
        return adv, adv + tr["v"]

    def replay(params, st, b):
        """Run the policy through the recorded steps again, memory included. Arrays are (time, robot, ...)."""
        p = params["actor"]
        x = look(p, both_sides(b["obs"], *Stats.for_policy(st), jp), jp)              # (2, time, robot, ...)

        def one(memory, now):
            x, done = now
            memory = remember(p, x, memory, jp)
            return jp.where(done[None, :, None], 0.0, memory), memory
        _, memory = jax.lax.scan(one, b["memory"], (x.swapaxes(0, 1), b["done"]))
        return average(decide(p, x, memory.swapaxes(0, 1), jp))

    def loss_fn(params, stats, b, progress):
        mean, log_std = replay(params, stats[0], b), params["log_std"]
        ratio = jp.exp(log_prob(mean, log_std, b["a"]) - b["logp"])
        adv = (b["adv"] - b["adv"].mean()) / (b["adv"].std() + 1e-6)
        pg = -jp.minimum(ratio * adv, jp.clip(ratio, 1 - c["clip"], 1 + c["clip"]) * adv).mean()
        vf = 0.5 * jp.mean((critic(params["critic"], stats[1], b["cobs"]) - b["ret"]) ** 2)
        kl = jp.mean(jp.sum((mean - b["mean"]) ** 2, -1) / (2 * jp.exp(2 * log_std).mean()))
        explore = c["entropy"] * jp.where(progress < 0.5, 1.0, 0.5 * (1 - progress))      # explore first, settle in the second half
        return pg + vf - explore * jp.sum(log_std), kl

    @jax.jit
    def iteration(params, opt_state, stats, carry, rng, progress):
        k_roll, k_perm = jax.random.split(rng)
        memory = carry[2]
        carry, (tr, info) = rollout(params, stats, carry, k_roll)
        adv, ret = advantages(tr)
        batch = {k: tr[k] for k in ("obs", "cobs", "a", "logp", "mean", "done")} | dict(adv=adv, ret=ret)
        target_kl = c["target_kl"] * jp.where(progress < 0.5, 1.0, 1 - 0.75 * progress)      # smaller, safer updates in the second half

        def minibatch(st, idx):                                  # a minibatch is a group of robots, not of moments
            params, opt_state = st
            b = jax.tree.map(lambda x: x[:, idx], batch) | dict(memory=memory[:, idx])
            (_, kl), g = jax.value_and_grad(loss_fn, has_aux=True)(params, stats, b, progress)
            lr = opt_state.hyperparams["learning_rate"]     # steer the step size towards the target KL
            lr = jp.where(kl > 1.5 * target_kl, lr / 1.2, jp.where(kl < target_kl / 1.5, lr * 1.2, lr))
            opt_state.hyperparams["learning_rate"] = jp.clip(lr, 1e-5, 1e-3)
            up, opt_state = opt.update(g, opt_state, params)
            params = optax.apply_updates(params, up)
            params["log_std"] = jp.clip(params["log_std"], np.log(0.08), np.log(1.0))
            return (params, opt_state), kl

        def epoch(st, k):
            return jax.lax.scan(minibatch, st, jax.random.permutation(k, n_env).reshape(c["minibatches"], -1))
        (params, opt_state), kl = jax.lax.scan(epoch, (params, opt_state), jax.random.split(k_perm, c["epochs"]))
        new_stats = (Stats.update(stats[0], tr["obs"][..., :BODY_SIZE]), Stats.update(stats[1], tr["cobs"]))
        log = dict(reward=tr["r"].mean() / 0.02, kl=kl.mean(), std=jp.exp(params["log_std"]).mean(),
                   lr=opt_state.hyperparams["learning_rate"], **jax.tree.map(jp.mean, info))
        return params, opt_state, new_stats, carry, log

    opt_state, stats = opt.init(params), (Stats.init(BODY_SIZE), Stats.init(CRITIC_SIZE))
    level, history, first_it, minutes, plateau, finish_from = jp.zeros(n_env, int), [], 0, 0.0, Plateau(), None
    saved = out / "resume.pkl"
    if resume and saved.exists():
        params, opt_state, stats, level, history, first_it, minutes, rng, plateau, finish_from = pickle.loads(saved.read_bytes())
        print(f"Continuing from update {first_it}.", flush=True)
    else:
        save_policy(out / "checkpoints" / "step_0000", params, stats[0])
    s = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.fold_in(k_rs, first_it), n_env), extras["open"], level)
    s = s._replace(step=jax.random.randint(k_rs, (n_env,), 0, 1100))            # do not let everybody finish at the same time
    carry = (s, first_critic(s, seen), jp.zeros((2, n_env, MEMORY)), jp.zeros((), int))

    per_iter = n_env * c["unroll"]
    iters = max(1, int(np.ceil(steps / per_iter)))
    snapshots = [int(steps * f) for f in (0.01, 0.05, 0.20) if steps * f > first_it * per_iter]    # to show the learning progress
    updates = c["epochs"] * c["minibatches"]
    print(f"Training {n_env} robots on {jax.devices()[0].device_kind}: {iters:,} rounds, {iters * updates:,} network updates. "
          "The first step compiles for a few minutes...", flush=True)
    start, cool = None, max(1, iters // 12)       # the last twelfth of the training: small, careful updates
    for it in range(first_it, iters):
        rng, k = jax.random.split(rng)
        progress = it / iters if finish_from is None else finish_from[1] + (1 - finish_from[1]) * min(1.0, (it - finish_from[0]) / cool)
        params, opt_state, stats, carry, log = iteration(params, opt_state, stats, carry, k, progress)
        if start is None:
            jax.block_until_ready(log)
            start, first = time.time(), it + 1        # do not count compile time
        while snapshots and (it + 1) * per_iter >= snapshots[0]:
            save_policy(out / "checkpoints" / f"step_{round(snapshots.pop(0) / 1e6):04d}", params, stats[0])
        if it % log_every == 0 or it == iters - 1:
            row = {k: round(float(v), 5) for k, v in log.items()}
            mins = minutes + (time.time() - start) / 60
            row.update(steps=(it + 1) * per_iter, updates=(it + 1) * updates, minutes=round(mins, 3))
            history.append(row)
            if not np.isfinite(row["reward"]):
                raise SystemExit("Training produced invalid numbers. Run train.py again with --resume to go back to the last checkpoint.")
            sps = (it + 1 - first) * per_iter / max(time.time() - start, 1e-9)
            share = lambda a, b: 100 * row[a] / max(row[b], 1e-9)
            print(f"{row['steps']/1e6:7.1f}M  reward {row['reward']:6.3f}  course level {row['level'] + 1:4.1f}/10  "
                  f"finished {share('finished', 'course_done'):3.0f}%  hardest {share('hard_finished', 'hard_done'):3.0f}%  "
                  f"speed err {row['speed_error']*100:5.2f} cm/s  falls/s {row['fell']*50:.3f}  bump {row['r_bump']:.2f}  "
                  f"std {row['std']:.2f}  kl {row['kl']:.4f}  {sps/1e3:.0f}k steps/s", flush=True)
            if finish_from is None and plateau.update(row) and it + cool < iters:
                finish_from = (it, progress)
                print(f"No more progress. Fine-tuning for another {cool * per_iter / 1e6:.0f}M steps, and then we are done.", flush=True)
            if it % (10 * log_every) == 0 or it == iters - 1:
                save_policy(out / "novawalk.npz", params, stats[0])
                (out / "training_log.json").write_text(json.dumps(dict(config=c, seed=seed, log=history)))
                tmp = out / "resume.tmp"
                tmp.write_bytes(pickle.dumps(jax.device_get((params, opt_state, stats, carry[0].level, history, it + 1, mins, rng, plateau, finish_from))))
                tmp.replace(saved)
            if finish_from is not None and it >= finish_from[0] + cool:
                break
            if max_minutes and mins > max_minutes:
                print("time limit reached")
                break
    save_policy(out / "novawalk.npz", params, stats[0])
    save_policy(out / "checkpoints" / f"step_{round(history[-1]['steps'] / 1e6):04d}", params, stats[0])
    (out / "training_log.json").write_text(json.dumps(dict(config=c, seed=seed, log=history)))
    print("TRAINING FINISHED", flush=True)
    return params, stats, history
