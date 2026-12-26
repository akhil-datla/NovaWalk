"""Train the walking policy. Needs an NVIDIA GPU, for example on Google Colab:  python train.py"""
import argparse

from novawalk.ppo import train

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=250_000_000, help="the most steps to train for; it stops earlier when nothing improves")
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="policies/new")
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--resume", action="store_true", help="continue from the last checkpoint in --out")
    a = p.parse_args()
    train(a.steps, a.seed, a.out, max_minutes=a.max_minutes, cfg=dict(num_envs=a.envs), resume=a.resume)
