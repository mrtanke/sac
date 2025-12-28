import argparse

import gymnasium as gym
import numpy as np
import torch

from enjoy_sac_policy import load_agent


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained SAC policy with human rendering.")
    parser.add_argument("--env_id", type=str, default="Pendulum-v1")
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    agent = load_agent(args.ckpt_path, device)
    env = gym.make(args.env_id, render_mode="human")

    returns = []
    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        done = False
        ep_ret = 0.0
        while not done:
            act = agent.act(obs, deterministic=True)
            obs, rew, terminated, truncated, info = env.step(act)
            done = terminated or truncated
            ep_ret += float(rew)
        returns.append(ep_ret)
        print(f"Episode {ep + 1}/{args.episodes}: return={ep_ret:.2f}")

    env.close()
    print(f"Avg return over {args.episodes} episode(s): {float(np.mean(returns)):.2f}")


if __name__ == "__main__":
    main()
