"""Train a learned driver with PPO on the same MuJoCo car.

    pip install gymnasium stable-baselines3
    python tools/train_rl.py --steps 2000000            fresh run
    python tools/train_rl.py --resume runs/bc_driver    start from the imitation policy (tools/train_bc.py)
    python tools/train_rl.py --resume runs/ppo_driver   continue a saved policy

A checkpoint is saved every 100 000 steps in runs/ppo_ckpt/, and the episode log in runs/ppo_monitor.csv,
so the run can be stopped at any time. Evaluate with tools/eval_rl.py.
The rule-based autopilot in bpl/autopilot.py is the baseline to beat.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from bpl.gym_env import RacingEnv
from bpl.paths import RUNS_DIR

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--critic-steps", type=int, default=60_000,
                    help="when resuming: steps during which only the value network learns (the imitation policy has none)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    env = VecMonitor(SubprocVecEnv([RacingEnv for _ in range(a.envs)]), os.path.join(RUNS_DIR, "ppo_monitor.csv"))
    if a.resume:
        model = PPO.load(a.resume, env=env)
    else:
        model = PPO("MlpPolicy", env, n_steps=2048, batch_size=512, n_epochs=8, gamma=0.995, gae_lambda=0.95,
                    learning_rate=3e-4, ent_coef=0.0, seed=a.seed, verbose=1,
                    policy_kwargs=dict(net_arch=[128, 128], log_std_init=-0.7))
    ck = CheckpointCallback(save_freq=max(100_000 // a.envs, 1), save_path=os.path.join(RUNS_DIR, "ppo_ckpt"),
                            name_prefix="ppo")
    if a.resume and a.critic_steps > 0:
        actor = list(model.policy.mlp_extractor.policy_net.parameters()) + list(model.policy.action_net.parameters()) \
            + [model.policy.log_std]
        for p in actor:
            p.requires_grad_(False)
        model.learn(a.critic_steps, reset_num_timesteps=False)
        for p in actor:
            p.requires_grad_(True)
    model.learn(a.steps, callback=ck, reset_num_timesteps=False if a.resume else True)
    out = os.path.join(RUNS_DIR, "ppo_driver")
    model.save(out)
    print("saved", out + ".zip")
