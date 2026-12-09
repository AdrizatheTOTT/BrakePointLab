"""Train a learned driver with PPO on the same MuJoCo car (optional, takes a while on a laptop CPU).

    pip install gymnasium stable-baselines3
    python tools/train_rl.py --steps 2000000

The rule-based autopilot in bpl/autopilot.py is the baseline to beat: log both lap times in your write-up.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from bpl.gym_env import RacingEnv
from bpl.paths import RUNS_DIR

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--envs", type=int, default=4)
    a = ap.parse_args()
    env = VecMonitor(SubprocVecEnv([RacingEnv for _ in range(a.envs)]))
    model = PPO("MlpPolicy", env, n_steps=1024, batch_size=512, gamma=0.995, learning_rate=3e-4, verbose=1,
                policy_kwargs=dict(net_arch=[128, 128]))
    model.learn(a.steps)
    out = os.path.join(RUNS_DIR, "ppo_driver")
    model.save(out)
    print("saved", out + ".zip")
