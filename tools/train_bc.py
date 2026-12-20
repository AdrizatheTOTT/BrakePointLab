"""Step 1 of the learned driver: behaviour cloning from the rule-based autopilot.

    python tools/train_bc.py                 collects demonstrations, fits the policy, saves runs/bc_driver.zip

The autopilot drives while small random disturbances are added to what the car actually does (so the data
contains recoveries, not only perfect laps). The policy network learns to output the autopilot's command.
Step 2 is tools/train_rl.py --resume runs/bc_driver, which improves this policy with PPO.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from stable_baselines3 import PPO
from bpl.autopilot import Autopilot
from bpl.gym_env import RacingEnv, observe, steer_limit, apply_action
from bpl.paths import RUNS_DIR


def collect(env, episodes, seconds, seed=0, noise=True):
    rng = np.random.default_rng(seed)
    S = env.sim
    X, Y = [], []
    for ep in range(episodes):
        st = int(rng.integers(0, S.track.n))
        S.reset(station=st, speed=float(S.qss["v"][st]) * float(rng.uniform(0.6, 0.95)), on_line=True)
        ap = Autopilot(S)
        ds, dp, hold = 0.0, 0.0, 0
        for k in range(int(seconds * 200)):
            c = ap.control()
            label = np.array([np.clip(c["steer"] / steer_limit(S), -1, 1), c["throttle"] - c["brake"]], np.float32)
            if k % env.n_sub == 0:
                X.append(observe(S)); Y.append(label)
                if noise:
                    if hold <= 0 and rng.random() < 0.06:          # a short push away from the autopilot's command
                        ds, dp, hold = float(rng.normal(0, 0.25)), float(rng.normal(0, 0.25)), int(rng.integers(2, 8))
                    hold -= 1
                    if hold <= 0:
                        ds, dp = 0.0, 0.0
            apply_action(S, np.clip(label + [ds, dp], -1, 1))
            S.step()
            if abs(S.lat) > S.track.half_width + 6:
                break
    return np.array(X), np.array(Y)


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--episodes", type=int, default=60)
    ap_.add_argument("--seconds", type=float, default=30.0)
    ap_.add_argument("--epochs", type=int, default=60)
    a = ap_.parse_args()
    torch.set_num_threads(2); torch.manual_seed(0)
    env = RacingEnv()
    X, Y = collect(env, a.episodes, a.seconds)
    Xc, Yc = collect(env, 6, 70.0, seed=1, noise=False)
    X, Y = np.vstack([X, Xc]), np.vstack([Y, Yc])
    np.savez_compressed(os.path.join(RUNS_DIR, "demos.npz"), obs=X, act=Y)
    print("demonstrations:", X.shape)
    model = PPO("MlpPolicy", env, n_steps=2048, batch_size=512, n_epochs=6, gamma=0.995, gae_lambda=0.95,
                learning_rate=5e-5, clip_range=0.1, ent_coef=0.0, seed=0, device="cpu",
                policy_kwargs=dict(net_arch=[128, 128], log_std_init=-2.0))
    pol = model.policy
    params = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
    opt = torch.optim.Adam(params, lr=1e-3)
    Xt, Yt = torch.as_tensor(X), torch.as_tensor(Y)
    n = len(Xt)
    for ep in range(a.epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for b in range(0, n, 256):
            idx = perm[b:b + 256]
            mean = pol.action_net(pol.mlp_extractor.forward_actor(pol.extract_features(Xt[idx])))
            loss = torch.nn.functional.mse_loss(mean, Yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(idx)
        if ep % 10 == 0 or ep == a.epochs - 1:
            print(f"epoch {ep:3d}  imitation loss {tot / n:.5f}")
    out = os.path.join(RUNS_DIR, "bc_driver")
    model.save(out)
    print("saved", out + ".zip")
