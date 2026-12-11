"""Build the offline RL dataset (paper-style reward, TRUE subgoals) for the subgoal-conditioned policy.

Output: data/offline/<split>.npz with flat per-transition arrays (images are NOT copied; read them with ep + t
from data/<split>/<names[ep]>.npz):
  ep, t, kp (K,2) px at t, kp_next at t+1, target (K,2) = current subgoal, next_target, stage, J,
  action (7), state (7), reward, done
and per-episode arrays: names, ep_goals (E,11,K,2) true subgoals (zero padded), ep_J, ep_return, ep_done.
Prints a sanity summary. Reference for the val split with the defaults (theta 10, lmax 50, bonuses 1 / 5):
mean return per episode 17.24 (from scripts/14_reward_check.py, true subgoals, subgoals_k4_m3_M12).
"""
import argparse, glob
from pathlib import Path

import numpy as np

from kawm.planning.reward import make_reward, replay_steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--sg", default="subgoals_k4_m3_M12")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--theta", type=float, default=10.0)
    ap.add_argument("--lmax", type=float, default=50.0)
    ap.add_argument("--stage-bonus", type=float, default=1.0)
    ap.add_argument("--final-bonus", type=float, default=5.0)
    a = ap.parse_args()

    r_dense = make_reward(a.lmax)
    out_dir = Path(a.data) / "offline"
    out_dir.mkdir(parents=True, exist_ok=True)
    defaults = (a.theta, a.lmax, a.stage_bonus, a.final_bonus) == (10.0, 50.0, 1.0, 5.0)

    for split in a.splits:
        names, ep_goals, ep_J, ep_ret, ep_done, kept = [], [], [], [], [], []
        cols = {k: [] for k in ["ep", "t", "kp", "kp_next", "target", "next_target", "stage", "J",
                                "action", "state", "reward", "done"]}
        skipped = {"filter": 0, "length": 0}
        for f in sorted(glob.glob(f"{a.data}/{a.sg}/{split}/ep_*.npz")):
            name = Path(f).stem
            with np.load(f) as d:
                sg, kp = d["subgoals"].astype(np.float64), d["kp_tracks"].astype(np.float64)
            J = len(sg) - 1
            if sg.shape[1] != a.k or not (2 <= J <= 11):
                skipped["filter"] += 1
                continue
            with np.load(f"{a.data}/{split}/{name}.npz", allow_pickle=True) as d:
                act, st = d["actions"].astype(np.float32), d["states"].astype(np.float32)
            if len(act) != len(kp):
                skipped["length"] += 1
                continue
            goals = sg[1:]
            r = replay_steps(kp, goals, r_dense, a.theta, a.stage_bonus, a.final_bonus)
            n = len(r["stage"])
            if n == 0:
                skipped["filter"] += 1
                continue
            e = len(names)
            names.append(name)
            ts = np.arange(n)
            stage, nxt = np.array(r["stage"]), np.array(r["next_stage"])
            cols["ep"].append(np.full(n, e)); cols["t"].append(ts)
            cols["kp"].append(kp[ts]); cols["kp_next"].append(kp[ts + 1])
            cols["target"].append(goals[stage]); cols["next_target"].append(goals[np.minimum(nxt, J - 1)])
            cols["stage"].append(stage); cols["J"].append(np.full(n, J))
            cols["action"].append(act[ts]); cols["state"].append(st[ts])
            cols["reward"].append(np.array(r["reward"], dtype=np.float32)); cols["done"].append(np.array(r["done"]))
            eg = np.zeros((11, a.k, 2)); eg[:J] = goals
            ep_goals.append(eg); ep_J.append(J)
            ep_ret.append(float(sum(r["reward"]))); ep_done.append(bool(r["done"][-1]))
            kept.append(n / (len(kp) - 1))

        flat = {k: np.concatenate(v) for k, v in cols.items()}
        for k in ("kp", "kp_next", "target", "next_target"):
            flat[k] = flat[k].astype(np.float32)
        np.savez_compressed(out_dir / f"{split}.npz", names=np.array(names), ep_goals=np.stack(ep_goals).astype(np.float32),
                            ep_J=np.array(ep_J), ep_return=np.array(ep_ret), ep_done=np.array(ep_done),
                            theta=a.theta, lmax=a.lmax, stage_bonus=a.stage_bonus, final_bonus=a.final_bonus, **flat)

        N, E = len(flat["t"]), len(names)
        bonus_share = float((flat["reward"] >= a.stage_bonus).mean())
        print(f"\n=== {split} -> {out_dir / (split + '.npz')} ===")
        print(f"episodes {E} (skipped: filter {skipped['filter']}, length mismatch {skipped['length']}) | "
              f"transitions {N} | per episode mean {N / E:.1f}, min {np.bincount(flat['ep']).min()}, max {np.bincount(flat['ep']).max()}")
        print(f"episodes that complete all stages: {np.mean(ep_done) * 100:.1f}% | share of each episode kept "
              f"(transitions / frames): mean {np.mean(kept):.2f}, min {np.min(kept):.2f}")
        ref = "  (reference 17.24)" if (split == "val" and defaults) else ""
        print(f"mean return per episode {np.mean(ep_ret):.2f}{ref}")
        rw = flat["reward"]
        print(f"per-step reward: mean {rw.mean():.3f} | min {rw.min():.3f} | max {rw.max():.3f} | "
              f"steps with reward >= stage bonus ({a.stage_bonus}): {bonus_share * 100:.1f}%")
        print("transitions per stage index: " + " ".join(f"{i}:{c}" for i, c in enumerate(np.bincount(flat["stage"]))))
        ac = flat["action"]
        print("recorded actions, per dimension (policy targets):")
        print("   mean " + " ".join(f"{x:8.3f}" for x in ac.mean(0)))
        print("   std  " + " ".join(f"{x:8.3f}" for x in ac.std(0)))
        print("   min  " + " ".join(f"{x:8.3f}" for x in ac.min(0)))
        print("   max  " + " ".join(f"{x:8.3f}" for x in ac.max(0)))
        print(f"   gripper (dim 6) share of values within 0.05 of 0 or 1: "
              f"{np.mean((ac[:, 6] < 0.05) | (ac[:, 6] > 0.95)) * 100:.1f}%")


if __name__ == "__main__":
    main()
