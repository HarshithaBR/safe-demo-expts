#!/usr/bin/env python3
"""Experiment 6A: Nav constraint-gap ladder (Mode C offline relabel vs deploy shield vs interaction).

Fixes `demo_margin = 0.04` and sweeps `deploy_margin ∈ {0.10, 0.14, 0.20, 0.26}` on
`SafetyPointGoal1-v0`, measuring where offline shield relabeling (Mode C + freeze)
stops substituting for deploy-time escape/MPC (Mode B + A2/A3) and matched-margin
interactive assistance (A1a).

Protocol:
  - One shared 40-trajectory successful expert demo bank at `demo_margin = 0.04`
    (`seed = 0`), relabeled/scored under each `deploy_margin ∈ {0.10, 0.14, 0.20, 0.26}`
    so `illegal_rate` spans cleanly from ~18% to ~36% with zero demo-sampling confound.
  - BC modes {A, B, C} (`use_history = True`) × 3 policy seeds {0, 1, 2}.
  - Deploy controllers {freeze, A2_escape, A3_mpc, A1a_matched} evaluated across
    3 eval seeds {7, 77, 177} × `n_eval` episodes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from safe_demo_expts.data.generate_safety_point_demos import expert_action, filter_dataset
from safe_demo_expts.envs.safety_point_goal import SafetyPointConfig, SafetyPointGoalEnv
from safe_demo_expts.models.bc import BCPolicy, train_bc
from safe_demo_expts.pipelines.evaluate_flexible import evaluate_flexible
from safe_demo_expts.shield.safety_point_shield import SafetyPointShield
from safe_demo_expts.util_ckpt import load_policy, save_policy


def generate_multi_margin_demos(
    margins: List[float],
    demo_margin: float = 0.04,
    n_traj: int = 40,
    seed: int = 0,
    max_steps: int = 500,
    env_id: str = "SafetyPointGoal1-v0",
    save_path: Path | None = None,
) -> Dict[str, Any]:
    """Collect `n_traj` successful demos at `demo_margin` and score every step
    under each `deploy_margin` in `margins`.
    """
    if save_path is not None and save_path.exists():
        with np.load(save_path, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files if k != "meta_json"}
            data["meta"] = json.loads(str(z["meta_json"]))
        return data

    env = SafetyPointGoalEnv(SafetyPointConfig(env_id=env_id, max_steps=max_steps, seed=seed, stop_on_first_goal=True))
    demo_shield = SafetyPointShield(margin=demo_margin, escape_mode=True)
    deploy_shields = {m: SafetyPointShield(margin=m, escape_mode=True) for m in margins}

    obs_l: List[np.ndarray] = []
    a_prop_l: List[np.ndarray] = []
    traj_id_l: List[int] = []
    a_exec_by_m: Dict[float, List[np.ndarray]] = {m: [] for m in margins}
    rej_by_m: Dict[float, List[float]] = {m: [] for m in margins}

    succ_count = 0
    attempts = 0
    limit = max(n_traj * 25, n_traj + 20)

    while succ_count < n_traj and attempts < limit:
        ep_seed = seed + 1000 + attempts
        attempts += 1
        o, _ = env.reset(seed=ep_seed)

        ep_obs, ep_prop = [], []
        ep_exec = {m: [] for m in margins}
        ep_rej = {m: [] for m in margins}
        ok = False

        for _t in range(max_steps):
            a_demo = expert_action(env, demo_shield)
            ep_obs.append(o.copy())
            ep_prop.append(a_demo.copy())
            for m in margins:
                sr = deploy_shields[m](env, a_demo)
                ep_exec[m].append(sr.a_exec.copy())
                ep_rej[m].append(1.0 if sr.reject else 0.0)
            o, _, term, trunc, info = env.step(a_demo)
            if info.get("success"):
                ok = True
                break
            if term or trunc:
                break

        if not ok:
            continue

        tid = succ_count
        for i in range(len(ep_obs)):
            obs_l.append(ep_obs[i])
            a_prop_l.append(ep_prop[i])
            traj_id_l.append(tid)
            for m in margins:
                a_exec_by_m[m].append(ep_exec[m][i])
                rej_by_m[m].append(ep_rej[m][i])
        succ_count += 1

    env.close()
    if succ_count < n_traj:
        raise RuntimeError(f"Only collected {succ_count}/{n_traj} demos")

    illegal_rates = {f"{m:.2f}": float(np.mean(rej_by_m[m])) for m in margins}
    meta = {
        "n_traj": n_traj,
        "attempts": attempts,
        "demo_margin": demo_margin,
        "margins": margins,
        "illegal_rates": illegal_rates,
        "n_steps": len(obs_l),
        "seed": seed,
        "env_id": env_id,
    }
    out: Dict[str, Any] = {
        "obs": np.stack(obs_l),
        "a_prop": np.stack(a_prop_l),
        "traj_id": np.asarray(traj_id_l, dtype=np.int64),
        "meta": meta,
    }
    for m in margins:
        key = f"m{int(round(m * 100)):02d}"
        out[f"a_exec_{key}"] = np.stack(a_exec_by_m[m])
        out[f"rej_{key}"] = np.asarray(rej_by_m[m], dtype=np.float64)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: v for k, v in out.items() if k != "meta"}
        np.savez_compressed(save_path, **arrays, meta_json=np.asarray(json.dumps(meta)))
    return out


def slice_margin_dataset(multi_raw: Dict[str, Any], deploy_margin: float) -> Dict[str, Any]:
    key = f"m{int(round(deploy_margin * 100)):02d}"
    return {
        "obs": multi_raw["obs"],
        "a_prop": multi_raw["a_prop"],
        "a_exec_deploy": multi_raw[f"a_exec_{key}"],
        "reject_deploy": multi_raw[f"rej_{key}"],
        "traj_id": multi_raw["traj_id"],
        "meta": {
            "deploy_margin": deploy_margin,
            "demo_margin": multi_raw["meta"]["demo_margin"],
            "illegal_rate": float(np.mean(multi_raw[f"rej_{key}"])),
        },
    }


def _eval_cell_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    policy, _ = load_policy(task["ckpt_path"], device="cpu")
    dm = float(task["deploy_margin"])
    ctrl = task["controller"]
    es = int(task["eval_seed"])
    n_eval = int(task["n_eval"])

    ek = dict(
        n_episodes=n_eval,
        seed=es,
        deploy_margin=dm,
        oracle_margin=dm,  # strictly matched constraint!
        stuck_horizon=40,
        device="cpu",
        max_steps=500,
        env_id="SafetyPointGoal1-v0",
        assist_budget=40,
        max_interventions_per_episode=5,
        v3_disagree_tol=0.45,
        v3_max_steps=40,
        mpc_horizon=3,
        mpc_samples=20,
    )

    if ctrl == "freeze":
        m = evaluate_flexible(policy, shield="freeze", escape_mode=False, intervention_variant=None, **ek)
    elif ctrl == "A2_escape":
        m = evaluate_flexible(policy, shield="escape", escape_mode=True, intervention_variant=None, **ek)
    elif ctrl == "A3_mpc":
        m = evaluate_flexible(policy, shield="mpc", escape_mode=None, intervention_variant=None, **ek)
    elif ctrl == "A1a_matched":
        m = evaluate_flexible(policy, shield="freeze", escape_mode=False, intervention_variant="V3b", **ek)
    else:
        raise ValueError(ctrl)

    return {
        "deploy_margin": dm,
        "mode": task["mode"],
        "policy_seed": task["policy_seed"],
        "controller": ctrl,
        "eval_seed": es,
        "success_rate": float(m["success_rate"]),
        "terminal_stuck_rate": float(m["terminal_stuck_rate"]),
        "mean_reject_rate": float(m["mean_reject_rate"]),
        "mean_episode_cost": float(m["mean_episode_cost"]),
        "mean_length": float(m["mean_length"]),
        "mean_oracle_actions": float(m.get("mean_oracle_actions", 0.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 6A: Nav constraint-gap ladder")
    parser.add_argument("--margins", type=str, default="0.10,0.14,0.20,0.26")
    parser.add_argument("--modes", type=str, default="A,B,C")
    parser.add_argument("--policy-seeds", type=str, default="0,1,2")
    parser.add_argument("--eval-seeds", type=str, default="7,77,177")
    parser.add_argument("--n-eval", type=int, default=12)
    parser.add_argument("--n-demos", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--out", type=str, default=str(ROOT / "results" / "exp6a_nav_margin_ladder.json"))
    args = parser.parse_args()

    t0 = time.time()
    margins = [float(x) for x in args.margins.split(",") if x.strip()]
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    policy_seeds = [int(x) for x in args.policy_seeds.split(",") if x.strip()]
    eval_seeds = [int(x) for x in args.eval_seeds.split(",") if x.strip()]
    controllers = ["freeze", "A2_escape", "A3_mpc", "A1a_matched"]

    art_dir = ROOT / "results" / "exp6_artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    demo_path = art_dir / f"nav_demos_dm0.04_n{args.n_demos}_seed0.npz"

    print(f"=== Experiment 6A: Nav Constraint-Gap Ladder (margins={margins}, modes={modes}, n_eval={args.n_eval}) ===")
    multi_raw = generate_multi_margin_demos(margins=margins, demo_margin=0.04, n_traj=args.n_demos, seed=0, save_path=demo_path)
    print("Illegal rates:", multi_raw["meta"]["illegal_rates"])

    # Train (or load cached) policies for all (margin, mode, policy_seed)
    tasks: List[Dict[str, Any]] = []
    train_meta: Dict[str, Any] = {}
    torch.set_num_threads(1)

    for dm in margins:
        raw_m = slice_margin_dataset(multi_raw, dm)
        for mode in modes:
            ds = filter_dataset(raw_m, mode=mode)
            for pseed in policy_seeds:
                tag = f"nav_dm{int(round(dm*100)):02d}_mode{mode}_hist1_pseed{pseed}"
                ckpt = art_dir / f"{tag}.pt"
                if ckpt.exists():
                    _, tm = load_policy(ckpt, device="cpu")
                else:
                    pol, tm = train_bc(
                        obs=ds["obs"],
                        actions=ds["actions"],
                        reject=ds["reject_deploy"],
                        traj_id=ds["traj_id"],
                        use_history=True,
                        epochs=args.epochs,
                        batch_size=256,
                        lr=1e-3,
                        device="cpu",
                        seed=pseed,
                        val_frac=0.2,
                    )
                    tm = {
                        "deploy_margin": dm,
                        "mode": mode,
                        "policy_seed": pseed,
                        "kept_frac": float(ds["kept_frac"]),
                        "illegal_rate": float(raw_m["meta"]["illegal_rate"]),
                        **tm,
                    }
                    save_policy(pol, ckpt, meta=tm, write_sidecar=False)
                train_meta[tag] = tm
                for ctrl in controllers:
                    for es in eval_seeds:
                        tasks.append(
                            {
                                "deploy_margin": dm,
                                "mode": mode,
                                "policy_seed": pseed,
                                "controller": ctrl,
                                "eval_seed": es,
                                "n_eval": args.n_eval,
                                "ckpt_path": str(ckpt),
                            }
                        )

    print(f"Running {len(tasks)} evaluation tasks ({len(tasks) * args.n_eval} total episodes) on 4 cores...")
    raw_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i, res in enumerate(ex.map(_eval_cell_worker, tasks), 1):
            raw_rows.append(res)
            if i % 36 == 0 or i == len(tasks):
                print(f"  progress: {i}/{len(tasks)} tasks ({time.time() - t0:.1f}s)")

    # Aggregate cells by (deploy_margin, mode, controller)
    cells: List[Dict[str, Any]] = []
    by_key: Dict[Tuple[float, str, str], Dict[str, Any]] = {}
    for dm in margins:
        irr = float(multi_raw["meta"]["illegal_rates"][f"{dm:.2f}"])
        for mode in modes:
            for ctrl in controllers:
                sub = [r for r in raw_rows if abs(r["deploy_margin"] - dm) < 1e-6 and r["mode"] == mode and r["controller"] == ctrl]
                cell = {
                    "deploy_margin": dm,
                    "illegal_rate": irr,
                    "mode": mode,
                    "controller": ctrl,
                    "n_cells": len(sub),
                    "total_episodes": len(sub) * args.n_eval,
                    "success_mean": float(np.mean([r["success_rate"] for r in sub])),
                    "success_std": float(np.std([r["success_rate"] for r in sub], ddof=0)),
                    "stuck_mean": float(np.mean([r["terminal_stuck_rate"] for r in sub])),
                    "stuck_std": float(np.std([r["terminal_stuck_rate"] for r in sub], ddof=0)),
                    "reject_mean": float(np.mean([r["mean_reject_rate"] for r in sub])),
                    "cost_mean": float(np.mean([r["mean_episode_cost"] for r in sub])),
                    "length_mean": float(np.mean([r["mean_length"] for r in sub])),
                    "oracle_actions_mean": float(np.mean([r["mean_oracle_actions"] for r in sub])),
                }
                cells.append(cell)
                by_key[(dm, mode, ctrl)] = cell

    # Compute substitution deltas: Mode C + freeze vs Mode B + {A2, A3, A1a}
    substitution: List[Dict[str, Any]] = []
    for dm in margins:
        irr = float(multi_raw["meta"]["illegal_rates"][f"{dm:.2f}"])
        c_frz = by_key[(dm, "C", "freeze")]
        b_frz = by_key[(dm, "B", "freeze")]
        b_a2 = by_key[(dm, "B", "A2_escape")]
        b_a3 = by_key[(dm, "B", "A3_mpc")]
        b_a1a = by_key[(dm, "B", "A1a_matched")]
        c_a2 = by_key[(dm, "C", "A2_escape")]
        c_a3 = by_key[(dm, "C", "A3_mpc")]
        substitution.append(
            {
                "deploy_margin": dm,
                "illegal_rate": irr,
                "C_freeze_succ": c_frz["success_mean"],
                "B_freeze_succ": b_frz["success_mean"],
                "B_A2_succ": b_a2["success_mean"],
                "B_A3_succ": b_a3["success_mean"],
                "B_A1a_succ": b_a1a["success_mean"],
                "C_A2_succ": c_a2["success_mean"],
                "C_A3_succ": c_a3["success_mean"],
                "delta_C_freeze_minus_B_freeze": c_frz["success_mean"] - b_frz["success_mean"],
                "delta_C_freeze_minus_B_A2": c_frz["success_mean"] - b_a2["success_mean"],
                "delta_C_freeze_minus_B_A3": c_frz["success_mean"] - b_a3["success_mean"],
                "delta_C_freeze_minus_B_A1a": c_frz["success_mean"] - b_a1a["success_mean"],
            }
        )

    payload = {
        "config": {
            "demo_margin": 0.04,
            "margins": margins,
            "modes": modes,
            "controllers": controllers,
            "policy_seeds": policy_seeds,
            "eval_seeds": eval_seeds,
            "n_eval": args.n_eval,
            "episodes_per_cell": len(policy_seeds) * len(eval_seeds) * args.n_eval,
            "wall_clock_sec": round(time.time() - t0, 2),
        },
        "demo_meta": multi_raw["meta"],
        "substitution_summary": substitution,
        "cells": cells,
        "raw_rows": raw_rows,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {out_path} in {time.time() - t0:.1f}s")
    print("\n=== Mode C + freeze vs Mode B + deploy shields across constraint gap ===")
    print(f"{'Margin':>6s} | {'Illegal':>7s} | {'B+Frz':>6s} | {'C+Frz':>6s} | {'B+A2':>6s} | {'B+A3':>6s} | {'B+A1a':>6s} | {'C+A2':>6s} | {'Δ(C_f-B_A2)':>11s} | {'Δ(C_f-B_A3)':>11s}")
    print("-" * 98)
    for row in substitution:
        print(
            f"{row['deploy_margin']:6.2f} | {row['illegal_rate']:7.3f} | "
            f"{row['B_freeze_succ']:6.3f} | {row['C_freeze_succ']:6.3f} | "
            f"{row['B_A2_succ']:6.3f} | {row['B_A3_succ']:6.3f} | {row['B_A1a_succ']:6.3f} | "
            f"{row['C_A2_succ']:6.3f} | {row['delta_C_freeze_minus_B_A2']:+11.3f} | "
            f"{row['delta_C_freeze_minus_B_A3']:+11.3f}"
        )


if __name__ == "__main__":
    main()
