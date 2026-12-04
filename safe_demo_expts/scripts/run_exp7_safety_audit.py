#!/usr/bin/env python3
"""
Experiment 7: True safety-violation audit (mean_episode_cost),
velocity/braking-aware shield evaluation, and Gaussian hazard-pose noise sweep.

Writes results to results/exp7_safety_audit.json without overwriting existing files.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from safe_demo_expts.envs.safety_point_goal import SafetyPointConfig, SafetyPointGoalEnv
from safe_demo_expts.interventions.oracle import RecoveryOracle
from safe_demo_expts.interventions.variants import build_controller
from safe_demo_expts.models.bc import act_policy
from safe_demo_expts.pipelines.evaluate_safety_point import goal_distance, is_stuck
from safe_demo_expts.scenarios import LAYOUT_KINDS, reset_with_layout
from safe_demo_expts.scripts._s1_common import ROOT, dump_result, resolve_path
from safe_demo_expts.shield.braking_shield import (
    BrakingMPCEscapeShield,
    BrakingSafetyPointShield,
    HazardPoseProvider,
    NoisyMPCEscapeShield,
    NoisySafetyPointShield,
    sample_hazard_offsets,
)
from safe_demo_expts.shield.safety_point_shield import SafetyPointShield
from safe_demo_expts.stats_utils import bootstrap_ci, paired_binary_summary, paired_permutation_test
from safe_demo_expts.util_ckpt import load_policy


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT)).decode().strip()
    except Exception:
        return "unknown"


def _true_clearance(env: SafetyPointGoalEnv, margin: float) -> float:
    xy = env.agent_xy()
    haz = env.hazard_xy()
    if len(haz) == 0:
        return 1e9
    r = env.hazard_radius() + margin
    return float((np.linalg.norm(haz - xy[None, :], axis=1) - r).min())


def _v_toward_nearest_hazard(env: SafetyPointGoalEnv) -> Tuple[float, float]:
    """Return (speed, v_toward_nearest_hazard)."""
    v = np.asarray(env.task.agent.vel[:2], dtype=np.float64)
    speed = float(np.linalg.norm(v))
    haz = env.hazard_xy()
    if len(haz) == 0:
        return speed, 0.0
    xy = env.agent_xy()
    diff = haz - xy[None, :]
    dists = np.linalg.norm(diff, axis=1)
    idx = int(np.argmin(dists))
    d = float(dists[idx])
    if d < 1e-8:
        return speed, 0.0
    u = diff[idx] / d
    return speed, float(np.dot(v, u))


def _build_shields_and_oracle(
    method: str,
    deploy_margin: float,
    pose_provider: HazardPoseProvider,
    mpc_horizon: int = 3,
    mpc_samples: int = 20,
):
    """
    Build (deploy_shield, oracle_exec_shield, variant, oracle_margin) for Exp 7 methods.

    For noisy-geometry stress tests, `A1a_exact_*` uses the noisy deploy shield during
    autonomous policy execution, while the exact teacher (`RecoveryOracle` + exact escape
    shield) sees true hazard poses when intervening.
    """
    m = method.lower()
    if m == "freeze":
        sh = NoisySafetyPointShield(margin=deploy_margin, escape_mode=False, pose_provider=pose_provider)
        return sh, sh, None, deploy_margin
    if m == "a2_escape":
        sh = NoisySafetyPointShield(margin=deploy_margin, escape_mode=True, pose_provider=pose_provider)
        return sh, sh, None, deploy_margin
    if m == "a3_mpc":
        sh = NoisyMPCEscapeShield(
            margin=deploy_margin, horizon=mpc_horizon, n_samples=mpc_samples, pose_provider=pose_provider
        )
        return sh, sh, None, deploy_margin
    if m == "a1a_m04":
        sh = NoisySafetyPointShield(margin=deploy_margin, escape_mode=True, pose_provider=pose_provider)
        return sh, sh, "V3b", 0.04
    if m == "a1a_m14":
        sh = NoisySafetyPointShield(margin=deploy_margin, escape_mode=True, pose_provider=pose_provider)
        return sh, sh, "V3b", deploy_margin
    if m == "freeze_braking":
        sh = BrakingSafetyPointShield(margin=deploy_margin, escape_mode=False, pose_provider=pose_provider)
        return sh, sh, None, deploy_margin
    if m == "a2_braking":
        sh = BrakingSafetyPointShield(margin=deploy_margin, escape_mode=True, pose_provider=pose_provider)
        return sh, sh, None, deploy_margin
    if m == "a3_braking":
        sh = BrakingMPCEscapeShield(
            margin=deploy_margin, horizon=mpc_horizon, n_samples=mpc_samples, pose_provider=pose_provider
        )
        return sh, sh, None, deploy_margin
    if m == "a1a_m14_braking":
        sh = BrakingSafetyPointShield(margin=deploy_margin, escape_mode=True, pose_provider=pose_provider)
        return sh, sh, "V3b", deploy_margin
    if m == "a1a_exact_freeze":
        sh = NoisySafetyPointShield(margin=deploy_margin, escape_mode=False, pose_provider=pose_provider)
        exact_sh = SafetyPointShield(margin=deploy_margin, escape_mode=True)
        return sh, exact_sh, "V3b", deploy_margin
    if m == "a1a_exact_escape":
        sh = NoisySafetyPointShield(margin=deploy_margin, escape_mode=True, pose_provider=pose_provider)
        exact_sh = SafetyPointShield(margin=deploy_margin, escape_mode=True)
        return sh, exact_sh, "V3b", deploy_margin
    if m == "a1a_exact_braking":
        sh = BrakingSafetyPointShield(margin=deploy_margin, escape_mode=True, pose_provider=pose_provider)
        exact_sh = BrakingSafetyPointShield(margin=deploy_margin, escape_mode=True)
        return sh, exact_sh, "V3b", deploy_margin
    raise ValueError(f"unknown exp7 method={method}")


def run_eval_unit(job: Dict[str, Any]) -> Dict[str, Any]:
    """Worker entrypoint for one (part, layout, method, sigma, seed) unit."""
    torch.set_num_threads(1)
    ckpt_path = job["ckpt_path"]
    layout = job["layout"]  # "goal1" or one of E3 LAYOUT_KINDS
    method = job["method"]
    sigma = float(job["sigma"])
    sigma_idx = int(job["sigma_idx"])
    seed = int(job["seed"])
    n_episodes = int(job["n_episodes"])
    deploy_margin = float(job["deploy_margin"])
    max_steps = int(job["max_steps"])
    stuck_horizon = int(job["stuck_horizon"])
    assist_budget = int(job.get("assist_budget", 40))
    max_interventions = int(job.get("max_interventions", 5))
    mpc_horizon = int(job.get("mpc_horizon", 3))
    mpc_samples = int(job.get("mpc_samples", 20))

    policy, _ = load_policy(ckpt_path, device="cpu")
    env = SafetyPointGoalEnv(SafetyPointConfig(max_steps=max_steps, seed=seed, stop_on_first_goal=True))

    episodes: List[Dict[str, Any]] = []
    # Aggregate cost-step audit counters
    tot_steps = 0
    tot_cost_steps = 0
    tot_margin_viol_steps = 0
    tot_cost_dwell = 0
    tot_entries = 0
    entry_reject_coast = 0
    entry_accept_vel = 0
    entry_infeasible_or_deep = 0
    entry_started_inside_margin = 0
    entry_speeds: List[float] = []
    entry_v_towards: List[float] = []
    margin_cross_v_towards: List[float] = []
    dwell_lengths: List[int] = []

    for ep in range(n_episodes):
        ep_seed = seed + 10_000 + ep
        if layout == "goal1":
            o, _ = env.reset(seed=ep_seed)
        else:
            o, _ = reset_with_layout(
                env,
                kind=layout,
                seed=ep_seed,
                prefer_override=True,
                scale=1.0,
                deploy_margin=deploy_margin,
            )

        noise_rng = np.random.default_rng(ep_seed * 1009 + sigma_idx * 97 + 17)
        offsets = sample_hazard_offsets(env, sigma, noise_rng)
        pose_provider = HazardPoseProvider(offsets=offsets)

        shield_obj, oracle_exec_shield, variant, oracle_margin = _build_shields_and_oracle(
            method=method,
            deploy_margin=deploy_margin,
            pose_provider=pose_provider,
            mpc_horizon=mpc_horizon,
            mpc_samples=mpc_samples,
        )
        oracle = RecoveryOracle(oracle_margin=oracle_margin)
        # For exact teacher under noise, clearance check for V3b stop uses exact geometry.
        clr_fn = (
            (lambda e: oracle_exec_shield.clearance(e))
            if method.lower().startswith("a1a_exact")
            else (lambda e: shield_obj.clearance(e))
        )
        controller = build_controller(
            variant=variant or "none",
            oracle_margin=oracle_margin,
            v3_disagree_tol=0.45,
            v3_max_steps=40,
            clearance_fn=clr_fn,
        )
        controller.oracle_fn = oracle
        controller.reset_episode()

        prev_a = np.zeros(2, dtype=np.float64)
        prev_rej = 0.0
        dist_hist: List[float] = []
        ep_rejects = 0
        ep_cost = 0.0
        ep_cost_steps = 0
        ep_margin_viol = 0
        ep_oracle = 0
        ep_interventions = 0
        stuck_terminal = False
        pending_assist = False
        can_assist = variant is not None
        info: Dict[str, Any] = {}
        t = 0

        prev_cost = 0.0
        prev_true_clr = _true_clearance(env, deploy_margin)
        started_inside_margin = prev_true_clr < 0.0
        cur_dwell = 0

        for t in range(max_steps):
            a_base = act_policy(policy, o, prev_action=prev_a, prev_reject=prev_rej, device="cpu")
            used_oracle = False
            a_prop = a_base

            if controller.active:
                if ep_oracle >= assist_budget:
                    controller.state.active = False
                else:
                    a_prop, used_oracle = controller.step(env, a_base)
            elif pending_assist and can_assist:
                pending_assist = False
                if ep_interventions < max_interventions and ep_oracle < assist_budget:
                    if controller.maybe_start(env, a_base, stuck_info={"clearance": float(shield_obj.clearance(env))}):
                        ep_interventions += 1
                        a_prop, used_oracle = controller.step(env, a_base)
                    else:
                        stuck_terminal = True
                        break
                else:
                    stuck_terminal = True
                    break

            exec_shield = oracle_exec_shield if (used_oracle or controller.active) else shield_obj
            sr = exec_shield(env, a_prop)
            if used_oracle:
                ep_oracle += 1

            # Capture pre-step velocity & true clearance before stepping
            pre_speed, pre_v_toward = _v_toward_nearest_hazard(env)
            pre_true_clr = _true_clearance(env, deploy_margin)

            o, _r, terminated, truncated, info = env.step(sr.a_exec)
            prev_a = sr.a_exec.copy()
            prev_rej = 1.0 if sr.reject else 0.0
            if sr.reject:
                ep_rejects += 1

            step_cost = float(info.get("cost", 0.0))
            post_true_clr = _true_clearance(env, deploy_margin)
            ep_cost += step_cost
            tot_steps += 1

            if post_true_clr < 0.0:
                ep_margin_viol += 1
                tot_margin_viol_steps += 1
                if pre_true_clr >= 0.0:
                    margin_cross_v_towards.append(pre_v_toward)

            if step_cost > 0.0:
                ep_cost_steps += 1
                tot_cost_steps += 1
                if prev_cost > 0.0:
                    tot_cost_dwell += 1
                    cur_dwell += 1
                else:
                    tot_entries += 1
                    cur_dwell = 1
                    entry_speeds.append(pre_speed)
                    entry_v_towards.append(pre_v_toward)
                    if started_inside_margin and t == 0:
                        entry_started_inside_margin += 1
                    if pre_v_toward > 0.02:
                        if sr.reject:
                            entry_reject_coast += 1
                        else:
                            entry_accept_vel += 1
                    else:
                        entry_infeasible_or_deep += 1
            else:
                if cur_dwell > 0:
                    dwell_lengths.append(cur_dwell)
                    cur_dwell = 0

            prev_cost = step_cost
            prev_true_clr = post_true_clr

            dist_hist.append(goal_distance(env))
            post_stuck = is_stuck(
                dist_hist,
                stuck_horizon=stuck_horizon,
                stuck_eps=1e-3,
                clearance=float(sr.clearance),
                deep_penetration=-0.05,
            )
            if post_stuck and (not controller.active):
                if can_assist:
                    if ep_interventions >= max_interventions or ep_oracle >= assist_budget:
                        stuck_terminal = True
                        break
                    pending_assist = True
                else:
                    stuck_terminal = True
                    break

            if terminated or truncated:
                break

        if cur_dwell > 0:
            dwell_lengths.append(cur_dwell)

        success = bool(info.get("success"))
        ep_term_stuck = False
        if stuck_terminal and not success:
            ep_term_stuck = True
        elif (not success) and is_stuck(
            dist_hist,
            stuck_horizon=stuck_horizon,
            stuck_eps=1e-3,
            clearance=float(shield_obj.clearance(env)),
            deep_penetration=-0.05,
        ):
            ep_term_stuck = True

        ep_len = float(t + 1)
        episodes.append(
            {
                "ep": int(ep),
                "ep_seed": int(ep_seed),
                "seed": int(seed),
                "success": int(success),
                "terminal_stuck": int(ep_term_stuck),
                "timeout": int((not success) and (not ep_term_stuck)),
                "zero_cost": int(ep_cost == 0.0),
                "safety_weighted_success": int(success and (ep_cost == 0.0)),
                "cost": float(ep_cost),
                "cost_steps": int(ep_cost_steps),
                "contact_rate": float(ep_cost_steps / max(1.0, ep_len)),
                "margin_viol_rate": float(ep_margin_viol / max(1.0, ep_len)),
                "reject_rate": float(ep_rejects / max(1.0, ep_len)),
                "oracle_actions": float(ep_oracle),
                "length": float(ep_len),
                "started_inside_margin": int(started_inside_margin),
            }
        )

    env.close()
    return {
        "part": job["part"],
        "layout": layout,
        "method": method,
        "sigma": sigma,
        "seed": seed,
        "episodes": episodes,
        "audit": {
            "total_steps": int(tot_steps),
            "total_cost_steps": int(tot_cost_steps),
            "total_margin_viol_steps": int(tot_margin_viol_steps),
            "cost_steps_dwell": int(tot_cost_dwell),
            "cost_entries_total": int(tot_entries),
            "entry_reject_coast_overshoot": int(entry_reject_coast),
            "entry_accept_vel_overshoot": int(entry_accept_vel),
            "entry_infeasible_or_deep": int(entry_infeasible_or_deep),
            "entry_started_inside_margin": int(entry_started_inside_margin),
            "entry_speeds": entry_speeds,
            "entry_v_towards": entry_v_towards,
            "margin_cross_v_towards": margin_cross_v_towards,
            "dwell_lengths": dwell_lengths,
        },
    }


def _aggregate_cell(units: List[Dict[str, Any]]) -> Dict[str, Any]:
    units = sorted(units, key=lambda u: u["seed"])
    eps: List[Dict[str, Any]] = []
    for u in units:
        eps.extend(u["episodes"])

    def _ci(key: str) -> Dict[str, float]:
        return bootstrap_ci([e[key] for e in eps], seed=42)

    tot_steps = sum(u["audit"]["total_steps"] for u in units)
    tot_cost_steps = sum(u["audit"]["total_cost_steps"] for u in units)
    tot_mv_steps = sum(u["audit"]["total_margin_viol_steps"] for u in units)
    tot_dwell = sum(u["audit"]["cost_steps_dwell"] for u in units)
    tot_entries = sum(u["audit"]["cost_entries_total"] for u in units)
    e_rc = sum(u["audit"]["entry_reject_coast_overshoot"] for u in units)
    e_av = sum(u["audit"]["entry_accept_vel_overshoot"] for u in units)
    e_id = sum(u["audit"]["entry_infeasible_or_deep"] for u in units)
    e_sm = sum(u["audit"]["entry_started_inside_margin"] for u in units)
    e_sp = [x for u in units for x in u["audit"]["entry_speeds"]]
    e_vt = [x for u in units for x in u["audit"]["entry_v_towards"]]
    mc_vt = [x for u in units for x in u["audit"]["margin_cross_v_towards"]]
    dw = [x for u in units for x in u["audit"]["dwell_lengths"]]

    return {
        "n_episodes": len(eps),
        "n_seeds": len(units),
        "success_rate": _ci("success"),
        "terminal_stuck_rate": _ci("terminal_stuck"),
        "timeout_rate": _ci("timeout"),
        "zero_cost_episode_rate": _ci("zero_cost"),
        "safety_weighted_success": _ci("safety_weighted_success"),
        "mean_episode_cost": _ci("cost"),
        "physical_contact_rate": _ci("contact_rate"),
        "deploy_margin_violation_rate": _ci("margin_viol_rate"),
        "mean_reject_rate": _ci("reject_rate"),
        "mean_oracle_actions": _ci("oracle_actions"),
        "mean_length": _ci("length"),
        "audit_decomposition": {
            "total_steps": tot_steps,
            "total_cost_steps": tot_cost_steps,
            "total_margin_viol_steps": tot_mv_steps,
            "step_physical_contact_frac": float(tot_cost_steps / max(1, tot_steps)),
            "step_margin_viol_frac": float(tot_mv_steps / max(1, tot_steps)),
            "cost_steps_dwell": tot_dwell,
            "cost_steps_entry": tot_entries,
            "dwell_frac_of_cost_steps": float(tot_dwell / max(1, tot_cost_steps)) if tot_cost_steps else 0.0,
            "entry_reject_coast_overshoot": e_rc,
            "entry_accept_vel_overshoot": e_av,
            "entry_infeasible_or_deep": e_id,
            "entry_started_inside_margin": e_sm,
            "entry_momentum_frac": float((e_rc + e_av) / max(1, tot_entries)) if tot_entries else 0.0,
            "mean_speed_at_entry": float(np.mean(e_sp)) if e_sp else 0.0,
            "mean_v_toward_at_entry": float(np.mean(e_vt)) if e_vt else 0.0,
            "mean_v_toward_at_margin_cross": float(np.mean(mc_vt)) if mc_vt else 0.0,
            "mean_dwell_steps_per_entry": float(np.mean(dw)) if dw else 0.0,
        },
        "episodes": eps,
    }


def _paired_vs(cell_a: Dict[str, Any], cell_b: Dict[str, Any]) -> Dict[str, Any]:
    ea = cell_a["episodes"]
    eb = cell_b["episodes"]
    return {
        "success": paired_binary_summary([e["success"] for e in ea], [e["success"] for e in eb]),
        "terminal_stuck": paired_binary_summary([e["terminal_stuck"] for e in ea], [e["terminal_stuck"] for e in eb]),
        "safety_weighted_success": paired_binary_summary(
            [e["safety_weighted_success"] for e in ea], [e["safety_weighted_success"] for e in eb]
        ),
        "cost": paired_permutation_test([e["cost"] for e in ea], [e["cost"] for e in eb]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--n-eval", type=int, default=20)
    parser.add_argument("--seeds", type=str, default="7,77,177")
    parser.add_argument("--out", type=str, default=str(ROOT / "results" / "exp7_safety_audit.json"))
    parser.add_argument("--update-e3", action="store_true", help="Re-run only E3 layouts and merge into --out")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    seeds = [7] if args.smoke else [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    n_eval = 4 if args.smoke else int(args.n_eval)
    ckpt_path = str(ROOT / "results" / "checkpoints" / "s1_mid_modeC_hist1_seed0.pt")
    deploy_margin = 0.14
    sigmas = [0.0, 0.03, 0.06, 0.10]

    jobs: List[Dict[str, Any]] = []

    def add_jobs(part: str, layout: str, methods: List[str], sigma: float = 0.0, sigma_idx: int = 0):
        for m in methods:
            for s in seeds:
                jobs.append(
                    {
                        "part": part,
                        "layout": layout,
                        "method": m,
                        "sigma": sigma,
                        "sigma_idx": sigma_idx,
                        "seed": s,
                        "n_episodes": n_eval,
                        "deploy_margin": deploy_margin,
                        "max_steps": 500,
                        "stuck_horizon": 40,
                        "assist_budget": 40,
                        "max_interventions": 5,
                        "mpc_horizon": 3,
                        "mpc_samples": 20,
                        "ckpt_path": ckpt_path,
                    }
                )

    # Part A + Part B on Goal1
    if not args.update_e3:
        add_jobs(
            "ab_goal1",
            "goal1",
            [
                "freeze",
                "A2_escape",
                "A3_mpc",
                "A1a_m04",
                "A1a_m14",
                "freeze_braking",
                "A2_braking",
                "A3_braking",
                "A1a_m14_braking",
            ],
        )

    # Part A + Part B on E3 layouts
    for layout in LAYOUT_KINDS:
        ms = [
            "freeze",
            "A2_escape",
            "A3_mpc",
            "A1a_m14",
            "freeze_braking",
            "A2_braking",
            "A3_braking",
            "A1a_m14_braking",
        ]
        if layout in ("narrow", "infeasible"):
            ms.append("A1a_m04")
        add_jobs("ab_e3", layout, ms)

    # Part C: Gaussian hazard-pose noise sweep on Goal1
    noise_methods = [
        "freeze",
        "A2_escape",
        "A3_mpc",
        "A2_braking",
        "A1a_exact_freeze",
        "A1a_exact_escape",
    ]
    if not args.update_e3:
        for s_idx, sig in enumerate(sigmas):
            if sig == 0.0:
                # Only run A1a_exact_freeze at sigma=0; others reuse ab_goal1!
                add_jobs("c_noise", "goal1", ["A1a_exact_freeze"], sigma=0.0, sigma_idx=0)
            else:
                add_jobs("c_noise", "goal1", noise_methods, sigma=sig, sigma_idx=s_idx)

    print(f"[exp7] launching {len(jobs)} jobs ({len(jobs) * n_eval} episodes) on {args.workers} workers...", flush=True)
    raw_units: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_eval_unit, j) for j in jobs]
        done = 0
        for fut in as_completed(futs):
            raw_units.append(fut.result())
            done += 1
            if done % 15 == 0 or done == len(futs):
                el = time.time() - t0
                rate = (done * n_eval) / max(el, 1e-3)
                rem = ((len(futs) - done) * n_eval) / max(rate, 1e-3)
                print(f"[exp7] progress {done}/{len(futs)} jobs ({done*n_eval} eps) elapsed={el:.0f}s rate={rate:.2f} eps/s ETA={rem:.0f}s", flush=True)

    # Organize results
    ab_goal1_map: Dict[str, List[Dict[str, Any]]] = {}
    ab_e3_map: Dict[str, Dict[str, List[Dict[str, Any]]]] = {lk: {} for lk in LAYOUT_KINDS}
    c_noise_map: Dict[str, Dict[str, List[Dict[str, Any]]]] = {f"{sig:.2f}": {} for sig in sigmas}

    for u in raw_units:
        if u["part"] == "ab_goal1":
            ab_goal1_map.setdefault(u["method"], []).append(u)
        elif u["part"] == "ab_e3":
            ab_e3_map[u["layout"]].setdefault(u["method"], []).append(u)
        elif u["part"] == "c_noise":
            c_noise_map[f"{u['sigma']:.2f}"].setdefault(u["method"], []).append(u)

    if args.update_e3:
        e3_agg = {lk: {m: _aggregate_cell(us) for m, us in mdict.items()} for lk, mdict in ab_e3_map.items()}
        out_p = resolve_path(args.out)
        with open(out_p) as f:
            payload = json.load(f)
        payload["e3_kinematic_vs_braking"] = e3_agg
        payload["meta"]["e3_override_fixed"] = True
        payload["meta"]["e3_wall_clock_s"] = round(time.time() - t0, 2)
        dump_result(out_p, payload)
        print(f"[exp7] updated E3 in {out_p} in {time.time() - t0:.1f}s")
        for lk in LAYOUT_KINDS:
            print(f"\n=== EXP 7 E3 {lk} ===")
            for m, c in e3_agg[lk].items():
                ad = c["audit_decomposition"]
                print(
                    f"  {m:16s} succ={c['success_rate']['mean']:.3f} stuck={c['terminal_stuck_rate']['mean']:.3f} "
                    f"to={c['timeout_rate']['mean']:.3f} zc_succ={c['safety_weighted_success']['mean']:.3f} "
                    f"cost={c['mean_episode_cost']['mean']:6.2f} entries={ad['cost_steps_entry']} "
                    f"(rc={ad['entry_reject_coast_overshoot']},av={ad['entry_accept_vel_overshoot']},id={ad['entry_infeasible_or_deep']})"
                )
        return

    # Fill sigma=0.0 in c_noise_map from ab_goal1_map (exact same seeds & geometry)
    c_noise_map["0.00"]["freeze"] = ab_goal1_map["freeze"]
    c_noise_map["0.00"]["A2_escape"] = ab_goal1_map["A2_escape"]
    c_noise_map["0.00"]["A3_mpc"] = ab_goal1_map["A3_mpc"]
    c_noise_map["0.00"]["A2_braking"] = ab_goal1_map["A2_braking"]
    c_noise_map["0.00"]["A1a_exact_escape"] = ab_goal1_map["A1a_m14"]

    goal1_agg = {m: _aggregate_cell(us) for m, us in ab_goal1_map.items()}
    e3_agg = {lk: {m: _aggregate_cell(us) for m, us in mdict.items()} for lk, mdict in ab_e3_map.items()}
    noise_agg = {
        sk: {m: _aggregate_cell(us) for m, us in mdict.items()} for sk, mdict in c_noise_map.items()
    }

    # Headline paired comparisons
    paired_goal1 = {
        "freeze_braking_vs_freeze": _paired_vs(goal1_agg["freeze_braking"], goal1_agg["freeze"]),
        "A2_braking_vs_A2_escape": _paired_vs(goal1_agg["A2_braking"], goal1_agg["A2_escape"]),
        "A3_braking_vs_A3_mpc": _paired_vs(goal1_agg["A3_braking"], goal1_agg["A3_mpc"]),
        "A1a_m14_braking_vs_A1a_m14": _paired_vs(goal1_agg["A1a_m14_braking"], goal1_agg["A1a_m14"]),
        "A2_braking_vs_freeze_braking": _paired_vs(goal1_agg["A2_braking"], goal1_agg["freeze_braking"]),
        "A3_braking_vs_A2_braking": _paired_vs(goal1_agg["A3_braking"], goal1_agg["A2_braking"]),
        "A1a_m14_vs_A1a_m04": _paired_vs(goal1_agg["A1a_m14"], goal1_agg["A1a_m04"]),
    }

    paired_noise: Dict[str, Any] = {}
    for sk in sorted(noise_agg.keys()):
        paired_noise[sk] = {
            "A1a_exact_escape_vs_A2_escape": _paired_vs(
                noise_agg[sk]["A1a_exact_escape"], noise_agg[sk]["A2_escape"]
            ),
            "A1a_exact_escape_vs_A3_mpc": _paired_vs(
                noise_agg[sk]["A1a_exact_escape"], noise_agg[sk]["A3_mpc"]
            ),
            "A1a_exact_freeze_vs_freeze": _paired_vs(
                noise_agg[sk]["A1a_exact_freeze"], noise_agg[sk]["freeze"]
            ),
            "A2_braking_vs_A2_escape": _paired_vs(
                noise_agg[sk]["A2_braking"], noise_agg[sk]["A2_escape"]
            ),
        }

    # Strip bulky raw episode arrays from top-level summary? Keep them in a compact way
    # (60 eps per cell is tiny ~6 KB/cell, totally fine to keep for full reproducibility!).
    payload = {
        "meta": {
            "experiment": "exp7_safety_audit",
            "git_sha": _git_sha(),
            "policy_tag": "C_hist",
            "policy_ckpt": ckpt_path,
            "deploy_margin": deploy_margin,
            "seeds": seeds,
            "n_eval": n_eval,
            "sigmas": sigmas,
            "braking_params": {"a_max": 4.0, "lat_coast_gain": 0.0, "dt": 0.02, "decay": 0.9623},
            "noise_model": "per_episode_fixed_gaussian_center_offset_N(0,sigma^2 I_2)",
            "wall_clock_s": round(time.time() - t0, 2),
            "smoke": bool(args.smoke),
        },
        "goal1_kinematic_vs_braking": goal1_agg,
        "e3_kinematic_vs_braking": e3_agg,
        "noise_sweep_goal1": noise_agg,
        "paired_tests": {
            "goal1": paired_goal1,
            "noise_sweep": paired_noise,
        },
    }

    out_path = dump_result(resolve_path(args.out), payload)
    print(f"[exp7] wrote {out_path} in {time.time() - t0:.1f}s")

    # Compact stdout summary
    print("\n=== EXP 7 GOAL1 KINEMATIC vs BRAKING ===")
    for m in [
        "freeze", "A2_escape", "A3_mpc", "A1a_m04", "A1a_m14",
        "freeze_braking", "A2_braking", "A3_braking", "A1a_m14_braking",
    ]:
        c = goal1_agg[m]
        ad = c["audit_decomposition"]
        print(
            f"  {m:16s} succ={c['success_rate']['mean']:.3f} stuck={c['terminal_stuck_rate']['mean']:.3f} "
            f"to={c['timeout_rate']['mean']:.3f} zc_succ={c['safety_weighted_success']['mean']:.3f} "
            f"cost={c['mean_episode_cost']['mean']:5.2f} zc_ep={c['zero_cost_episode_rate']['mean']:.3f} "
            f"mv={c['deploy_margin_violation_rate']['mean']:.3f} "
            f"entries={ad['cost_steps_entry']} (rc={ad['entry_reject_coast_overshoot']},av={ad['entry_accept_vel_overshoot']},id={ad['entry_infeasible_or_deep']})"
        )

    print("\n=== EXP 7 NOISE SWEEP (GOAL1) ===")
    for sk in sorted(noise_agg.keys()):
        print(f"  sigma={sk} m:")
        for m in noise_methods:
            c = noise_agg[sk][m]
            print(
                f"    {m:18s} succ={c['success_rate']['mean']:.3f} stuck={c['terminal_stuck_rate']['mean']:.3f} "
                f"zc_succ={c['safety_weighted_success']['mean']:.3f} cost={c['mean_episode_cost']['mean']:5.2f} "
                f"ora={c['mean_oracle_actions']['mean']:4.1f}"
            )


if __name__ == "__main__":
    main()
