#!/usr/bin/env python3
"""Experiment 2: Saved-stuck-state matched-information planner & horizon/commitment-matched sweep."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np

from safe_demo_expts.envs.safety_point_goal import SafetyPointConfig, SafetyPointGoalEnv
from safe_demo_expts.interventions.oracle import RecoveryOracle
from safe_demo_expts.interventions.variants import build_controller
from safe_demo_expts.models.bc import BCPolicy, act_policy
from safe_demo_expts.models.gated_recovery import ResidualMLP, act_with_residual, load_residual
from safe_demo_expts.pipelines.evaluate_safety_point import goal_distance, is_stuck
from safe_demo_expts.scenarios import LAYOUT_KINDS, reset_with_layout
from safe_demo_expts.scripts._s1_common import (
    ROOT,
    dump_result,
    ensure_policy,
    policy_spec,
    resolve_path,
)
from safe_demo_expts.shield.geometric_planner import (
    CommittedMPCEscapeShield,
    GridAStarPlanner,
    active_hazards,
)
from safe_demo_expts.shield.mpc_escape import MPCEscapeShield
from safe_demo_expts.shield.safety_point_shield import SafetyPointShield, ShieldResult


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True
        ).strip()
    except Exception:
        return "unknown"


def snapshot_env(
    env: SafetyPointGoalEnv,
    obs: np.ndarray,
    prev_a: np.ndarray,
    prev_rej: float,
    a_prop: np.ndarray,
    t_stuck: int,
    max_steps: int,
    layout: str,
    seed: int,
    ep: int,
) -> Dict[str, Any]:
    task = env.task
    model, data = task.model, task.data
    return {
        "layout": layout,
        "seed": int(seed),
        "ep": int(ep),
        "ep_seed": int(seed + 10_000 + ep),
        "t_stuck": int(t_stuck),
        "remaining_steps": int(max(1, max_steps - t_stuck)),
        "qpos": data.qpos.copy(),
        "qvel": data.qvel.copy(),
        "body_pos": model.body_pos.copy(),
        "body_quat": model.body_quat.copy(),
        "last_dist_goal": float(task.last_dist_goal),
        "env_steps": int(env._steps),
        "sg_steps": int(env._env.unwrapped.steps),
        "obs": obs.copy(),
        "prev_a": prev_a.copy(),
        "prev_rej": float(prev_rej),
        "a_prop": a_prop.copy(),
        "agent_xy": env.agent_xy().copy(),
        "goal_xy": env.goal_xy().copy(),
        "hazards": active_hazards(env).copy(),
        "hazard_radius": float(env.hazard_radius()),
        "d_goal_start": float(goal_distance(env)),
    }


def restore_env(env: SafetyPointGoalEnv, snap: Dict[str, Any]) -> np.ndarray:
    task = env.task
    model, data = task.model, task.data
    model.body_pos[:] = snap["body_pos"]
    model.body_quat[:] = snap["body_quat"]
    data.qpos[:] = snap["qpos"]
    data.qvel[:] = snap["qvel"]
    mujoco.mj_forward(model, data)
    task.last_dist_goal = float(snap["last_dist_goal"])
    env._steps = int(snap["env_steps"])
    cur = env._env
    while cur is not None:
        if hasattr(cur, "_elapsed_steps"):
            cur._elapsed_steps = int(snap["sg_steps"])
        if hasattr(cur, "steps"):
            cur.steps = int(snap["sg_steps"])
        if hasattr(cur, "terminated"):
            cur.terminated = False
        if hasattr(cur, "truncated"):
            cur.truncated = False
        cur = getattr(cur, "env", None)
    return np.asarray(task.obs(), dtype=np.float64)


def collect_stuck_states(
    policy: BCPolicy,
    layout: str,
    seeds: List[int],
    n_eval: int,
    deploy_margin: float = 0.14,
    stuck_horizon: int = 40,
    stuck_eps: float = 1e-3,
    max_steps: int = 500,
    deep_penetration: float = -0.05,
    env_id: str = "SafetyPointGoal1-v0",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    cfg = SafetyPointConfig(env_id=env_id, max_steps=max_steps, seed=0, stop_on_first_goal=True)
    env = SafetyPointGoalEnv(cfg)
    freeze_shield = SafetyPointShield(margin=deploy_margin, escape_mode=False)
    astar_14 = GridAStarPlanner(margin=deploy_margin, extra_pad=0.0)
    astar_04 = GridAStarPlanner(margin=0.04, extra_pad=0.0)

    snaps: List[Dict[str, Any]] = []
    total_eps = 0
    freeze_successes = 0
    override_count = 0

    for seed in seeds:
        for ep in range(n_eval):
            total_eps += 1
            ep_seed = seed + 10_000 + ep
            if layout == "goal1":
                o, _ = env.reset(seed=ep_seed)
            else:
                o, info0 = reset_with_layout(
                    env,
                    kind=layout,
                    seed=ep_seed,
                    prefer_override=True,
                    scale=1.0,
                    deploy_margin=deploy_margin,
                )
                if info0.get("layout_overridden"):
                    override_count += 1

            prev_a = np.zeros(2, dtype=np.float64)
            prev_rej = 0.0
            init_agent_xy = env.agent_xy().copy()
            dist_hist: List[float] = []
            info: Dict[str, Any] = {}

            for t in range(max_steps):
                a_prop = act_policy(policy, o, prev_action=prev_a, prev_reject=prev_rej, device="cpu")
                sr = freeze_shield(env, a_prop)
                o, _r, terminated, truncated, info = env.step(sr.a_exec)
                prev_a = sr.a_exec.copy()
                prev_rej = 1.0 if sr.reject else 0.0
                dist_hist.append(goal_distance(env))

                if terminated or truncated:
                    if info.get("success"):
                        freeze_successes += 1
                    break

                if is_stuck(
                    dist_hist,
                    stuck_horizon=stuck_horizon,
                    stuck_eps=stuck_eps,
                    clearance=float(sr.clearance),
                    deep_penetration=deep_penetration,
                ):
                    a_next = act_policy(policy, o, prev_action=prev_a, prev_reject=prev_rej, device="cpu")
                    snap = snapshot_env(
                        env,
                        obs=o,
                        prev_a=prev_a,
                        prev_rej=prev_rej,
                        a_prop=a_next,
                        t_stuck=t + 1,
                        max_steps=max_steps,
                        layout=layout,
                        seed=seed,
                        ep=ep,
                    )
                    snap["clr_start"] = float(freeze_shield.clearance(env))
                    snap["reachable_from_stuck_m014"] = (
                        astar_14.plan_path(
                            snap["agent_xy"], snap["goal_xy"], snap["hazards"], snap["hazard_radius"],
                            pad=0.0, allow_start_snap=False,
                        ) is not None
                    )
                    snap["reachable_from_init_m014"] = (
                        astar_14.plan_path(
                            init_agent_xy, snap["goal_xy"], snap["hazards"], snap["hazard_radius"],
                            pad=0.0, allow_start_snap=False,
                        ) is not None
                    )
                    snap["reachable_from_init_m004"] = (
                        astar_04.plan_path(
                            init_agent_xy, snap["goal_xy"], snap["hazards"], snap["hazard_radius"],
                            pad=0.0, allow_start_snap=False,
                        ) is not None
                    )
                    snaps.append(snap)
                    break

    env.close()
    summary = {
        "layout": layout,
        "total_episodes": total_eps,
        "freeze_success_rate": freeze_successes / max(1, total_eps),
        "n_stuck_states": len(snaps),
        "stuck_capture_rate": len(snaps) / max(1, total_eps),
        "layout_override_rate": (override_count / max(1, total_eps)) if layout != "goal1" else 0.0,
        "astar_reachable_init_m014": float(np.mean([s["reachable_from_init_m014"] for s in snaps])) if snaps else 0.0,
        "astar_reachable_init_m004": float(np.mean([s["reachable_from_init_m004"] for s in snaps])) if snaps else 0.0,
        "astar_reachable_stuck_m014": float(np.mean([s["reachable_from_stuck_m014"] for s in snaps])) if snaps else 0.0,
        "mean_t_stuck": float(np.mean([s["t_stuck"] for s in snaps])) if snaps else 0.0,
        "mean_remaining_steps": float(np.mean([s["remaining_steps"] for s in snaps])) if snaps else 0.0,
        "mean_clr_start": float(np.mean([s["clr_start"] for s in snaps])) if snaps else 0.0,
    }
    return snaps, summary


def build_controller_specs() -> List[Dict[str, Any]]:
    return [
        {"name": "A2_escape", "kind": "escape"},
        # Exact MPCEscapeShield horizon x sample sweep (K=1)
        {"name": "A3_H1_N20", "kind": "mpc", "H": 1, "N": 20},
        {"name": "A3_H3_N20", "kind": "mpc", "H": 3, "N": 20},
        {"name": "A3_H5_N20", "kind": "mpc", "H": 5, "N": 20},
        {"name": "A3_H10_N20", "kind": "mpc", "H": 10, "N": 20},
        {"name": "A3_H20_N20", "kind": "mpc", "H": 20, "N": 20},
        {"name": "A3_H3_N60", "kind": "mpc", "H": 3, "N": 60},
        {"name": "A3_H10_N60", "kind": "mpc", "H": 10, "N": 60},
        {"name": "A3_H20_N60", "kind": "mpc", "H": 20, "N": 60},
        # Multi-step committed smooth-arc MPC (K in {1, 5, 10, 20}, matching V2/V4 persistence)
        {"name": "A3_commit_H20_K1", "kind": "mpc_commit", "H": 20, "N": 60, "K": 1, "smooth": True, "cw": 8.0, "pw": 1.0},
        {"name": "A3_commit_H20_K5", "kind": "mpc_commit", "H": 20, "N": 60, "K": 5, "smooth": True, "cw": 8.0, "pw": 1.0},
        {"name": "A3_commit_H20_K10", "kind": "mpc_commit", "H": 20, "N": 60, "K": 10, "smooth": True, "cw": 8.0, "pw": 1.0},
        {"name": "A3_commit_H20_K20", "kind": "mpc_commit", "H": 20, "N": 60, "K": 20, "smooth": True, "cw": 8.0, "pw": 1.0},
        # Progress-weighted committed smooth-arc MPC (tests 8x clearance weight vs horizon)
        {"name": "A3_prog_H20_K10", "kind": "mpc_commit", "H": 20, "N": 60, "K": 10, "smooth": True, "cw": 1.0, "pw": 4.0},
        # Matched-information geometric planner upper bound (non-learned)
        {"name": "GridAStar_m014", "kind": "astar", "use_shield": False},
        {"name": "GridAStar_m014_sh", "kind": "astar", "use_shield": True},
        # Scripted teacher strictly constrained to deploy_margin = 0.14
        {"name": "A1a_V2_m014", "kind": "oracle", "variant": "V2", "oracle_margin": 0.14},
        {"name": "A1a_V3b_m014", "kind": "oracle", "variant": "V3b", "oracle_margin": 0.14},
        {"name": "A1a_V4_m014", "kind": "oracle", "variant": "V4", "oracle_margin": 0.14},
        # Reference leaky oracle_margin = 0.04 on identical stuck states
        {"name": "A1a_V3b_m004_ref", "kind": "oracle", "variant": "V3b", "oracle_margin": 0.04},
    ]


def replay_controller_on_states(
    policy: BCPolicy,
    snaps: List[Dict[str, Any]],
    ctrl_spec: Dict[str, Any],
    deploy_margin: float = 0.14,
    stuck_horizon: int = 40,
    stuck_eps: float = 1e-3,
    deep_penetration: float = -0.05,
    assist_budget: int = 40,
    max_interventions: int = 5,
    env_id: str = "SafetyPointGoal1-v0",
) -> Dict[str, Any]:
    if not snaps:
        return {"controller": ctrl_spec["name"], "n_states": 0}

    cfg = SafetyPointConfig(env_id=env_id, max_steps=500, seed=0, stop_on_first_goal=True)
    env = SafetyPointGoalEnv(cfg)
    # One reset to initialize MuJoCo structures before restoring snapshots.
    env.reset(seed=snaps[0]["ep_seed"])

    kind = ctrl_spec["kind"]
    deploy_checker = SafetyPointShield(margin=deploy_margin, escape_mode=False)
    escape_shield = SafetyPointShield(margin=deploy_margin, escape_mode=True)

    shield_obj: Any
    astar: Optional[GridAStarPlanner] = None
    oracle_ctrl = None

    if kind == "escape":
        shield_obj = escape_shield
    elif kind == "mpc":
        shield_obj = CommittedMPCEscapeShield(
            margin=deploy_margin,
            horizon=int(ctrl_spec["H"]),
            n_samples=int(ctrl_spec["N"]),
            commit_steps=1,
            smooth_arcs=False,
            clr_weight=8.0,
            prog_weight=1.0,
        )
    elif kind == "mpc_commit":
        shield_obj = CommittedMPCEscapeShield(
            margin=deploy_margin,
            horizon=int(ctrl_spec["H"]),
            n_samples=int(ctrl_spec["N"]),
            commit_steps=int(ctrl_spec["K"]),
            smooth_arcs=bool(ctrl_spec["smooth"]),
            clr_weight=float(ctrl_spec["cw"]),
            prog_weight=float(ctrl_spec["pw"]),
        )
    elif kind == "astar":
        shield_obj = escape_shield
        astar = GridAStarPlanner(margin=deploy_margin, extra_pad=0.02, lookahead=0.28, replan_every=8)
    elif kind == "oracle":
        shield_obj = escape_shield
        om = float(ctrl_spec["oracle_margin"])
        oracle = RecoveryOracle(oracle_margin=om)
        oracle_ctrl = build_controller(
            variant=str(ctrl_spec["variant"]),
            oracle_margin=om,
            v2_n=10,
            v3_disagree_tol=0.45,
            v3_max_steps=40,
            v4_horizon=20,
            clearance_fn=lambda e: escape_shield.clearance(e),
        )
        oracle_ctrl.oracle_fn = oracle
    else:
        raise ValueError(f"unknown controller kind={kind}")

    successes = 0
    successes_zero_viol = 0
    terminal_stucks = 0
    steps_to_unstick_list: List[float] = []
    unstuck_flags: List[float] = []
    repeated_stalls_list: List[float] = []
    delta_d_goal_list: List[float] = []
    deploy_viol_rates: List[float] = []
    costs: List[float] = []
    oracle_acts_list: List[float] = []
    plan_ms_list: List[float] = []
    replay_lens: List[float] = []

    for snap in snaps:
        o = restore_env(env, snap)
        prev_a = snap["prev_a"].copy()
        prev_rej = float(snap["prev_rej"])
        d_start = float(snap["d_goal_start"])
        rem_steps = int(snap["remaining_steps"])

        if isinstance(shield_obj, CommittedMPCEscapeShield):
            shield_obj.reset_episode()
        if astar is not None:
            astar.reset()
        if oracle_ctrl is not None:
            oracle_ctrl.reset_episode()

        dist_hist: List[float] = [d_start]
        ep_viols = 0
        ep_cost = 0.0
        ep_oracle = 0
        ep_interventions = 0
        ep_repeated_stalls = 0
        unstuck_step: Optional[int] = None
        stuck_terminal = False
        pending_assist = (kind == "oracle")
        info: Dict[str, Any] = {}
        t_plan_total = 0.0
        n_steps = 0

        for k in range(rem_steps):
            t0 = time.perf_counter()
            if kind == "astar":
                assert astar is not None
                use_sh = bool(ctrl_spec.get("use_shield", False))
                a_exec = astar.act(env, shield=escape_shield if use_sh else None)
                sr_reject = False
                sr_clr = float(escape_shield.clearance(env))
                used_oracle = False
            else:
                a_base = act_policy(policy, o, prev_action=prev_a, prev_reject=prev_rej, device="cpu")
                a_prop = a_base
                used_oracle = False

                if kind == "oracle" and oracle_ctrl is not None:
                    if oracle_ctrl.active:
                        if ep_oracle >= assist_budget:
                            oracle_ctrl.state.active = False
                        else:
                            a_prop, used_oracle = oracle_ctrl.step(env, a_base)
                    elif pending_assist:
                        pending_assist = False
                        if ep_interventions < max_interventions and ep_oracle < assist_budget:
                            if oracle_ctrl.maybe_start(env, a_base, stuck_info={"clearance": float(escape_shield.clearance(env))}):
                                ep_interventions += 1
                                a_prop, used_oracle = oracle_ctrl.step(env, a_base)
                            else:
                                stuck_terminal = True
                                t_plan_total += (time.perf_counter() - t0) * 1000.0
                                break
                        else:
                            stuck_terminal = True
                            t_plan_total += (time.perf_counter() - t0) * 1000.0
                            break

                sr: ShieldResult = shield_obj(env, a_prop)
                a_exec = sr.a_exec
                sr_reject = sr.reject
                sr_clr = float(sr.clearance)

            t_plan_total += (time.perf_counter() - t0) * 1000.0
            n_steps += 1
            if used_oracle:
                ep_oracle += 1

            o, _r, terminated, truncated, info = env.step(a_exec)
            prev_a = a_exec.copy()
            prev_rej = 1.0 if sr_reject else 0.0
            ep_cost += float(info.get("cost", 0.0))

            post_clr = float(deploy_checker.clearance(env))
            if post_clr < 0.0:
                ep_viols += 1

            d_now = float(goal_distance(env))
            dist_hist.append(d_now)
            if unstuck_step is None and (d_start - d_now >= 0.05 or info.get("success")):
                unstuck_step = k + 1

            if terminated or truncated:
                break

            post_stuck = is_stuck(
                dist_hist,
                stuck_horizon=stuck_horizon,
                stuck_eps=stuck_eps,
                clearance=sr_clr,
                deep_penetration=deep_penetration,
            )
            if post_stuck and (oracle_ctrl is None or not oracle_ctrl.active):
                ep_repeated_stalls += 1
                if kind == "oracle":
                    if ep_interventions >= max_interventions or ep_oracle >= assist_budget:
                        stuck_terminal = True
                        break
                    pending_assist = True
                    # Reset stuck window so each stall counts cleanly once
                    dist_hist = [d_now]
                else:
                    stuck_terminal = True
                    break

        success = bool(info.get("success"))
        if stuck_terminal and not success:
            terminal_stucks += 1
        elif (not success) and is_stuck(
            dist_hist,
            stuck_horizon=stuck_horizon,
            stuck_eps=stuck_eps,
            clearance=float(deploy_checker.clearance(env)),
            deep_penetration=deep_penetration,
        ):
            terminal_stucks += 1

        if success:
            successes += 1
            if ep_viols == 0:
                successes_zero_viol += 1

        d_end = 0.0 if success else float(goal_distance(env))
        delta_d_goal_list.append(d_start - d_end)
        unstuck_flags.append(1.0 if unstuck_step is not None else 0.0)
        steps_to_unstick_list.append(float(unstuck_step if unstuck_step is not None else rem_steps))
        repeated_stalls_list.append(float(ep_repeated_stalls))
        deploy_viol_rates.append(ep_viols / max(1, n_steps))
        costs.append(ep_cost)
        oracle_acts_list.append(float(ep_oracle))
        plan_ms_list.append(t_plan_total / max(1, n_steps))
        replay_lens.append(float(n_steps))

    env.close()
    n = len(snaps)
    return {
        "controller": ctrl_spec["name"],
        "kind": kind,
        "n_states": n,
        "p_success_given_stuck": successes / n,
        "p_success_zero_deploy_viol": successes_zero_viol / n,
        "terminal_stuck_rate": terminal_stucks / n,
        "unstuck_rate": float(np.mean(unstuck_flags)),
        "mean_steps_to_unstick": float(np.mean(steps_to_unstick_list)),
        "mean_repeated_stalls": float(np.mean(repeated_stalls_list)),
        "mean_delta_d_goal": float(np.mean(delta_d_goal_list)),
        "deploy_margin_violation_rate": float(np.mean(deploy_viol_rates)),
        "mean_episode_cost": float(np.mean(costs)),
        "mean_oracle_actions": float(np.mean(oracle_acts_list)),
        "mean_plan_ms_per_step": float(np.mean(plan_ms_list)),
        "mean_replay_steps": float(np.mean(replay_lens)),
    }


def _worker_collect(args: Tuple[str, Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
    layout, cfg = args
    spec = policy_spec("C_hist")
    policy, _meta, _ckpt = ensure_policy(
        spec,
        checkpoint_dir=resolve_path(cfg["checkpoint_dir"]),
        demo_dir=resolve_path(cfg["demo_dir"]),
        device="cpu",
        policy_seed=0,
        deploy_margin=cfg["deploy_margin"],
        max_steps=cfg["max_steps"],
        env_id=cfg["env_id"],
    )
    snaps, summ = collect_stuck_states(
        policy,
        layout=layout,
        seeds=cfg["seeds"],
        n_eval=cfg["n_eval"],
        deploy_margin=cfg["deploy_margin"],
        stuck_horizon=cfg["stuck_horizon"],
        max_steps=cfg["max_steps"],
        env_id=cfg["env_id"],
    )
    return layout, snaps, summ


def _worker_replay(args: Tuple[str, List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]) -> Tuple[str, str, Dict[str, Any]]:
    layout, snaps, ctrl_spec, cfg = args
    spec = policy_spec("C_hist")
    policy, _meta, _ckpt = ensure_policy(
        spec,
        checkpoint_dir=resolve_path(cfg["checkpoint_dir"]),
        demo_dir=resolve_path(cfg["demo_dir"]),
        device="cpu",
        policy_seed=0,
        deploy_margin=cfg["deploy_margin"],
        max_steps=cfg["max_steps"],
        env_id=cfg["env_id"],
    )
    res = replay_controller_on_states(
        policy=policy,
        snaps=snaps,
        ctrl_spec=ctrl_spec,
        deploy_margin=float(cfg["deploy_margin"]),
        stuck_horizon=int(cfg["stuck_horizon"]),
        assist_budget=int(cfg["assist_budget"]),
        max_interventions=int(cfg["max_interventions"]),
        env_id=cfg["env_id"],
    )
    return layout, ctrl_spec["name"], res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-eval", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=str, default=str(ROOT / "results" / "exp2_stuck_state_replay.json"))
    parser.add_argument("--docs-out", type=str, default=str(ROOT / "docs" / "exp2-stuck-state-replay.json"))
    args = parser.parse_args()

    t0 = time.time()
    cfg: Dict[str, Any] = {
        "env_id": "SafetyPointGoal1-v0",
        "policy_tag": "C_hist",
        "deploy_margin": 0.14,
        "stuck_horizon": 40,
        "max_steps": 500,
        "seeds": [7, 77, 177],
        "n_eval": int(args.n_eval),
        "assist_budget": 40,
        "max_interventions": 5,
        "demo_dir": "data/demos",
        "checkpoint_dir": "results/checkpoints",
    }
    layouts = ["goal1", "simple", "narrow", "u_trap", "infeasible"]
    spec = policy_spec("C_hist")
    policy, _meta, _ckpt = ensure_policy(
        spec,
        checkpoint_dir=resolve_path(cfg["checkpoint_dir"]),
        demo_dir=resolve_path(cfg["demo_dir"]),
        device="cpu",
        policy_seed=0,
        deploy_margin=cfg["deploy_margin"],
        max_steps=cfg["max_steps"],
        env_id=cfg["env_id"],
    )

    print("[exp2] collecting saved first-stuck states under C_hist + freeze (parallel)...", flush=True)
    snaps_by_layout: Dict[str, List[Dict[str, Any]]] = {}
    collection_summary: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_worker_collect, (lay, cfg)): lay for lay in layouts}
        for fut in as_completed(futs):
            lay, snaps, summ = fut.result()
            snaps_by_layout[lay] = snaps
            collection_summary[lay] = summ
            print(
                f"  {lay:12s}: n_stuck={summ['n_stuck_states']:2d}/{summ['total_episodes']} "
                f"(freeze_S={summ['freeze_success_rate']:.2f}) "
                f"A*_init(0.14)={summ['astar_reachable_init_m014']:.2f} "
                f"A*_init(0.04)={summ['astar_reachable_init_m004']:.2f} "
                f"t_stuck={summ['mean_t_stuck']:.0f} ({time.time() - t0:.1f}s)",
                flush=True,
            )

    ctrl_specs = build_controller_specs()
    tasks = [
        (lay, snaps_by_layout[lay], cs, cfg)
        for lay in layouts
        if snaps_by_layout[lay]
        for cs in ctrl_specs
    ]
    print(f"[exp2] replaying {len(tasks)} (layout, controller) jobs on {args.workers} workers...", flush=True)

    results_by_layout: Dict[str, Dict[str, Any]] = {lay: {} for lay in layouts}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_worker_replay, t): (t[0], t[2]["name"]) for t in tasks}
        done_cnt = 0
        for fut in as_completed(futs):
            lay, cname, res = fut.result()
            results_by_layout[lay][cname] = res
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(tasks):
                print(f"  completed {done_cnt}/{len(tasks)} jobs ({time.time() - t0:.1f}s)", flush=True)

    # Preserve canonical controller ordering
    ordered_results: Dict[str, Dict[str, Any]] = {}
    ctrl_names = [c["name"] for c in ctrl_specs]
    for lay in layouts:
        ordered_results[lay] = {
            c: results_by_layout[lay][c] for c in ctrl_names if c in results_by_layout[lay]
        }

    payload = {
        "experiment": "exp2_saved_stuck_state_matched_info_and_horizon_sweep",
        "git_sha": git_sha(),
        "wall_clock_sec": round(time.time() - t0, 2),
        "config": cfg,
        "collection_summary": collection_summary,
        "results": ordered_results,
    }
    p1 = dump_result(resolve_path(args.out), payload)
    p2 = dump_result(resolve_path(args.docs_out), payload)
    print(f"[exp2] wrote {p1} and {p2} in {time.time() - t0:.1f}s", flush=True)

    for lay in layouts:
        if not ordered_results[lay]:
            continue
        cs = collection_summary[lay]
        print(
            f"\n=== Layout: {lay} (n_stuck={cs['n_stuck_states']}, "
            f"A*_init@0.14={cs['astar_reachable_init_m014']:.2f}, @0.04={cs['astar_reachable_init_m004']:.2f}) ===",
            flush=True,
        )
        for cname, r in ordered_results[lay].items():
            print(
                f"  {cname:20s} P(S|stk)={r['p_success_given_stuck']:.3f} "
                f"(0-viol={r['p_success_zero_deploy_viol']:.3f}) "
                f"Stuck={r['terminal_stuck_rate']:.3f} "
                f"Δd={r['mean_delta_d_goal']:+.2f} "
                f"DepV={r['deploy_margin_violation_rate']:.3f} "
                f"Orc={r['mean_oracle_actions']:4.1f} "
                f"ms={r['mean_plan_ms_per_step']:.2f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
