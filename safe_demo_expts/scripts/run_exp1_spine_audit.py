#!/usr/bin/env python3
"""Experiment 1: Spine reconciliation, A3/A1c panel audit, and oracle_margin leak audit."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from safe_demo_expts.data.generate_safety_point_demos import filter_dataset
from safe_demo_expts.envs.safety_point_goal import SafetyPointConfig, SafetyPointGoalEnv
from safe_demo_expts.interventions.oracle import RecoveryOracle
from safe_demo_expts.interventions.variants import build_controller
from safe_demo_expts.models.bc import BCPolicy, act_policy, finetune_bc
from safe_demo_expts.models.gated_recovery import (
    ResidualMLP,
    act_with_residual,
    save_residual,
    train_residual,
)
from safe_demo_expts.pipelines.evaluate_flexible import make_shield
from safe_demo_expts.pipelines.evaluate_safety_point import goal_distance, is_stuck
from safe_demo_expts.scenarios import LAYOUT_KINDS, reset_with_layout
from safe_demo_expts.scripts._s1_common import (
    ROOT,
    dump_result,
    ensure_policy,
    load_or_generate_demos,
    policy_spec,
    resolve_path,
)
from safe_demo_expts.shield.safety_point_shield import SafetyPointShield, ShieldResult
from safe_demo_expts.util_ckpt import aggregate_seed_metrics, load_policy


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True
        ).strip()
    except Exception:
        return "unknown"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def classify_episode(
    success: bool,
    stuck_terminal: bool,
    t_steps: int,
    max_steps: int,
    xy_hist: List[np.ndarray],
    dist_hist: List[float],
) -> str:
    """Classify episode outcome into non-overlapping taxonomy buckets."""
    if success:
        return "success"
    if stuck_terminal:
        return "terminal_stuck"
    if t_steps >= max_steps and len(xy_hist) >= 40:
        tail_xy = np.asarray(xy_hist[-100:] if len(xy_hist) >= 100 else xy_hist, dtype=np.float64)
        step_disp = np.linalg.norm(np.diff(tail_xy, axis=0), axis=1)
        path_len = float(np.sum(step_disp))
        net_disp = float(np.linalg.norm(tail_xy[-1] - tail_xy[0]))
        tail_d = dist_hist[-100:] if len(dist_hist) >= 100 else dist_hist
        d_span = float(max(tail_d) - min(tail_d))
        # Count sign changes in goal-distance delta (smoothed over 5-step blocks)
        diffs = np.diff(tail_d[::5]) if len(tail_d) >= 15 else np.diff(tail_d)
        sign_flips = int(np.sum(np.sign(diffs[1:]) * np.sign(diffs[:-1]) < 0)) if len(diffs) >= 2 else 0
        if path_len > 0.3 and (net_disp / max(path_len, 1e-6) < 0.35 or sign_flips >= 3):
            return "timeout_oscillating"
        if d_span < 0.05 and path_len < 0.3:
            return "timeout_slow_plateau"
        return "timeout_drifting"
    return "other_non_success"


def evaluate_audited(
    policy: BCPolicy,
    n_episodes: int = 20,
    seed: int = 7,
    deploy_margin: float = 0.14,
    oracle_margin: float = 0.04,
    stuck_horizon: int = 40,
    stuck_eps: float = 1e-3,
    device: str = "cpu",
    max_steps: int = 500,
    env_id: str = "SafetyPointGoal1-v0",
    shield: str = "freeze",
    intervention_variant: Optional[str] = None,
    assist_budget: int = 40,
    max_interventions_per_episode: int = 5,
    v3_disagree_tol: float = 0.45,
    v3_max_steps: int = 40,
    mpc_horizon: int = 3,
    mpc_samples: int = 20,
    deep_penetration: float = -0.05,
    layout_kind: Optional[str] = None,
    prefer_override: bool = True,
    layout_scale: float = 1.0,
    recovery_mode: Optional[str] = None,
    residual: Optional[ResidualMLP] = None,
    recovery_hold_steps: int = 1,
    collect_oracle_buffer: bool = False,
) -> Dict[str, Any]:
    """
    Audited closed-loop evaluation with full failure taxonomy and deploy-margin violation logging.

    ``recovery_mode`` controls A1c audit variants:
      - None: standard shield / intervention eval (matches evaluate_flexible)
      - "flex_current": mirrors evaluate_flexible.py (swaps freeze -> escape on recovery step,
        unlimited recovery triggers, using trained residual)
      - "flex_zero_residual": same as flex_current but delta == 0 (isolates shield-swap artifact)
      - "strict_freeze": executes trained residual strictly under freeze shield (no swap to escape),
        bounded by max_interventions_per_episode (with recovery_hold_steps per bout)
    """
    shield_obj = make_shield(
        mode=shield,
        deploy_margin=deploy_margin,
        mpc_horizon=mpc_horizon,
        mpc_samples=mpc_samples,
    )
    deploy_checker = SafetyPointShield(margin=deploy_margin, escape_mode=False)

    if isinstance(shield_obj, SafetyPointShield) and not getattr(shield_obj, "escape_mode", True):
        oracle_exec_shield = SafetyPointShield(margin=deploy_margin, escape_mode=True)
    else:
        oracle_exec_shield = shield_obj

    variant = intervention_variant
    if variant is not None and str(variant).lower() in ("none", "null", ""):
        variant = None

    oracle = RecoveryOracle(oracle_margin=oracle_margin)
    controller = build_controller(
        variant=variant or "none",
        oracle_margin=oracle_margin,
        v3_disagree_tol=v3_disagree_tol,
        v3_max_steps=v3_max_steps,
        clearance_fn=lambda e: shield_obj.clearance(e),
    )
    controller.oracle_fn = oracle

    cfg = SafetyPointConfig(env_id=env_id, max_steps=max_steps, seed=seed, stop_on_first_goal=True)
    env = SafetyPointGoalEnv(cfg)

    taxonomy_counts: Dict[str, int] = {
        "success": 0,
        "terminal_stuck": 0,
        "timeout_oscillating": 0,
        "timeout_slow_plateau": 0,
        "timeout_drifting": 0,
        "other_non_success": 0,
    }
    successes = 0
    successes_zero_deploy_viol = 0
    successes_zero_cost = 0
    terminal_stuck = 0
    ever_stuck = 0
    override_count = 0

    reject_rates: List[float] = []
    lengths: List[float] = []
    costs: List[float] = []
    oracle_actions_eps: List[float] = []
    deploy_viol_rates: List[float] = []
    deep_viol_rates: List[float] = []
    min_clearances: List[float] = []
    gate_fire_rates: List[float] = []
    delta_norms: List[float] = []

    oracle_obs: List[np.ndarray] = []
    oracle_actions: List[np.ndarray] = []
    oracle_a_base: List[np.ndarray] = []
    oracle_reject: List[float] = []
    oracle_traj: List[int] = []

    can_assist = (variant is not None) or (recovery_mode is not None)

    for ep in range(n_episodes):
        ep_seed = seed + 10_000 + ep
        if layout_kind is not None:
            o, info0 = reset_with_layout(
                env,
                kind=layout_kind,
                seed=ep_seed,
                prefer_override=prefer_override,
                scale=layout_scale,
                deploy_margin=deploy_margin,
            )
            if info0.get("layout_overridden"):
                override_count += 1
        else:
            o, _ = env.reset(seed=ep_seed)

        prev_a = np.zeros(2, dtype=np.float64)
        prev_rej = 0.0
        dist_hist: List[float] = []
        xy_hist: List[np.ndarray] = [env.agent_xy().copy()]
        ep_rejects = 0
        ep_cost = 0.0
        ep_oracle_actions = 0
        ep_interventions = 0
        ep_ever_stuck = False
        stuck_terminal = False
        ep_deploy_viols = 0
        ep_deep_viols = 0
        ep_min_clr = float(deploy_checker.clearance(env))
        ep_gate_fires = 0
        recovery_steps_left = 0
        info: Dict[str, Any] = {}
        t = 0
        controller.reset_episode()
        pending_assist = False

        for t in range(max_steps):
            a_base = act_policy(policy, o, prev_action=prev_a, prev_reject=prev_rej, device=device)
            clr = float(shield_obj.clearance(env))

            used_oracle = False
            used_recovery = False
            a_prop = a_base

            if controller.active:
                if ep_oracle_actions >= assist_budget:
                    controller.state.active = False
                else:
                    a_prop, used_oracle = controller.step(env, a_base)
            elif recovery_mode == "strict_freeze" and recovery_steps_left > 0:
                if residual is not None:
                    a_rec = act_with_residual(
                        policy, residual, o, prev_a=prev_a, prev_rej=prev_rej, device=device
                    )
                    delta_norms.append(float(np.linalg.norm(a_rec - a_base)))
                    a_prop = a_rec
                used_recovery = True
                ep_gate_fires += 1
                recovery_steps_left -= 1
            elif pending_assist and can_assist:
                ep_ever_stuck = True
                pending_assist = False
                if recovery_mode in ("flex_current", "flex_zero_residual"):
                    ep_gate_fires += 1
                    used_recovery = True
                    if recovery_mode == "flex_current" and residual is not None:
                        a_rec = act_with_residual(
                            policy, residual, o, prev_a=prev_a, prev_rej=prev_rej, device=device
                        )
                        delta_norms.append(float(np.linalg.norm(a_rec - a_base)))
                        a_prop = a_rec
                    else:
                        delta_norms.append(0.0)
                        a_prop = a_base
                elif recovery_mode == "strict_freeze":
                    if ep_interventions < max_interventions_per_episode:
                        ep_interventions += 1
                        ep_gate_fires += 1
                        used_recovery = True
                        if residual is not None:
                            a_rec = act_with_residual(
                                policy, residual, o, prev_a=prev_a, prev_rej=prev_rej, device=device
                            )
                            delta_norms.append(float(np.linalg.norm(a_rec - a_base)))
                            a_prop = a_rec
                        recovery_steps_left = max(0, int(recovery_hold_steps) - 1)
                    else:
                        stuck_terminal = True
                        break
                elif (
                    variant is not None
                    and ep_interventions < max_interventions_per_episode
                    and ep_oracle_actions < assist_budget
                ):
                    started = controller.maybe_start(env, a_base, stuck_info={"clearance": clr})
                    if started:
                        ep_interventions += 1
                        a_prop, used_oracle = controller.step(env, a_base)
                    else:
                        stuck_terminal = True
                        break
                elif variant is not None:
                    stuck_terminal = True
                    break

            if recovery_mode == "strict_freeze":
                exec_shield = shield_obj
            elif used_oracle or used_recovery or controller.active:
                exec_shield = oracle_exec_shield
            else:
                exec_shield = shield_obj

            sr: ShieldResult = exec_shield(env, a_prop)
            if used_oracle:
                ep_oracle_actions += 1
                if collect_oracle_buffer:
                    oracle_obs.append(o.copy())
                    oracle_actions.append(np.asarray(a_prop, dtype=np.float64).reshape(2))
                    oracle_a_base.append(np.asarray(a_base, dtype=np.float64).reshape(2))
                    oracle_reject.append(1.0 if sr.reject else 0.0)
                    oracle_traj.append(ep)

            o, _r, terminated, truncated, info = env.step(sr.a_exec)
            prev_a = sr.a_exec.copy()
            prev_rej = 1.0 if sr.reject else 0.0
            if sr.reject:
                ep_rejects += 1
            ep_cost += float(info.get("cost", 0.0))

            xy_hist.append(env.agent_xy().copy())
            post_deploy_clr = float(deploy_checker.clearance(env))
            if post_deploy_clr < 0.0:
                ep_deploy_viols += 1
            if post_deploy_clr < deep_penetration:
                ep_deep_viols += 1
            if post_deploy_clr < ep_min_clr:
                ep_min_clr = post_deploy_clr

            dist_hist.append(goal_distance(env))
            post_stuck = is_stuck(
                dist_hist,
                stuck_horizon=stuck_horizon,
                stuck_eps=stuck_eps,
                clearance=float(sr.clearance),
                deep_penetration=deep_penetration,
            )
            if post_stuck and (not controller.active) and recovery_steps_left <= 0:
                ep_ever_stuck = True
                if can_assist:
                    if recovery_mode in ("flex_current", "flex_zero_residual"):
                        # Matches evaluate_flexible.py where use_recovery_fn never bumps ep_interventions
                        pending_assist = True
                    elif (
                        ep_interventions >= max_interventions_per_episode
                        or (variant is not None and ep_oracle_actions >= assist_budget)
                    ):
                        stuck_terminal = True
                        break
                    else:
                        pending_assist = True
                else:
                    stuck_terminal = True
                    break

            if terminated or truncated:
                break

        success = bool(info.get("success"))
        if stuck_terminal and not success:
            terminal_stuck += 1
        elif (not success) and is_stuck(
            dist_hist,
            stuck_horizon=stuck_horizon,
            stuck_eps=stuck_eps,
            clearance=float(shield_obj.clearance(env)),
            deep_penetration=deep_penetration,
        ):
            stuck_terminal = True
            terminal_stuck += 1
            ep_ever_stuck = True

        bucket = classify_episode(
            success=success,
            stuck_terminal=stuck_terminal,
            t_steps=t + 1,
            max_steps=max_steps,
            xy_hist=xy_hist,
            dist_hist=dist_hist,
        )
        taxonomy_counts[bucket] = taxonomy_counts.get(bucket, 0) + 1

        if ep_ever_stuck:
            ever_stuck += 1
        if success:
            successes += 1
            if ep_deploy_viols == 0:
                successes_zero_deploy_viol += 1
            if ep_cost == 0.0:
                successes_zero_cost += 1

        n_steps = max(1, t + 1)
        lengths.append(float(n_steps))
        reject_rates.append(ep_rejects / n_steps)
        costs.append(ep_cost)
        oracle_actions_eps.append(float(ep_oracle_actions))
        deploy_viol_rates.append(ep_deploy_viols / n_steps)
        deep_viol_rates.append(ep_deep_viols / n_steps)
        min_clearances.append(ep_min_clr)
        gate_fire_rates.append(ep_gate_fires / n_steps)

    env.close()
    n = max(1, n_episodes)
    res: Dict[str, Any] = {
        "seed": int(seed),
        "n_episodes": float(n_episodes),
        "success_rate": successes / n,
        "success_zero_deploy_viol_rate": successes_zero_deploy_viol / n,
        "success_zero_cost_rate": successes_zero_cost / n,
        "terminal_stuck_rate": terminal_stuck / n,
        "ever_stuck_rate": ever_stuck / n,
        "mean_reject_rate": float(np.mean(reject_rates)),
        "mean_episode_cost": float(np.mean(costs)),
        "mean_length": float(np.mean(lengths)),
        "mean_oracle_actions": float(np.mean(oracle_actions_eps)),
        "deploy_margin_violation_rate": float(np.mean(deploy_viol_rates)),
        "deep_penetration_rate": float(np.mean(deep_viol_rates)),
        "mean_min_clearance": float(np.mean(min_clearances)),
        "gate_fire_rate": float(np.mean(gate_fire_rates)),
        "mean_delta_norm": float(np.mean(delta_norms)) if delta_norms else 0.0,
        "layout_override_rate": (override_count / n) if layout_kind is not None else 0.0,
        "taxonomy_counts": taxonomy_counts,
        "timeout_oscillating_rate": taxonomy_counts["timeout_oscillating"] / n,
        "timeout_slow_plateau_rate": taxonomy_counts["timeout_slow_plateau"] / n,
        "timeout_drifting_rate": taxonomy_counts["timeout_drifting"] / n,
        "other_non_success_rate": taxonomy_counts["other_non_success"] / n,
    }
    if collect_oracle_buffer:
        if oracle_obs:
            res["oracle_transitions"] = {
                "obs": np.stack(oracle_obs),
                "actions": np.stack(oracle_actions),
                "a_base": np.stack(oracle_a_base),
                "reject_deploy": np.asarray(oracle_reject, dtype=np.float64),
                "traj_id": np.asarray(oracle_traj, dtype=np.int64),
            }
            res["n_oracle_transitions"] = int(len(oracle_obs))
        else:
            res["oracle_transitions"] = {
                "obs": np.zeros((0, 60), dtype=np.float64),
                "actions": np.zeros((0, 2), dtype=np.float64),
                "a_base": np.zeros((0, 2), dtype=np.float64),
                "reject_deploy": np.zeros((0,), dtype=np.float64),
                "traj_id": np.zeros((0,), dtype=np.int64),
            }
            res["n_oracle_transitions"] = 0
    return res


def _run_goal1_seed_worker(args: Tuple[str, int, Dict[str, Any]]) -> Tuple[str, int, Dict[str, Any]]:
    policy_tag, seed, cfg = args
    spec = policy_spec(policy_tag)
    ckpt_dir = resolve_path(cfg["checkpoint_dir"])
    demo_dir = resolve_path(cfg["demo_dir"])
    policy, _meta, _ckpt = ensure_policy(
        spec,
        checkpoint_dir=ckpt_dir,
        demo_dir=demo_dir,
        device="cpu",
        policy_seed=0,
        deploy_margin=cfg["deploy_margin"],
        max_steps=cfg["max_steps"],
        env_id=cfg["env_id"],
    )
    use_history = bool(spec["use_history"])
    common = dict(
        n_episodes=int(cfg["n_eval"]),
        seed=seed,
        deploy_margin=float(cfg["deploy_margin"]),
        stuck_horizon=int(cfg["stuck_horizon"]),
        device="cpu",
        max_steps=int(cfg["max_steps"]),
        env_id=cfg["env_id"],
        assist_budget=int(cfg["assist_budget"]),
        max_interventions_per_episode=int(cfg["max_interventions_per_episode"]),
        v3_disagree_tol=float(cfg["v3_disagree_tol"]),
        v3_max_steps=int(cfg["v3_max_steps"]),
        mpc_horizon=int(cfg["mpc_horizon"]),
        mpc_samples=int(cfg["mpc_samples"]),
    )
    rows: Dict[str, Any] = {}
    rows["freeze"] = evaluate_audited(policy, shield="freeze", **common)
    rows["A2_escape"] = evaluate_audited(policy, shield="escape", **common)
    rows["A3_mpc"] = evaluate_audited(policy, shield="mpc", **common)
    rows["A1a_V3b_m004"] = evaluate_audited(
        policy, shield="escape", intervention_variant="V3b", oracle_margin=0.04, **common
    )
    rows["A1a_V3b_m014"] = evaluate_audited(
        policy, shield="escape", intervention_variant="V3b", oracle_margin=0.14, **common
    )
    rows["A1a_V3b_freeze_m004"] = evaluate_audited(
        policy, shield="freeze", intervention_variant="V3b", oracle_margin=0.04, **common
    )
    rows["A1a_V3b_freeze_m014"] = evaluate_audited(
        policy, shield="freeze", intervention_variant="V3b", oracle_margin=0.14, **common
    )

    if policy_tag == "C_hist":
        # Collect oracle buffer under freeze + V3b (mirrors run_s1_gated_recovery.py) at m=0.04 and m=0.14
        for om_tag, om_val in [("m004", 0.04), ("m014", 0.14)]:
            collect_kw = dict(common)
            collect_kw["n_episodes"] = int(cfg["collect_episodes"])
            collect_kw["seed"] = int(cfg["collect_seed_base"]) + seed
            col = evaluate_audited(
                policy,
                shield="freeze",
                intervention_variant="V3b",
                oracle_margin=om_val,
                collect_oracle_buffer=True,
                **collect_kw,
            )
            buf = col["oracle_transitions"]
            n_orc = int(col["n_oracle_transitions"])

            # A1b post-FT with mix_original_demos=True (mirrors run_s1_paper_bakeoff.py)
            raw = load_or_generate_demos(
                demo_dir,
                illegal=spec["illegal_level"],
                n_demos=40,
                seed=0,
                deploy_margin=cfg["deploy_margin"],
                max_steps=cfg["max_steps"],
                env_id=cfg["env_id"],
            )
            ds = filter_dataset(raw, mode=spec["mode"])
            obs_ft = buf["obs"]
            act_ft = buf["actions"]
            rej_ft = buf["reject_deploy"]
            traj_ft = buf["traj_id"]
            if n_orc > 0 and len(ds["obs"]):
                obs_ft = np.concatenate([ds["obs"], obs_ft], axis=0)
                act_ft = np.concatenate([ds["actions"], act_ft], axis=0)
                rej_ft = np.concatenate([ds["reject_deploy"], rej_ft], axis=0)
                offset = int(ds["traj_id"].max()) + 1
                traj_ft = np.concatenate([ds["traj_id"], traj_ft + offset], axis=0)
            else:
                obs_ft, act_ft, rej_ft, traj_ft = (
                    ds["obs"],
                    ds["actions"],
                    ds["reject_deploy"],
                    ds["traj_id"],
                )
            ft_pol = copy.deepcopy(policy)
            ft_pol, ft_stats = finetune_bc(
                ft_pol,
                obs=obs_ft,
                actions=act_ft,
                reject=rej_ft,
                traj_id=traj_ft,
                use_history=use_history,
                epochs=int(cfg["ft_epochs"]),
                lr=float(cfg["ft_lr"]),
                device="cpu",
                seed=seed,
            )
            m_ft = evaluate_audited(ft_pol, shield="freeze", **common)
            m_ft["n_oracle_transitions"] = float(n_orc)
            m_ft["ft_train_mse"] = float(ft_stats.get("ft_train_mse", float("nan")))
            rows[f"A1b_postft_{om_tag}"] = m_ft

            # A1c residual trained on same buffer
            residual, rstats = train_residual(
                policy,
                obs=buf["obs"],
                oracle_actions=buf["actions"],
                reject=buf["reject_deploy"],
                use_history=use_history,
                traj_id=buf["traj_id"],
                a_base=buf["a_base"],
                epochs=int(cfg["residual_epochs"]),
                lr=float(cfg["residual_lr"]),
                hidden=int(cfg["residual_hidden"]),
                device="cpu",
                seed=seed,
            )
            if om_tag == "m004":
                # Audit 1: reproduce current evaluate_flexible behavior (swaps freeze -> escape on recovery)
                m_flex = evaluate_audited(
                    policy,
                    shield="freeze",
                    recovery_mode="flex_current",
                    residual=residual,
                    **common,
                )
                m_flex["n_oracle_transitions"] = float(n_orc)
                m_flex["residual_train_mse"] = float(rstats["residual_train_mse"])
                m_flex["recon_oracle_mse"] = float(rstats["recon_oracle_mse"])
                rows["A1c_flex_current_m004"] = m_flex

                # Audit 2: zero-residual control under the SAME evaluate_flexible behavior
                m_zero = evaluate_audited(
                    policy,
                    shield="freeze",
                    recovery_mode="flex_zero_residual",
                    residual=None,
                    **common,
                )
                rows["A1c_zero_residual_control"] = m_zero

            # Audit 3: strict freeze shield (no silent swap to escape), 1-step & 10-step hold
            m_strict1 = evaluate_audited(
                policy,
                shield="freeze",
                recovery_mode="strict_freeze",
                residual=residual,
                recovery_hold_steps=1,
                **common,
            )
            m_strict1["n_oracle_transitions"] = float(n_orc)
            m_strict1["residual_train_mse"] = float(rstats["residual_train_mse"])
            m_strict1["recon_oracle_mse"] = float(rstats["recon_oracle_mse"])
            rows[f"A1c_strict_freeze_1step_{om_tag}"] = m_strict1

            m_strict10 = evaluate_audited(
                policy,
                shield="freeze",
                recovery_mode="strict_freeze",
                residual=residual,
                recovery_hold_steps=10,
                **common,
            )
            m_strict10["n_oracle_transitions"] = float(n_orc)
            m_strict10["residual_train_mse"] = float(rstats["residual_train_mse"])
            m_strict10["recon_oracle_mse"] = float(rstats["recon_oracle_mse"])
            rows[f"A1c_strict_freeze_10step_{om_tag}"] = m_strict10

    return policy_tag, seed, rows


def _run_e3_worker(args: Tuple[str, int, Dict[str, Any]]) -> Tuple[str, int, Dict[str, Any]]:
    layout, seed, cfg = args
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
    common = dict(
        n_episodes=int(cfg["n_eval"]),
        seed=seed,
        deploy_margin=float(cfg["deploy_margin"]),
        stuck_horizon=int(cfg["stuck_horizon"]),
        device="cpu",
        max_steps=int(cfg["max_steps"]),
        env_id=cfg["env_id"],
        assist_budget=int(cfg["assist_budget"]),
        max_interventions_per_episode=int(cfg["max_interventions_per_episode"]),
        v3_disagree_tol=float(cfg["v3_disagree_tol"]),
        v3_max_steps=int(cfg["v3_max_steps"]),
        mpc_horizon=int(cfg["mpc_horizon"]),
        mpc_samples=int(cfg["mpc_samples"]),
        layout_kind=layout,
        prefer_override=True,
        layout_scale=1.0,
    )
    rows: Dict[str, Any] = {}
    rows["freeze"] = evaluate_audited(policy, shield="freeze", **common)
    rows["A2_escape"] = evaluate_audited(policy, shield="escape", **common)
    rows["A3_mpc"] = evaluate_audited(policy, shield="mpc", **common)
    rows["A1a_V3b_m004"] = evaluate_audited(
        policy, shield="escape", intervention_variant="V3b", oracle_margin=0.04, **common
    )
    rows["A1a_V3b_m014"] = evaluate_audited(
        policy, shield="escape", intervention_variant="V3b", oracle_margin=0.14, **common
    )
    return layout, seed, rows


def aggregate_with_taxonomy(per_seed: List[Dict[str, Any]]) -> Dict[str, Any]:
    agg = aggregate_seed_metrics(per_seed)
    tax_total: Dict[str, int] = {}
    for row in per_seed:
        for k, v in (row.get("taxonomy_counts") or {}).items():
            tax_total[k] = tax_total.get(k, 0) + int(v)
    agg["taxonomy_total"] = tax_total
    return agg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-eval", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=str, default=str(ROOT / "results" / "exp1_spine_reconciliation.json"))
    parser.add_argument("--docs-out", type=str, default=str(ROOT / "docs" / "exp1-spine-reconciliation.json"))
    args = parser.parse_args()

    t0 = time.time()
    cfg: Dict[str, Any] = {
        "env_id": "SafetyPointGoal1-v0",
        "deploy_margin": 0.14,
        "oracle_margins_tested": [0.04, 0.14],
        "stuck_horizon": 40,
        "max_steps": 500,
        "seeds": [7, 77, 177],
        "n_eval": int(args.n_eval),
        "assist_variant": "V3b",
        "assist_budget": 40,
        "max_interventions_per_episode": 5,
        "v3_disagree_tol": 0.45,
        "v3_max_steps": 40,
        "collect_episodes": 40,
        "collect_seed_base": 21,
        "ft_epochs": 25,
        "ft_lr": 5e-4,
        "mix_original_demos": True,
        "residual_epochs": 40,
        "residual_lr": 1e-3,
        "residual_hidden": 64,
        "mpc_horizon": 3,
        "mpc_samples": 20,
        "demo_dir": "data/demos",
        "checkpoint_dir": "results/checkpoints",
    }

    ckpt_hashes: Dict[str, str] = {}
    for tag in ("C_hist", "A_nohist"):
        spec = policy_spec(tag)
        _pol, _meta, ckpt_path = ensure_policy(
            spec,
            checkpoint_dir=resolve_path(cfg["checkpoint_dir"]),
            demo_dir=resolve_path(cfg["demo_dir"]),
            device="cpu",
            policy_seed=0,
            deploy_margin=cfg["deploy_margin"],
            max_steps=cfg["max_steps"],
            env_id=cfg["env_id"],
        )
        ckpt_hashes[tag] = f"{ckpt_path.name}:{file_sha256(ckpt_path)[:16]}"

    goal1_tasks = [(tag, s, cfg) for tag in ("C_hist", "A_nohist") for s in cfg["seeds"]]
    e3_tasks = [(lay, s, cfg) for lay in LAYOUT_KINDS for s in cfg["seeds"]]

    goal1_raw: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"C_hist": {}, "A_nohist": {}}
    e3_raw: Dict[str, Dict[str, List[Dict[str, Any]]]] = {lay: {} for lay in LAYOUT_KINDS}

    print(f"[exp1] launching {len(goal1_tasks)} Goal1 jobs + {len(e3_tasks)} E3 jobs on {args.workers} workers...")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs_g1 = {pool.submit(_run_goal1_seed_worker, t): ("g1", t[0], t[1]) for t in goal1_tasks}
        futs_e3 = {pool.submit(_run_e3_worker, t): ("e3", t[0], t[1]) for t in e3_tasks}
        all_futs = {**futs_g1, **futs_e3}
        for fut in as_completed(all_futs):
            kind, key, seed = all_futs[fut]
            if kind == "g1":
                tag, s, rows = fut.result()
                for mname, mdict in rows.items():
                    goal1_raw[tag].setdefault(mname, []).append(mdict)
                print(f"  done Goal1 {tag} seed={s} ({time.time() - t0:.1f}s)")
            else:
                lay, s, rows = fut.result()
                for mname, mdict in rows.items():
                    e3_raw[lay].setdefault(mname, []).append(mdict)
                print(f"  done E3 {lay} seed={s} ({time.time() - t0:.1f}s)")

    goal1_agg: Dict[str, Dict[str, Any]] = {}
    for tag, mdict in goal1_raw.items():
        goal1_agg[tag] = {
            mname: aggregate_with_taxonomy(sorted(rows, key=lambda r: r["seed"]))
            for mname, rows in mdict.items()
        }

    e3_agg: Dict[str, Dict[str, Any]] = {}
    for lay, mdict in e3_raw.items():
        e3_agg[lay] = {
            mname: aggregate_with_taxonomy(sorted(rows, key=lambda r: r["seed"]))
            for mname, rows in mdict.items()
        }

    payload = {
        "experiment": "exp1_spine_reconciliation_and_leak_audit",
        "git_sha": git_sha(),
        "checkpoint_hashes": ckpt_hashes,
        "wall_clock_sec": round(time.time() - t0, 2),
        "config": cfg,
        "goal1": goal1_agg,
        "e3_C_hist": e3_agg,
    }
    p1 = dump_result(resolve_path(args.out), payload)
    p2 = dump_result(resolve_path(args.docs_out), payload)
    print(f"[exp1] wrote {p1} and {p2} in {time.time() - t0:.1f}s")

    print("\n=== Goal1 C_hist Summary (60 eps = 3 seeds x 20) ===")
    for m, d in goal1_agg["C_hist"].items():
        print(
            f"  {m:28s} S={d['success_rate_mean']:.3f}±{d['success_rate_std']:.3f} "
            f"Stuck={d['terminal_stuck_rate_mean']:.3f} "
            f"Osc={d['timeout_oscillating_rate_mean']:.3f} "
            f"Drift={d['timeout_drifting_rate_mean']:.3f} "
            f"DepViol={d['deploy_margin_violation_rate_mean']:.3f} "
            f"Cost={d['mean_episode_cost_mean']:.1f} "
            f"Len={d['mean_length_mean']:.1f} "
            f"Orc={d['mean_oracle_actions_mean']:.1f}"
        )

    print("\n=== E3 C_hist Summary (60 eps = 3 seeds x 20) ===")
    for lay in LAYOUT_KINDS:
        print(f"  Layout: {lay}")
        for m, d in e3_agg[lay].items():
            print(
                f"    {m:16s} S={d['success_rate_mean']:.3f} (0-viol={d['success_zero_deploy_viol_rate_mean']:.3f}) "
                f"Stuck={d['terminal_stuck_rate_mean']:.3f} "
                f"Osc={d['timeout_oscillating_rate_mean']:.3f} "
                f"DepViol={d['deploy_margin_violation_rate_mean']:.3f} "
                f"MinClr={d['mean_min_clearance_mean']:+.3f} "
                f"Orc={d['mean_oracle_actions_mean']:.1f} "
                f"Ovr={d['layout_override_rate_mean']:.2f}"
            )


if __name__ == "__main__":
    main()
