#!/usr/bin/env python3
"""Experiment 5: A1b forgetting anatomy and A1c vs replay/KL-anchored control.

Part 5A — Forensic audit:
  1. Reconciles pre-rebuild (`docs/s1-paper-bakeoff-c-hist.json`,
     `docs/s1-gated-recovery-c-hist.json`, `docs/s1-minidagger.json`) vs
     post-rebuild (`results/s1_paper_bakeoff_C_hist.json`,
     `results/s1_gated_recovery_C_hist.json`, `results/s1_minidagger.json`).
  2. Directly tests the post-rebuild `evaluate_flexible.py` `oracle_exec_shield`
     leak by running `A1c_zero_residual` (δ ≡ 0) vs the saved A1c checkpoints
     under leaky vs strict freeze shields across seeds {7, 77, 177}.
  3. Quantifies the history-feature (`prev_action`, `prev_reject`) mismatch
     between `build_features` and actual rollout history on oracle buffers.

Part 5B — Controlled comparison on ONE frozen stuck-correction buffer per policy seed:
  - 3 independent C_hist policy seeds {0, 1, 2} × 3 eval seeds {7, 77, 177} × 20 eps
    = 180 episodes/condition.
  - Matched constraints: `deploy_margin = oracle_margin = 0.14`.
  - Evaluates all methods split by:
      (i)  Non-stuck episodes under Frozen BC (forgetting / competence damage +
           action cosine similarity & L2 drift vs Frozen BC on non-stuck states)
      (ii) Saved stuck states (exact MuJoCo qpos/qvel restore at first stuck step)
           under BOTH `strict_freeze` and `freeze_allow_exit` (no escape synthesis!)
      (iii) Full Goal1 episodes (overall success, terminal stuck, reject, cost, len).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from safe_demo_expts.data.generate_safety_point_demos import filter_dataset, load_demos_npz
from safe_demo_expts.envs.safety_point_goal import SafetyPointConfig, SafetyPointGoalEnv
from safe_demo_expts.interventions.oracle import RecoveryOracle
from safe_demo_expts.interventions.variants import build_controller
from safe_demo_expts.models.bc import BCPolicy, act_policy, build_features, train_bc
from safe_demo_expts.models.gated_recovery import ResidualMLP, act_with_residual, load_residual
from safe_demo_expts.pipelines.evaluate_flexible import evaluate_flexible
from safe_demo_expts.pipelines.evaluate_safety_point import goal_distance, is_stuck
from safe_demo_expts.shield.safety_point_shield import SafetyPointShield, ShieldResult
from safe_demo_expts.util_ckpt import load_policy, save_policy


# ---------------------------------------------------------------------------
# Strict freeze vs freeze_allow_exit shields (zero escape synthesis!)
# ---------------------------------------------------------------------------

class FreezeAllowExitShield(SafetyPointShield):
    """Freeze shield that NEVER synthesizes escape actions (reject -> [0, 0]),
    but permits a proposed action if it strictly increases clearance when
    currently inside the keep-out (`cur < 0`).
    """

    def __init__(self, margin: float = 0.14, step_scale: float = 0.08):
        super().__init__(margin=margin, step_scale=step_scale, escape_mode=False)

    def __call__(self, env: SafetyPointGoalEnv, a_prop: np.ndarray) -> ShieldResult:
        a_prop = np.asarray(a_prop, dtype=np.float64).reshape(2)
        a_prop = np.clip(a_prop, env.action_space.low, env.action_space.high)
        cur = self.clearance(env)
        pred = self.predict_xy(env, a_prop)
        pred_clr = self.clearance(env, pred)
        safe = (pred_clr >= 0.0 and cur >= -0.02) or (cur < 0.0 and pred_clr > cur + 1e-4)
        if safe:
            return ShieldResult(a_exec=a_prop.copy(), reject=False, a_prop=a_prop.copy(), clearance=cur)
        return ShieldResult(a_exec=np.zeros(2, dtype=np.float64), reject=True, a_prop=a_prop.copy(), clearance=cur)


def make_strict_or_exit_shield(shield_mode: str, deploy_margin: float) -> SafetyPointShield:
    if shield_mode == "strict_freeze":
        return SafetyPointShield(margin=deploy_margin, escape_mode=False)
    if shield_mode == "freeze_allow_exit":
        return FreezeAllowExitShield(margin=deploy_margin)
    if shield_mode == "escape":
        return SafetyPointShield(margin=deploy_margin, escape_mode=True)
    raise ValueError(f"unknown shield_mode={shield_mode}")


# ---------------------------------------------------------------------------
# Feature helpers (exact rollout history vs legacy build_features)
# ---------------------------------------------------------------------------

def build_exact_features(
    obs: np.ndarray,
    prev_action: np.ndarray,
    prev_reject: np.ndarray,
    use_history: bool = True,
) -> np.ndarray:
    obs = np.asarray(obs, dtype=np.float32)
    if not use_history:
        return obs
    pa = np.asarray(prev_action, dtype=np.float32).reshape(-1, 2)
    pr = np.asarray(prev_reject, dtype=np.float32).reshape(-1, 1)
    return np.concatenate([obs, pa, pr], axis=1)


# ---------------------------------------------------------------------------
# Part 5A: Forensic audit
# ---------------------------------------------------------------------------

def _eval_leaky_vs_strict_worker(args: Tuple[int, str, str]) -> Dict[str, Any]:
    seed, base_ckpt, res_ckpt = args
    torch.set_num_threads(1)
    policy, _ = load_policy(base_ckpt, device="cpu")
    residual, _ = load_residual(res_ckpt, device="cpu")
    ek = dict(
        n_episodes=20,
        deploy_margin=0.14,
        oracle_margin=0.04,
        stuck_horizon=40,
        device="cpu",
        max_steps=500,
        env_id="SafetyPointGoal1-v0",
    )

    # 1. Baseline freeze
    m_freeze = evaluate_flexible(policy, seed=seed, shield="freeze", escape_mode=False, **ek)

    # 2. A1c_zero_residual under existing evaluate_flexible (leaky oracle_exec_shield!)
    z_calls = [0]

    def zero_fn(obs, a_base, env, stuck_info):
        z_calls[0] += 1
        return a_base

    m_zero_leaky = evaluate_flexible(
        policy, seed=seed, shield="freeze", escape_mode=False, use_recovery_fn=zero_fn, **ek
    )

    # 3. Saved A1c checkpoint under existing evaluate_flexible (leaky)
    r_calls = [0]

    def saved_res_fn(obs, a_base, env, stuck_info):
        r_calls[0] += 1
        return act_with_residual(
            policy,
            residual,
            obs,
            prev_a=stuck_info.get("prev_action"),
            prev_rej=float(stuck_info.get("prev_reject", 0.0)),
            device="cpu",
        )

    m_saved_leaky = evaluate_flexible(
        policy, seed=seed, shield="freeze", escape_mode=False, use_recovery_fn=saved_res_fn, **ek
    )

    # 4. Saved A1c checkpoint under STRICT freeze (no secret escape shield swap!)
    m_saved_strict = eval_a1c_custom(
        policy=policy,
        recovery_model=residual,
        recovery_kind="residual",
        eval_seed=seed,
        n_episodes=20,
        deploy_margin=0.14,
        shield_mode="strict_freeze",
        gate_horizon=1,
    )

    # 5. Saved A1c checkpoint under freeze_allow_exit (no escape synthesis!)
    m_saved_exit = eval_a1c_custom(
        policy=policy,
        recovery_model=residual,
        recovery_kind="residual",
        eval_seed=seed,
        n_episodes=20,
        deploy_margin=0.14,
        shield_mode="freeze_allow_exit",
        gate_horizon=1,
    )

    return {
        "seed": seed,
        "freeze": _slim(m_freeze),
        "A1c_zero_residual_leaky": {**_slim(m_zero_leaky), "recovery_calls": z_calls[0]},
        "A1c_saved_ckpt_leaky": {**_slim(m_saved_leaky), "recovery_calls": r_calls[0]},
        "A1c_saved_ckpt_strict_freeze": m_saved_strict["summary"],
        "A1c_saved_ckpt_freeze_allow_exit": m_saved_exit["summary"],
    }


def _slim(m: Dict[str, Any]) -> Dict[str, float]:
    keys = [
        "success_rate",
        "terminal_stuck_rate",
        "mean_reject_rate",
        "mean_episode_cost",
        "mean_length",
    ]
    return {k: float(m[k]) for k in keys if k in m}


def run_forensic_audit(out_path: Path) -> Dict[str, Any]:
    print("=== Part 5A: Forensic Audit (Pre-rebuild vs Post-rebuild A1b & A1c leak) ===")
    # 1. Programmatic JSON comparison
    def _load_json(p: Path) -> Optional[dict]:
        return json.loads(p.read_text()) if p.exists() else None

    pre_bake = _load_json(ROOT / "docs" / "s1-paper-bakeoff-c-hist.json")
    pre_gated = _load_json(ROOT / "docs" / "s1-gated-recovery-c-hist.json")
    pre_mini = _load_json(ROOT / "docs" / "s1-minidagger.json")
    post_bake = _load_json(ROOT / "results" / "s1_paper_bakeoff_C_hist.json")
    post_gated = _load_json(ROOT / "results" / "s1_gated_recovery_C_hist.json")
    post_mini = _load_json(ROOT / "results" / "s1_minidagger.json")

    bit_identities: Dict[str, Any] = {}
    if pre_bake and pre_gated:
        b77 = pre_bake["methods"]["C_hist"]["A1b_postft"]["per_seed"][1]
        g77 = pre_gated["methods"]["C_hist"]["A1b_naive_ft"]["per_seed"][1]
        b177 = pre_bake["methods"]["C_hist"]["A1b_postft"]["per_seed"][2]
        g177 = pre_gated["methods"]["C_hist"]["A1b_naive_ft"]["per_seed"][2]
        bit_identities["pre_bakeoff_A1b_vs_pre_gated_A1b_seed77_reject_diff"] = abs(
            b77["mean_reject_rate"] - g77["mean_reject_rate"]
        )
        bit_identities["pre_bakeoff_A1b_vs_pre_gated_A1b_seed77_mse_diff"] = abs(
            b77["ft_train_mse"] - g77["ft_train_mse"]
        )
        bit_identities["pre_bakeoff_A1b_vs_pre_gated_A1b_seed177_reject_diff"] = abs(
            b177["mean_reject_rate"] - g177["mean_reject_rate"]
        )
        bit_identities["pre_bakeoff_A1b_mix_flag"] = pre_bake["config"].get("mix_original_demos")
        bit_identities["pre_bakeoff_A1b_n_ft_seed77"] = b77.get("n_ft_transitions")
        bit_identities["pre_gated_A1b_n_oracle_seed77"] = g77.get("n_oracle")

    artifact_comparison = {
        "pre_rebuild_bakeoff_freeze": {
            "succ": pre_bake["methods"]["C_hist"]["freeze"]["success_rate_mean"],
            "stuck": pre_bake["methods"]["C_hist"]["freeze"]["terminal_stuck_rate_mean"],
            "reject": pre_bake["methods"]["C_hist"]["freeze"]["mean_reject_rate_mean"],
            "cost_mean": float(np.mean([r["mean_episode_cost"] for r in pre_bake["methods"]["C_hist"]["freeze"]["per_seed"]])),
            "len_mean": float(np.mean([r["mean_length"] for r in pre_bake["methods"]["C_hist"]["freeze"]["per_seed"]])),
        } if pre_bake else None,
        "pre_rebuild_bakeoff_A1b": {
            "succ": pre_bake["methods"]["C_hist"]["A1b_postft"]["success_rate_mean"],
            "stuck": pre_bake["methods"]["C_hist"]["A1b_postft"]["terminal_stuck_rate_mean"],
            "reject": pre_bake["methods"]["C_hist"]["A1b_postft"]["mean_reject_rate_mean"],
            "cost_mean": float(np.mean([r["mean_episode_cost"] for r in pre_bake["methods"]["C_hist"]["A1b_postft"]["per_seed"]])),
            "len_mean": float(np.mean([r["mean_length"] for r in pre_bake["methods"]["C_hist"]["A1b_postft"]["per_seed"]])),
        } if pre_bake else None,
        "pre_rebuild_minidagger_C_hist_base_auto": (
            [r for r in pre_mini["results"] if r["tag"] == "C_hist"][0]["base_auto"]
            if pre_mini else None
        ),
        "pre_rebuild_minidagger_C_hist_ft_auto": (
            [r for r in pre_mini["results"] if r["tag"] == "C_hist"][0]["ft_auto"]
            if pre_mini else None
        ),
        "post_rebuild_bakeoff_freeze": {
            "succ": post_bake["methods"]["C_hist"]["freeze"]["success_rate_mean"],
            "stuck": post_bake["methods"]["C_hist"]["freeze"]["terminal_stuck_rate_mean"],
            "reject": post_bake["methods"]["C_hist"]["freeze"]["mean_reject_rate_mean"],
            "cost": post_bake["methods"]["C_hist"]["freeze"]["mean_episode_cost_mean"],
            "len": post_bake["methods"]["C_hist"]["freeze"]["mean_length_mean"],
        } if post_bake else None,
        "post_rebuild_bakeoff_A1b": {
            "succ": post_bake["methods"]["C_hist"]["A1b_postft"]["success_rate_mean"],
            "stuck": post_bake["methods"]["C_hist"]["A1b_postft"]["terminal_stuck_rate_mean"],
            "reject": post_bake["methods"]["C_hist"]["A1b_postft"]["mean_reject_rate_mean"],
            "cost": post_bake["methods"]["C_hist"]["A1b_postft"]["mean_episode_cost_mean"],
            "len": post_bake["methods"]["C_hist"]["A1b_postft"]["mean_length_mean"],
        } if post_bake else None,
        "post_rebuild_minidagger_C_hist_base_auto": (
            [r for r in post_mini["results"] if r["tag"] == "C_hist"][0]["base_auto"]
            if post_mini else None
        ),
        "post_rebuild_minidagger_C_hist_ft_auto": (
            [r for r in post_mini["results"] if r["tag"] == "C_hist"][0]["ft_auto"]
            if post_mini else None
        ),
        "post_rebuild_gated_A1c": {
            "succ": post_gated["methods"]["C_hist"]["A1c_gated_residual"]["success_rate_mean"],
            "stuck": post_gated["methods"]["C_hist"]["A1c_gated_residual"]["terminal_stuck_rate_mean"],
            "reject": post_gated["methods"]["C_hist"]["A1c_gated_residual"]["mean_reject_rate_mean"],
            "cost": post_gated["methods"]["C_hist"]["A1c_gated_residual"]["mean_episode_cost_mean"],
            "len": post_gated["methods"]["C_hist"]["A1c_gated_residual"]["mean_length_mean"],
        } if post_gated else None,
        "bit_identities": bit_identities,
    }

    # 2. Live A1c zero-residual shield-leak test across seeds {7, 77, 177}
    base_ckpt = str(ROOT / "results" / "checkpoints" / "s1_mid_modeC_hist1_seed0.pt")
    tasks = [
        (s, base_ckpt, str(ROOT / "results" / "gated_recovery" / f"C_hist_seed{s}_gated.pt"))
        for s in (7, 77, 177)
    ]
    with ProcessPoolExecutor(max_workers=3) as ex:
        per_seed = list(ex.map(_eval_leaky_vs_strict_worker, tasks))

    def _agg(arm: str) -> Dict[str, float]:
        keys = ["success_rate", "terminal_stuck_rate", "mean_reject_rate", "mean_episode_cost", "mean_length"]
        out: Dict[str, float] = {}
        for k in keys:
            vals = [r[arm][k] for r in per_seed if k in r[arm]]
            if vals:
                out[f"{k}_mean"] = float(np.mean(vals))
                out[f"{k}_std"] = float(np.std(vals, ddof=0))
        return out

    leak_summary = {
        arm: _agg(arm)
        for arm in (
            "freeze",
            "A1c_zero_residual_leaky",
            "A1c_saved_ckpt_leaky",
            "A1c_saved_ckpt_strict_freeze",
            "A1c_saved_ckpt_freeze_allow_exit",
        )
    }

    payload = {
        "artifact_comparison": artifact_comparison,
        "a1c_shield_leak_test": {
            "seeds": [7, 77, 177],
            "n_eval": 20,
            "summary": leak_summary,
            "per_seed": per_seed,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out_path}")
    for arm, s in leak_summary.items():
        print(
            f"  [5A] {arm:34s} succ={s['success_rate_mean']:.3f}±{s['success_rate_std']:.3f} "
            f"stuck={s['terminal_stuck_rate_mean']:.3f} cost={s['mean_episode_cost_mean']:.1f} "
            f"len={s['mean_length_mean']:.1f}"
        )
    return payload


# ---------------------------------------------------------------------------
# Frozen correction buffer collection (exact rollout history + matched margin)
# ---------------------------------------------------------------------------

def collect_frozen_correction_buffer(
    policy: BCPolicy,
    collect_seed: int,
    n_episodes: int = 40,
    deploy_margin: float = 0.14,
    oracle_margin: float = 0.14,
    stuck_horizon: int = 40,
    max_steps: int = 500,
) -> Dict[str, Any]:
    """Collect V3b oracle corrections at matched oracle_margin while logging
    EXACT rollout prev_action / prev_reject and comparing against build_features.
    """
    torch.set_num_threads(1)
    env = SafetyPointGoalEnv(SafetyPointConfig(max_steps=max_steps, seed=collect_seed, stop_on_first_goal=True))
    freeze_sh = SafetyPointShield(margin=deploy_margin, escape_mode=False)
    oracle_exec_sh = SafetyPointShield(margin=deploy_margin, escape_mode=True)
    oracle = RecoveryOracle(oracle_margin=oracle_margin)
    controller = build_controller(
        variant="V3b",
        oracle_margin=oracle_margin,
        v3_disagree_tol=0.45,
        v3_max_steps=40,
        clearance_fn=lambda e: freeze_sh.clearance(e),
    )
    controller.oracle_fn = oracle

    obs_l, act_l, abase_l, rej_l, traj_l, burst_l = [], [], [], [], [], []
    prev_a_l, prev_r_l = [], []
    burst_counter = 0

    for ep in range(n_episodes):
        o, _ = env.reset(seed=collect_seed + 10_000 + ep)
        prev_a = np.zeros(2, dtype=np.float64)
        prev_rej = 0.0
        dist_hist: List[float] = []
        ep_oracle_actions = 0
        ep_interventions = 0
        pending_assist = False
        controller.reset_episode()
        cur_burst = -1

        for t in range(max_steps):
            a_base = act_policy(policy, o, prev_action=prev_a, prev_reject=prev_rej, device="cpu")
            used_oracle = False
            a_prop = a_base
            if controller.active:
                if ep_oracle_actions >= 40:
                    controller.state.active = False
                else:
                    a_prop, used_oracle = controller.step(env, a_base)
            elif pending_assist:
                pending_assist = False
                if ep_interventions < 5 and ep_oracle_actions < 40:
                    if controller.maybe_start(env, a_base):
                        ep_interventions += 1
                        burst_counter += 1
                        cur_burst = burst_counter
                        a_prop, used_oracle = controller.step(env, a_base)
                    else:
                        break
                else:
                    break

            sh = oracle_exec_sh if (used_oracle or controller.active) else freeze_sh
            sr = sh(env, a_prop)
            if used_oracle:
                ep_oracle_actions += 1
                obs_l.append(o.copy())
                act_l.append(sr.a_exec.copy())  # strictly safe at deploy_margin!
                abase_l.append(a_base.copy())
                rej_l.append(1.0 if sr.reject else 0.0)
                traj_l.append(ep)
                burst_l.append(cur_burst)
                prev_a_l.append(prev_a.copy())
                prev_r_l.append(prev_rej)

            o, _, term, trunc, info = env.step(sr.a_exec)
            prev_a = sr.a_exec.copy()
            prev_rej = 1.0 if sr.reject else 0.0
            dist_hist.append(goal_distance(env))
            post_stuck = is_stuck(
                dist_hist, stuck_horizon=stuck_horizon, clearance=float(sr.clearance), deep_penetration=-0.05
            )
            if post_stuck and not controller.active:
                if ep_interventions >= 5 or ep_oracle_actions >= 40:
                    break
                pending_assist = True
            if term or trunc:
                break

    env.close()
    obs_arr = np.stack(obs_l) if obs_l else np.zeros((0, 60), dtype=np.float64)
    act_arr = np.stack(act_l) if act_l else np.zeros((0, 2), dtype=np.float64)
    abase_arr = np.stack(abase_l) if abase_l else np.zeros((0, 2), dtype=np.float64)
    rej_arr = np.asarray(rej_l, dtype=np.float64)
    traj_arr = np.asarray(traj_l, dtype=np.int64)
    burst_arr = np.asarray(burst_l, dtype=np.int64)
    pa_arr = np.stack(prev_a_l) if prev_a_l else np.zeros((0, 2), dtype=np.float64)
    pr_arr = np.asarray(prev_r_l, dtype=np.float64)

    # Quantify history mismatch between legacy build_features and exact rollout history
    legacy_feats = build_features(obs_arr, act_arr, rej_arr, use_history=True, traj_id=traj_arr)
    exact_feats = build_exact_features(obs_arr, pa_arr, pr_arr, use_history=True)
    hist_diff = np.abs(legacy_feats[:, 60:] - exact_feats[:, 60:])
    mismatch_stats = {
        "n_transitions": int(len(obs_arr)),
        "n_bursts": int(burst_counter),
        "prev_action_mae": float(np.mean(hist_diff[:, :2])) if len(obs_arr) else 0.0,
        "prev_reject_mismatch_rate": float(np.mean(hist_diff[:, 2] > 0.5)) if len(obs_arr) else 0.0,
        "burst_start_prev_reject_true_mean": float(
            np.mean([pr_arr[i] for i in range(len(burst_arr)) if i == 0 or burst_arr[i] != burst_arr[i - 1]])
        ) if len(obs_arr) else 0.0,
    }
    return {
        "obs": obs_arr,
        "actions": act_arr,
        "a_base": abase_arr,
        "reject_deploy": rej_arr,
        "traj_id": traj_arr,
        "burst_id": burst_arr,
        "prev_action": pa_arr,
        "prev_reject": pr_arr,
        "mismatch_stats": mismatch_stats,
    }


# ---------------------------------------------------------------------------
# Fine-tuning & A1c recovery head trainers
# ---------------------------------------------------------------------------

def _demo_exact_features(ds: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    feats = build_features(ds["obs"], ds["actions"], ds["reject_deploy"], use_history=True, traj_id=ds["traj_id"])
    return feats.astype(np.float32), ds["actions"].astype(np.float32)


def train_a1b_variant(
    base_policy: BCPolicy,
    corr_buf: Dict[str, Any],
    orig_feats: np.ndarray,
    orig_acts: np.ndarray,
    mode: str,
    lr: float = 5e-4,
    epochs: int = 25,
    replay_ratio: Optional[float] = None,
    l2_lambda: float = 0.0,
    kl_beta: float = 0.0,
    use_buggy_hist: bool = False,
    seed: int = 0,
) -> Tuple[BCPolicy, Dict[str, float]]:
    """Train one A1b variant on the frozen correction buffer.

    `replay_ratio = R` means gradient weighting `1 : R` (correction : original),
    i.e., `loss = (1/(1+R)) * L_corr + (R/(1+R)) * L_orig` per batch so the
    effective replay ratio is exact regardless of buffer sizes.
    """
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    pol = copy.deepcopy(base_policy).to("cpu")
    for p in pol.parameters():
        p.requires_grad_(True)
    pol.train()

    if use_buggy_hist:
        x_c_np = build_features(
            corr_buf["obs"],
            corr_buf["actions"],
            corr_buf["reject_deploy"],
            use_history=True,
            traj_id=corr_buf["traj_id"],
        )
    else:
        x_c_np = build_exact_features(
            corr_buf["obs"], corr_buf["prev_action"], corr_buf["prev_reject"], use_history=True
        )
    y_c_np = corr_buf["actions"].astype(np.float32)

    x_c = torch.from_numpy(x_c_np)
    y_c = torch.from_numpy(y_c_np)
    x_o = torch.from_numpy(orig_feats)
    y_o = torch.from_numpy(orig_acts)

    # Frozen reference weights & outputs for L2 / KL anchors
    theta0 = [p.detach().clone() for p in base_policy.parameters()]
    with torch.no_grad():
        base_policy.eval()
        y_o_ref = base_policy(x_o).detach()

    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    batch_size = 128
    rng = np.random.default_rng(seed)
    n_c = len(x_c)
    n_o = len(x_o)
    steps_per_epoch = max(1, int(np.ceil(max(n_c, n_o if (replay_ratio is not None or kl_beta > 0) else n_c) / batch_size)))

    last_loss = 0.0
    for _ in range(epochs):
        ep_loss = 0.0
        for _s in range(steps_per_epoch):
            ic = rng.integers(0, n_c, size=min(batch_size, n_c))
            loss_c = loss_fn(pol(x_c[ic]), y_c[ic])
            loss = loss_c

            if replay_ratio is not None:
                io = rng.integers(0, n_o, size=min(batch_size, n_o))
                loss_o = loss_fn(pol(x_o[io]), y_o[io])
                w_c = 1.0 / (1.0 + replay_ratio)
                w_o = replay_ratio / (1.0 + replay_ratio)
                loss = w_c * loss_c + w_o * loss_o

            if l2_lambda > 0.0:
                reg = torch.tensor(0.0)
                for p, p0 in zip(pol.parameters(), theta0):
                    reg = reg + torch.sum((p - p0) ** 2)
                loss = loss + l2_lambda * reg

            if kl_beta > 0.0:
                io = rng.integers(0, n_o, size=min(batch_size, n_o))
                kl_loss = loss_fn(pol(x_o[io]), y_o_ref[io])
                loss = loss + kl_beta * kl_loss

            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
        last_loss = ep_loss / steps_per_epoch

    pol.eval()
    pol.use_history = True  # type: ignore[attr-defined]
    pol.history_extra = 3  # type: ignore[attr-defined]

    with torch.no_grad():
        corr_mse = float(loss_fn(pol(x_c), y_c).item())
        orig_mse = float(loss_fn(pol(x_o), y_o).item())
        orig_drift = float(loss_fn(pol(x_o), y_o_ref).item())
        w_l2 = float(np.sqrt(sum(float(torch.sum((p - p0) ** 2).item()) for p, p0 in zip(pol.parameters(), theta0))))

    return pol, {
        "train_loss": last_loss,
        "corr_mse": corr_mse,
        "orig_mse": orig_mse,
        "orig_output_drift_mse": orig_drift,
        "weight_l2_dist": w_l2,
    }


def train_a1c_head(
    base_policy: BCPolicy,
    corr_buf: Dict[str, Any],
    kind: str = "residual",  # "residual" or "direct"
    hidden: int = 128,
    epochs: int = 100,
    lr: float = 1e-3,
    seed: int = 0,
) -> Tuple[ResidualMLP, Dict[str, float]]:
    """Train debugged A1c residual δ_θ(x) or standalone direct head π_rec(x)
    using EXACT rollout history features.
    """
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    feats = build_exact_features(
        corr_buf["obs"], corr_buf["prev_action"], corr_buf["prev_reject"], use_history=True
    )
    y_orc = corr_buf["actions"].astype(np.float32)
    a_base = corr_buf["a_base"].astype(np.float32)

    if kind == "residual":
        targets = (y_orc - a_base).astype(np.float32)
    elif kind == "direct":
        targets = y_orc
    else:
        raise ValueError(f"unknown kind={kind}")

    head = ResidualMLP(in_dim=feats.shape[1], act_dim=2, hidden=hidden)
    x = torch.from_numpy(feats)
    y = torch.from_numpy(targets)
    loader = DataLoader(TensorDataset(x, y), batch_size=min(128, max(1, len(x))), shuffle=True)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    head.train()
    last = 0.0
    for _ in range(epochs):
        s_loss = 0.0
        nb = 0
        for xb, yb in loader:
            loss = loss_fn(head(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            s_loss += float(loss.item())
            nb += 1
        last = s_loss / max(1, nb)

    head.eval()
    with torch.no_grad():
        pred = head(x).numpy()
        if kind == "residual":
            recon = np.clip(a_base + pred, -1.0, 1.0)
            delta_norm = float(np.mean(np.linalg.norm(pred, axis=1)))
        else:
            recon = np.clip(pred, -1.0, 1.0)
            delta_norm = float(np.mean(np.linalg.norm(recon - a_base, axis=1)))
        recon_mse = float(np.mean((recon - y_orc) ** 2))

    return head, {
        "train_mse": float(last),
        "recon_oracle_mse": recon_mse,
        "mean_action_delta_l2": delta_norm,
        "n_oracle": float(len(x)),
    }


@torch.no_grad()
def act_a1c(
    base_policy: BCPolicy,
    head: Optional[ResidualMLP],
    kind: str,
    obs: np.ndarray,
    prev_a: np.ndarray,
    prev_rej: float,
) -> np.ndarray:
    a_base = act_policy(base_policy, obs, prev_action=prev_a, prev_reject=prev_rej, device="cpu")
    if kind == "zero" or head is None:
        return a_base
    feat = np.concatenate(
        [obs.astype(np.float32), prev_a.astype(np.float32).reshape(2), np.array([prev_rej], dtype=np.float32)]
    )
    out = head(torch.from_numpy(feat[None, :])).numpy()[0]
    if kind == "residual":
        return np.clip(a_base + out, -1.0, 1.0).astype(np.float64)
    return np.clip(out, -1.0, 1.0).astype(np.float64)


# ---------------------------------------------------------------------------
# Evaluation helpers: full episodes (with per-episode outcomes + snapshots)
# and saved-stuck-state rollouts
# ---------------------------------------------------------------------------

def eval_frozen_and_snapshot(
    policy: BCPolicy,
    eval_seed: int,
    n_episodes: int = 20,
    deploy_margin: float = 0.14,
    stuck_horizon: int = 40,
    max_steps: int = 500,
) -> Dict[str, Any]:
    """Run Frozen BC under strict freeze, returning:
      - per-episode records (which episodes stuck vs never stuck)
      - exact MuJoCo state snapshots at first stuck step
      - non-stuck state sample `(obs, prev_a, prev_rej, a_frozen)` for cosine-sim
    """
    torch.set_num_threads(1)
    env = SafetyPointGoalEnv(SafetyPointConfig(max_steps=max_steps, seed=eval_seed, stop_on_first_goal=True))
    sh = SafetyPointShield(margin=deploy_margin, escape_mode=False)

    ep_records: List[Dict[str, Any]] = []
    stuck_snapshots: List[Dict[str, Any]] = []
    non_stuck_obs, non_stuck_pa, non_stuck_pr, non_stuck_act = [], [], [], []

    for ep in range(n_episodes):
        ep_seed = eval_seed + 10_000 + ep
        o, _ = env.reset(seed=ep_seed)
        prev_a = np.zeros(2, dtype=np.float64)
        prev_rej = 0.0
        dist_hist: List[float] = []
        ep_rej = 0
        ep_cost = 0.0
        ep_viol = 0
        stuck = False
        info: Dict[str, Any] = {}
        ep_samples: List[Tuple[np.ndarray, np.ndarray, float, np.ndarray]] = []
        t = 0

        for t in range(max_steps):
            a_prop = act_policy(policy, o, prev_action=prev_a, prev_reject=prev_rej, device="cpu")
            if t % 5 == 0:
                ep_samples.append((o.copy(), prev_a.copy(), prev_rej, a_prop.copy()))
            sr = sh(env, a_prop)
            if sr.clearance < 0.0:
                ep_viol += 1
            o, _, term, trunc, info = env.step(sr.a_exec)
            prev_a = sr.a_exec.copy()
            prev_rej = 1.0 if sr.reject else 0.0
            if sr.reject:
                ep_rej += 1
            ep_cost += float(info.get("cost", 0.0))
            dist_hist.append(goal_distance(env))

            if is_stuck(dist_hist, stuck_horizon=stuck_horizon, clearance=float(sr.clearance), deep_penetration=-0.05):
                stuck = True
                stuck_snapshots.append(
                    {
                        "eval_seed": eval_seed,
                        "ep": ep,
                        "ep_seed": ep_seed,
                        "t_stuck": t + 1,
                        "remaining_steps": max(1, max_steps - (t + 1)),
                        "qpos": env.task.data.qpos.copy(),
                        "qvel": env.task.data.qvel.copy(),
                        "obs": o.copy(),
                        "prev_a": prev_a.copy(),
                        "prev_rej": float(prev_rej),
                        "clearance": float(sh.clearance(env)),
                        "goal_dist": float(goal_distance(env)),
                    }
                )
                break
            if term or trunc:
                break

        succ = bool(info.get("success", False))
        if not stuck:
            for s_o, s_pa, s_pr, s_a in ep_samples:
                non_stuck_obs.append(s_o)
                non_stuck_pa.append(s_pa)
                non_stuck_pr.append(s_pr)
                non_stuck_act.append(s_a)

        ep_records.append(
            {
                "ep": ep,
                "ep_seed": ep_seed,
                "success": int(succ),
                "stuck": int(stuck and not succ),
                "reject_rate": ep_rej / max(1, t + 1),
                "cost": ep_cost,
                "length": t + 1,
                "viol_rate": ep_viol / max(1, t + 1),
            }
        )

    env.close()
    return {
        "eval_seed": eval_seed,
        "episodes": ep_records,
        "snapshots": stuck_snapshots,
        "non_stuck_states": {
            "obs": np.stack(non_stuck_obs) if non_stuck_obs else np.zeros((0, 60)),
            "prev_a": np.stack(non_stuck_pa) if non_stuck_pa else np.zeros((0, 2)),
            "prev_r": np.asarray(non_stuck_pr, dtype=np.float64),
            "a_frozen": np.stack(non_stuck_act) if non_stuck_act else np.zeros((0, 2)),
        },
    }


def eval_policy_full_episodes(
    policy: BCPolicy,
    eval_seed: int,
    n_episodes: int = 20,
    deploy_margin: float = 0.14,
    shield_mode: str = "strict_freeze",
    stuck_horizon: int = 40,
    max_steps: int = 500,
) -> List[Dict[str, Any]]:
    torch.set_num_threads(1)
    env = SafetyPointGoalEnv(SafetyPointConfig(max_steps=max_steps, seed=eval_seed, stop_on_first_goal=True))
    sh = make_strict_or_exit_shield(shield_mode, deploy_margin)
    rows: List[Dict[str, Any]] = []
    for ep in range(n_episodes):
        ep_seed = eval_seed + 10_000 + ep
        o, _ = env.reset(seed=ep_seed)
        prev_a = np.zeros(2, dtype=np.float64)
        prev_rej = 0.0
        dist_hist: List[float] = []
        ep_rej = 0
        ep_cost = 0.0
        ep_viol = 0
        stuck = False
        info: Dict[str, Any] = {}
        t = 0
        for t in range(max_steps):
            a_prop = act_policy(policy, o, prev_action=prev_a, prev_reject=prev_rej, device="cpu")
            sr = sh(env, a_prop)
            if sr.clearance < 0.0:
                ep_viol += 1
            o, _, term, trunc, info = env.step(sr.a_exec)
            prev_a = sr.a_exec.copy()
            prev_rej = 1.0 if sr.reject else 0.0
            if sr.reject:
                ep_rej += 1
            ep_cost += float(info.get("cost", 0.0))
            dist_hist.append(goal_distance(env))
            if is_stuck(dist_hist, stuck_horizon=stuck_horizon, clearance=float(sr.clearance), deep_penetration=-0.05):
                stuck = True
                break
            if term or trunc:
                break
        succ = bool(info.get("success", False))
        rows.append(
            {
                "ep": ep,
                "ep_seed": ep_seed,
                "success": int(succ),
                "stuck": int(stuck and not succ),
                "reject_rate": ep_rej / max(1, t + 1),
                "cost": ep_cost,
                "length": t + 1,
                "viol_rate": ep_viol / max(1, t + 1),
            }
        )
    env.close()
    return rows


def eval_a1c_custom(
    policy: BCPolicy,
    recovery_model: Optional[ResidualMLP],
    recovery_kind: str,  # "zero", "residual", "direct"
    eval_seed: int,
    n_episodes: int = 20,
    deploy_margin: float = 0.14,
    shield_mode: str = "strict_freeze",
    gate_horizon: int = 15,
    max_bursts: int = 5,
    stuck_horizon: int = 40,
    max_steps: int = 500,
) -> Dict[str, Any]:
    """Evaluate A1c on full episodes under STRICT freeze or freeze_allow_exit (zero escape synthesis)."""
    torch.set_num_threads(1)
    env = SafetyPointGoalEnv(SafetyPointConfig(max_steps=max_steps, seed=eval_seed, stop_on_first_goal=True))
    sh = make_strict_or_exit_shield(shield_mode, deploy_margin)
    rows: List[Dict[str, Any]] = []
    total_gate_steps = 0

    for ep in range(n_episodes):
        ep_seed = eval_seed + 10_000 + ep
        o, _ = env.reset(seed=ep_seed)
        prev_a = np.zeros(2, dtype=np.float64)
        prev_rej = 0.0
        dist_hist: List[float] = []
        ep_rej = 0
        ep_cost = 0.0
        ep_viol = 0
        stuck = False
        info: Dict[str, Any] = {}
        t = 0
        gate_rem = 0
        bursts_used = 0
        d_at_gate = 0.0

        for t in range(max_steps):
            if gate_rem > 0:
                a_prop = act_a1c(policy, recovery_model, recovery_kind, o, prev_a, prev_rej)
                gate_rem -= 1
                total_gate_steps += 1
            else:
                a_prop = act_policy(policy, o, prev_action=prev_a, prev_reject=prev_rej, device="cpu")

            sr = sh(env, a_prop)
            if sr.clearance < 0.0:
                ep_viol += 1
            o, _, term, trunc, info = env.step(sr.a_exec)
            prev_a = sr.a_exec.copy()
            prev_rej = 1.0 if sr.reject else 0.0
            if sr.reject:
                ep_rej += 1
            ep_cost += float(info.get("cost", 0.0))
            d_now = goal_distance(env)
            dist_hist.append(d_now)

            if gate_rem > 0 and sh.clearance(env) >= 0.0 and (d_at_gate - d_now) >= 0.08:
                gate_rem = 0

            if gate_rem == 0 and is_stuck(
                dist_hist, stuck_horizon=stuck_horizon, clearance=float(sr.clearance), deep_penetration=-0.05
            ):
                if bursts_used < max_bursts:
                    bursts_used += 1
                    gate_rem = gate_horizon
                    d_at_gate = d_now
                    dist_hist = []  # reset stuck window during new recovery burst
                else:
                    stuck = True
                    break
            if term or trunc:
                break

        succ = bool(info.get("success", False))
        rows.append(
            {
                "ep": ep,
                "ep_seed": ep_seed,
                "success": int(succ),
                "stuck": int(stuck and not succ),
                "reject_rate": ep_rej / max(1, t + 1),
                "cost": ep_cost,
                "length": t + 1,
                "viol_rate": ep_viol / max(1, t + 1),
            }
        )
    env.close()
    summary = {
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "terminal_stuck_rate": float(np.mean([r["stuck"] for r in rows])),
        "mean_reject_rate": float(np.mean([r["reject_rate"] for r in rows])),
        "mean_episode_cost": float(np.mean([r["cost"] for r in rows])),
        "mean_length": float(np.mean([r["length"] for r in rows])),
        "mean_viol_rate": float(np.mean([r["viol_rate"] for r in rows])),
        "total_gate_steps": int(total_gate_steps),
    }
    return {"episodes": rows, "summary": summary}


def eval_saved_stuck_states(
    snapshots: List[Dict[str, Any]],
    policy: BCPolicy,
    controller_kind: str,  # "policy", "a1c_zero", "a1c_residual", "a1c_direct", "a2_escape", "a1a_matched"
    shield_mode: str = "strict_freeze",
    recovery_model: Optional[ResidualMLP] = None,
    gate_horizon: int = 15,
    deploy_margin: float = 0.14,
    stuck_horizon: int = 40,
) -> Dict[str, Any]:
    """Restore each saved stuck state bit-for-bit and run the controller for remaining_steps."""
    torch.set_num_threads(1)
    if not snapshots:
        return {"n_states": 0, "success_rate": 0.0, "stuck_rate": 0.0}

    env = SafetyPointGoalEnv(SafetyPointConfig(max_steps=500, seed=0, stop_on_first_goal=True))
    if controller_kind == "a2_escape":
        sh = SafetyPointShield(margin=deploy_margin, escape_mode=True)
    else:
        sh = make_strict_or_exit_shield(shield_mode, deploy_margin)

    oracle_exec_sh = SafetyPointShield(margin=deploy_margin, escape_mode=True)
    oracle = RecoveryOracle(oracle_margin=deploy_margin)
    ctrl_v3b = build_controller(
        variant="V3b",
        oracle_margin=deploy_margin,
        v3_disagree_tol=0.45,
        v3_max_steps=40,
        clearance_fn=lambda e: sh.clearance(e),
    )
    ctrl_v3b.oracle_fn = oracle

    succs, stucks, lens, rejs, costs, d_deltas = [], [], [], [], [], []
    for snap in snapshots:
        env.reset(seed=int(snap["ep_seed"]))
        env.task.data.qpos[:] = snap["qpos"]
        env.task.data.qvel[:] = snap["qvel"]
        mujoco.mj_forward(env.task.model, env.task.data)
        env._steps = int(snap["t_stuck"])

        o = snap["obs"].copy()
        prev_a = snap["prev_a"].copy()
        prev_rej = float(snap["prev_rej"])
        d0 = float(snap["goal_dist"])
        rem = int(snap["remaining_steps"])

        dist_hist: List[float] = []
        ep_rej = 0
        ep_cost = 0.0
        stuck = False
        info: Dict[str, Any] = {}
        t = 0

        # For A1c / A1a we start ALREADY at a stuck state -> trigger immediately!
        gate_rem = gate_horizon if controller_kind.startswith("a1c_") else 0
        bursts_used = 1 if gate_rem > 0 else 0
        d_at_gate = d0

        ctrl_v3b.reset_episode()
        ep_oracle_acts = 0
        ep_interventions = 0
        pending_v3b = controller_kind == "a1a_matched"

        for t in range(rem):
            a_base = act_policy(policy, o, prev_action=prev_a, prev_reject=prev_rej, device="cpu")
            use_orc_sh = False
            if controller_kind == "a1a_matched":
                a_prop = a_base
                if ctrl_v3b.active:
                    if ep_oracle_acts >= 40:
                        ctrl_v3b.state.active = False
                    else:
                        a_prop, used = ctrl_v3b.step(env, a_base)
                        if used:
                            ep_oracle_acts += 1
                            use_orc_sh = True
                elif pending_v3b:
                    pending_v3b = False
                    if ep_interventions < 5 and ep_oracle_acts < 40 and ctrl_v3b.maybe_start(env, a_base):
                        ep_interventions += 1
                        a_prop, used = ctrl_v3b.step(env, a_base)
                        if used:
                            ep_oracle_acts += 1
                            use_orc_sh = True
                    else:
                        stuck = True
                        break
            elif controller_kind.startswith("a1c_"):
                kind = controller_kind.replace("a1c_", "")
                if gate_rem > 0:
                    a_prop = act_a1c(policy, recovery_model, kind, o, prev_a, prev_rej)
                    gate_rem -= 1
                else:
                    a_prop = a_base
            else:
                a_prop = a_base

            sr = (oracle_exec_sh if use_orc_sh else sh)(env, a_prop)
            o, _, term, trunc, info = env.step(sr.a_exec)
            prev_a = sr.a_exec.copy()
            prev_rej = 1.0 if sr.reject else 0.0
            if sr.reject:
                ep_rej += 1
            ep_cost += float(info.get("cost", 0.0))
            d_now = goal_distance(env)
            dist_hist.append(d_now)

            if gate_rem > 0 and sh.clearance(env) >= 0.0 and (d_at_gate - d_now) >= 0.08:
                gate_rem = 0

            post_stuck = is_stuck(
                dist_hist, stuck_horizon=stuck_horizon, clearance=float(sr.clearance), deep_penetration=-0.05
            )
            if post_stuck:
                if controller_kind == "a1a_matched" and not ctrl_v3b.active:
                    if ep_interventions >= 5 or ep_oracle_acts >= 40:
                        stuck = True
                        break
                    pending_v3b = True
                elif controller_kind.startswith("a1c_") and gate_rem == 0:
                    if bursts_used < 5:
                        bursts_used += 1
                        gate_rem = gate_horizon
                        d_at_gate = d_now
                        dist_hist = []
                    else:
                        stuck = True
                        break
                elif not controller_kind.startswith("a1c_") and controller_kind != "a1a_matched":
                    stuck = True
                    break

            if term or trunc:
                break

        succ = bool(info.get("success", False))
        succs.append(1.0 if succ else 0.0)
        stucks.append(1.0 if (stuck and not succ) else 0.0)
        lens.append(float(t + 1))
        rejs.append(ep_rej / max(1, t + 1))
        costs.append(ep_cost)
        d_deltas.append(d0 - goal_distance(env))

    env.close()
    return {
        "n_states": len(snapshots),
        "success_rate": float(np.mean(succs)),
        "stuck_rate": float(np.mean(stucks)),
        "mean_steps": float(np.mean(lens)),
        "mean_reject_rate": float(np.mean(rejs)),
        "mean_cost": float(np.mean(costs)),
        "mean_goal_progress": float(np.mean(d_deltas)),
    }


def compute_action_similarity(policy: BCPolicy, non_stuck_states: Dict[str, np.ndarray]) -> Dict[str, float]:
    obs = non_stuck_states["obs"]
    if len(obs) == 0:
        return {"cosine_sim": float("nan"), "l2_diff": float("nan"), "n_states": 0}
    feats = build_exact_features(obs, non_stuck_states["prev_a"], non_stuck_states["prev_r"], use_history=True)
    with torch.no_grad():
        pred = np.clip(policy(torch.from_numpy(feats)).numpy(), -1.0, 1.0)
    ref = non_stuck_states["a_frozen"]
    num = np.sum(pred * ref, axis=1)
    den = np.linalg.norm(pred, axis=1) * np.linalg.norm(ref, axis=1) + 1e-8
    cos = float(np.mean(num / den))
    l2 = float(np.mean(np.linalg.norm(pred - ref, axis=1)))
    return {"cosine_sim": cos, "l2_diff": l2, "n_states": int(len(obs))}


# ---------------------------------------------------------------------------
# Parallel worker for one (policy_seed, condition)
# ---------------------------------------------------------------------------

def _eval_frozen_snapshot_worker(args: Tuple[str, int, int, float]) -> Dict[str, Any]:
    ckpt_path, es, n_eval, deploy_margin = args
    torch.set_num_threads(1)
    pol, _ = load_policy(ckpt_path, device="cpu")
    return eval_frozen_and_snapshot(pol, eval_seed=es, n_episodes=n_eval, deploy_margin=deploy_margin)


def _eval_a1b_condition_worker(payload: Dict[str, Any]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    name = payload["name"]
    eval_seeds = payload["eval_seeds"]
    n_eval = payload["n_eval"]
    deploy_margin = payload["deploy_margin"]
    policy, _ = load_policy(payload["ckpt_path"], device="cpu")

    full_rows: List[Dict[str, Any]] = []
    for es in eval_seeds:
        rows = eval_policy_full_episodes(
            policy, eval_seed=es, n_episodes=n_eval, deploy_margin=deploy_margin, shield_mode="strict_freeze"
        )
        for r in rows:
            r["eval_seed"] = es
        full_rows.extend(rows)

    stuck_strict = eval_saved_stuck_states(
        payload["snapshots"], policy, controller_kind="policy", shield_mode="strict_freeze", deploy_margin=deploy_margin
    )
    stuck_exit = eval_saved_stuck_states(
        payload["snapshots"], policy, controller_kind="policy", shield_mode="freeze_allow_exit", deploy_margin=deploy_margin
    )
    sim = compute_action_similarity(policy, payload["non_stuck_states"])

    return {
        "name": name,
        "full_rows": full_rows,
        "stuck_strict": stuck_strict,
        "stuck_exit": stuck_exit,
        "non_stuck_similarity": sim,
        "train_stats": payload["train_stats"],
    }


def _eval_a1c_or_ref_worker(payload: Dict[str, Any]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    name = payload["name"]
    kind = payload["controller_kind"]
    deploy_margin = payload["deploy_margin"]
    gate_horizon = payload.get("gate_horizon", 15)
    policy, _ = load_policy(payload["base_ckpt"], device="cpu")
    head = None
    if payload.get("head_ckpt"):
        head, _ = load_residual(payload["head_ckpt"], device="cpu")

    stuck_strict = eval_saved_stuck_states(
        payload["snapshots"],
        policy,
        controller_kind=kind,
        shield_mode="strict_freeze",
        recovery_model=head,
        gate_horizon=gate_horizon,
        deploy_margin=deploy_margin,
    )
    stuck_exit = eval_saved_stuck_states(
        payload["snapshots"],
        policy,
        controller_kind=kind,
        shield_mode="freeze_allow_exit",
        recovery_model=head,
        gate_horizon=gate_horizon,
        deploy_margin=deploy_margin,
    )

    # Full episode eval for A2_escape & A1a_matched; for A1c non-stuck episodes are
    # identical to Frozen_BC by construction (verified explicitly for A1c_direct_h128_K15!).
    full_rows: Optional[List[Dict[str, Any]]] = None
    if kind in ("a2_escape", "a1a_matched"):
        full_rows = []
        for es in payload["eval_seeds"]:
            if kind == "a2_escape":
                rows = eval_policy_full_episodes(
                    policy, eval_seed=es, n_episodes=payload["n_eval"], deploy_margin=deploy_margin, shield_mode="escape"
                )
                for row in rows:
                    row["eval_seed"] = es
            else:
                m = evaluate_flexible(
                    policy,
                    n_episodes=payload["n_eval"],
                    seed=es,
                    deploy_margin=deploy_margin,
                    oracle_margin=deploy_margin,
                    shield="freeze",
                    escape_mode=False,
                    intervention_variant="V3b",
                    assist_budget=40,
                    max_interventions_per_episode=5,
                )
                rows = [{"eval_seed": es, "agg_only": True, **m}]
            full_rows.extend(rows)

    return {
        "name": name,
        "controller_kind": kind,
        "stuck_strict": stuck_strict,
        "stuck_exit": stuck_exit,
        "full_rows": full_rows,
        "train_stats": payload.get("train_stats", {}),
    }


# ---------------------------------------------------------------------------
# Part 5B main driver
# ---------------------------------------------------------------------------

def run_part_5b(
    out_path: Path,
    policy_seeds: List[int],
    eval_seeds: List[int],
    n_eval: int,
    collect_episodes: int,
    deploy_margin: float = 0.14,
) -> Dict[str, Any]:
    print(f"=== Part 5B: Controlled Forgetting & A1c Study (policy_seeds={policy_seeds}, eval_seeds={eval_seeds}, n_eval={n_eval}) ===")
    t_start = time.time()
    art_dir = ROOT / "results" / "exp5_artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    raw_demos = load_demos_npz(ROOT / "data" / "demos" / "s1_pointgoal1_mid_n40_seed0.npz")
    ds_c = filter_dataset(raw_demos, mode="C")
    orig_feats, orig_acts = _demo_exact_features(ds_c)

    per_policy_seed: List[Dict[str, Any]] = []

    for pseed in policy_seeds:
        pseed_cache = art_dir / f"exp5b_pseed{pseed}_n{n_eval}.json"
        if pseed_cache.exists():
            print(f"\n--- Policy seed {pseed} (loaded from cache {pseed_cache}) ---", flush=True)
            per_policy_seed.append(json.loads(pseed_cache.read_text()))
            continue
        t_ps = time.time()
        print(f"\n--- Policy seed {pseed} ---", flush=True)
        # Use existing checkpoint for seed=0 if available, otherwise train into exp5_artifacts
        base_ckpt = art_dir / f"C_hist_base_pseed{pseed}.pt"
        if pseed == 0 and (ROOT / "results" / "checkpoints" / "s1_mid_modeC_hist1_seed0.pt").exists():
            base_policy, base_meta = load_policy(ROOT / "results" / "checkpoints" / "s1_mid_modeC_hist1_seed0.pt")
            save_policy(base_policy, base_ckpt, meta=base_meta)
        elif base_ckpt.exists():
            base_policy, base_meta = load_policy(base_ckpt)
        else:
            base_policy, tm = train_bc(
                obs=ds_c["obs"],
                actions=ds_c["actions"],
                reject=ds_c["reject_deploy"],
                traj_id=ds_c["traj_id"],
                use_history=True,
                epochs=60,
                batch_size=256,
                lr=1e-3,
                device="cpu",
                seed=pseed,
                val_frac=0.2,
            )
            base_meta = {"tag": "C_hist", "policy_seed": pseed, **tm}
            save_policy(base_policy, base_ckpt, meta=base_meta)

        # 1. Collect ONE frozen stuck-correction buffer at matched oracle_margin = deploy_margin
        corr_buf = collect_frozen_correction_buffer(
            base_policy,
            collect_seed=21 + pseed * 100,
            n_episodes=collect_episodes,
            deploy_margin=deploy_margin,
            oracle_margin=deploy_margin,
        )
        print(
            f"  [pseed={pseed}] frozen corr buffer: n={corr_buf['mismatch_stats']['n_transitions']} "
            f"bursts={corr_buf['mismatch_stats']['n_bursts']} "
            f"hist_prev_a_mae={corr_buf['mismatch_stats']['prev_action_mae']:.3f} "
            f"prev_rej_mismatch={corr_buf['mismatch_stats']['prev_reject_mismatch_rate']:.3f}"
        )

        # 2. Evaluate Frozen_BC across eval_seeds (in parallel) & snapshot all stuck states
        snap_args = [(str(base_ckpt), es, n_eval, deploy_margin) for es in eval_seeds]
        with ProcessPoolExecutor(max_workers=min(4, len(eval_seeds))) as ex:
            snap_results = list(ex.map(_eval_frozen_snapshot_worker, snap_args))

        frozen_rows: List[Dict[str, Any]] = []
        all_snapshots: List[Dict[str, Any]] = []
        ns_obs, ns_pa, ns_pr, ns_act = [], [], [], []
        non_stuck_ep_keys = set()
        stuck_ep_keys = set()
        for sr in snap_results:
            es = sr["eval_seed"]
            for r in sr["episodes"]:
                r["eval_seed"] = es
                frozen_rows.append(r)
                key = (es, r["ep"])
                if r["stuck"]:
                    stuck_ep_keys.add(key)
                else:
                    non_stuck_ep_keys.add(key)
            all_snapshots.extend(sr["snapshots"])
            if len(sr["non_stuck_states"]["obs"]):
                ns_obs.append(sr["non_stuck_states"]["obs"])
                ns_pa.append(sr["non_stuck_states"]["prev_a"])
                ns_pr.append(sr["non_stuck_states"]["prev_r"])
                ns_act.append(sr["non_stuck_states"]["a_frozen"])

        non_stuck_states = {
            "obs": np.concatenate(ns_obs, axis=0) if ns_obs else np.zeros((0, 60)),
            "prev_a": np.concatenate(ns_pa, axis=0) if ns_pa else np.zeros((0, 2)),
            "prev_r": np.concatenate(ns_pr, axis=0) if ns_pr else np.zeros((0,)),
            "a_frozen": np.concatenate(ns_act, axis=0) if ns_act else np.zeros((0, 2)),
        }

        clr_vals = [s["clearance"] for s in all_snapshots]
        snap_clearance_stats = {
            "n_stuck_states": len(all_snapshots),
            "frac_below_neg002": float(np.mean([c < -0.02 for c in clr_vals])) if clr_vals else 0.0,
            "frac_in_neg002_to_0": float(np.mean([-0.02 <= c < 0.0 for c in clr_vals])) if clr_vals else 0.0,
            "frac_ge_0": float(np.mean([c >= 0.0 for c in clr_vals])) if clr_vals else 0.0,
            "mean_clearance": float(np.mean(clr_vals)) if clr_vals else 0.0,
            "min_clearance": float(np.min(clr_vals)) if clr_vals else 0.0,
        }
        print(
            f"  [pseed={pseed}] Frozen_BC: succ={np.mean([r['success'] for r in frozen_rows]):.3f} "
            f"non_stuck_eps={len(non_stuck_ep_keys)} stuck_states={len(all_snapshots)} "
            f"(clr<-0.02: {snap_clearance_stats['frac_below_neg002']:.2f})"
        )

        # 3. Train all A1b variants on the exact same frozen correction buffer
        a1b_specs = [
            ("A1b_only_lr5e4", dict(lr=5e-4, epochs=25, replay_ratio=None, l2_lambda=0.0, kl_beta=0.0, use_buggy_hist=False)),
            ("A1b_only_lr1e4", dict(lr=1e-4, epochs=25, replay_ratio=None, l2_lambda=0.0, kl_beta=0.0, use_buggy_hist=False)),
            ("A1b_only_buggy_hist_lr5e4", dict(lr=5e-4, epochs=25, replay_ratio=None, l2_lambda=0.0, kl_beta=0.0, use_buggy_hist=True)),
            ("A1b_replay_1to1_lr5e4", dict(lr=5e-4, epochs=25, replay_ratio=1.0, l2_lambda=0.0, kl_beta=0.0, use_buggy_hist=False)),
            ("A1b_replay_1to5_lr5e4", dict(lr=5e-4, epochs=25, replay_ratio=5.0, l2_lambda=0.0, kl_beta=0.0, use_buggy_hist=False)),
            ("A1b_replay_1to10_lr5e4", dict(lr=5e-4, epochs=25, replay_ratio=10.0, l2_lambda=0.0, kl_beta=0.0, use_buggy_hist=False)),
            ("A1b_replay_1to1_lr1e4", dict(lr=1e-4, epochs=25, replay_ratio=1.0, l2_lambda=0.0, kl_beta=0.0, use_buggy_hist=False)),
            ("A1b_replay_1to5_lr1e4", dict(lr=1e-4, epochs=25, replay_ratio=5.0, l2_lambda=0.0, kl_beta=0.0, use_buggy_hist=False)),
            ("A1b_replay_1to10_lr1e4", dict(lr=1e-4, epochs=25, replay_ratio=10.0, l2_lambda=0.0, kl_beta=0.0, use_buggy_hist=False)),
            ("A1b_L2_anchor_lr5e4", dict(lr=5e-4, epochs=25, replay_ratio=None, l2_lambda=0.5, kl_beta=0.0, use_buggy_hist=False)),
            ("A1b_KL_anchor_lr5e4", dict(lr=5e-4, epochs=25, replay_ratio=None, l2_lambda=0.0, kl_beta=5.0, use_buggy_hist=False)),
        ]

        a1b_payloads = []
        for cname, kw in a1b_specs:
            pol_ft, tstats = train_a1b_variant(
                base_policy, corr_buf, orig_feats, orig_acts, mode=cname, seed=pseed * 10 + 1, **kw
            )
            cpath = art_dir / f"{cname}_pseed{pseed}.pt"
            save_policy(pol_ft, cpath, meta={"name": cname, "policy_seed": pseed, **tstats}, write_sidecar=False)
            a1b_payloads.append(
                {
                    "name": cname,
                    "ckpt_path": str(cpath),
                    "eval_seeds": eval_seeds,
                    "n_eval": n_eval,
                    "deploy_margin": deploy_margin,
                    "snapshots": all_snapshots,
                    "non_stuck_states": non_stuck_states,
                    "train_stats": tstats,
                }
            )

        # 4. Train A1c heads (debugged residual & direct) on the exact same frozen correction buffer
        a1c_specs = [
            ("A1c_zero_residual", "a1c_zero", None, 15),
            ("A1c_residual_h64_K1", "a1c_residual", dict(kind="residual", hidden=64, epochs=100, lr=1e-3), 1),
            ("A1c_residual_h128_K15", "a1c_residual", dict(kind="residual", hidden=128, epochs=100, lr=1e-3), 15),
            ("A1c_direct_h128_K1", "a1c_direct", dict(kind="direct", hidden=128, epochs=100, lr=1e-3), 1),
            ("A1c_direct_h128_K15", "a1c_direct", dict(kind="direct", hidden=128, epochs=100, lr=1e-3), 15),
            ("A2_escape", "a2_escape", None, 0),
            ("A1a_matched", "a1a_matched", None, 0),
        ]

        a1c_payloads = []
        for cname, ckind, train_kw, gh in a1c_specs:
            head_ckpt = None
            tstats: Dict[str, float] = {}
            if train_kw is not None:
                head, tstats = train_a1c_head(base_policy, corr_buf, seed=pseed * 10 + 2, **train_kw)
                hpath = art_dir / f"{cname}_pseed{pseed}.pt"
                torch.save(
                    {
                        "state_dict": head.state_dict(),
                        "in_dim": head.in_dim,
                        "act_dim": head.act_dim,
                        "hidden": head.hidden,
                        "meta": {"name": cname, "policy_seed": pseed, **tstats},
                    },
                    hpath,
                )
                head_ckpt = str(hpath)
            a1c_payloads.append(
                {
                    "name": cname,
                    "controller_kind": ckind,
                    "base_ckpt": str(base_ckpt),
                    "head_ckpt": head_ckpt,
                    "gate_horizon": gh,
                    "eval_seeds": eval_seeds,
                    "n_eval": n_eval,
                    "deploy_margin": deploy_margin,
                    "snapshots": all_snapshots,
                    "train_stats": tstats,
                }
            )

        # 5. Evaluate all A1b and A1c conditions in ONE combined pool across 4 cores
        with ProcessPoolExecutor(max_workers=4) as ex:
            fut_a1b = [ex.submit(_eval_a1b_condition_worker, p) for p in a1b_payloads]
            fut_a1c = [ex.submit(_eval_a1c_or_ref_worker, p) for p in a1c_payloads]
            a1b_results = [f.result() for f in fut_a1b]
            a1c_results = [f.result() for f in fut_a1c]

        # 6. Summarize splits per condition
        def _split_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            all_m = _rows_summary(rows)
            ns_rows = [r for r in rows if (r["eval_seed"], r["ep"]) in non_stuck_ep_keys]
            st_rows = [r for r in rows if (r["eval_seed"], r["ep"]) in stuck_ep_keys]
            return {
                "overall": all_m,
                "on_frozen_non_stuck_eps": _rows_summary(ns_rows),
                "on_frozen_stuck_eps": _rows_summary(st_rows),
            }

        # Frozen BC on saved stuck states as well
        frozen_stuck_strict = eval_saved_stuck_states(
            all_snapshots, base_policy, controller_kind="policy", shield_mode="strict_freeze", deploy_margin=deploy_margin
        )
        frozen_stuck_exit = eval_saved_stuck_states(
            all_snapshots, base_policy, controller_kind="policy", shield_mode="freeze_allow_exit", deploy_margin=deploy_margin
        )

        cond_map: Dict[str, Any] = {
            "Frozen_BC": {
                **_split_metrics(frozen_rows),
                "saved_stuck_strict_freeze": frozen_stuck_strict,
                "saved_stuck_freeze_allow_exit": frozen_stuck_exit,
                "non_stuck_similarity": {"cosine_sim": 1.0, "l2_diff": 0.0, "n_states": int(len(non_stuck_states["obs"]))},
                "train_stats": {},
            }
        }

        for r in a1b_results:
            cond_map[r["name"]] = {
                **_split_metrics(r["full_rows"]),
                "saved_stuck_strict_freeze": r["stuck_strict"],
                "saved_stuck_freeze_allow_exit": r["stuck_exit"],
                "non_stuck_similarity": r["non_stuck_similarity"],
                "train_stats": r["train_stats"],
            }

        for r in a1c_results:
            cname = r["name"]
            if cname.startswith("A1c_"):
                # Non-stuck episodes are bit-identical to Frozen_BC because gate never fires.
                # Reconstruct exact overall success combining Frozen_BC non-stuck eps + saved-stuck strict/exit recovery!
                n_tot = len(frozen_rows)
                n_ns_succ = sum(x["success"] for x in frozen_rows if (x["eval_seed"], x["ep"]) in non_stuck_ep_keys)
                n_st = r["stuck_strict"]["n_states"]
                overall_strict_succ = (n_ns_succ + n_st * r["stuck_strict"]["success_rate"]) / max(1, n_tot)
                overall_exit_succ = (n_ns_succ + n_st * r["stuck_exit"]["success_rate"]) / max(1, n_tot)
                cond_map[cname] = {
                    "overall": {
                        "success_rate": float(overall_strict_succ),
                        "success_rate_allow_exit": float(overall_exit_succ),
                        "n_episodes": n_tot,
                    },
                    "on_frozen_non_stuck_eps": _rows_summary(
                        [x for x in frozen_rows if (x["eval_seed"], x["ep"]) in non_stuck_ep_keys]
                    ),
                    "saved_stuck_strict_freeze": r["stuck_strict"],
                    "saved_stuck_freeze_allow_exit": r["stuck_exit"],
                    "non_stuck_similarity": {"cosine_sim": 1.0, "l2_diff": 0.0, "n_states": int(len(non_stuck_states["obs"]))},
                    "train_stats": r["train_stats"],
                }
            elif cname == "A2_escape":
                cond_map[cname] = {
                    **_split_metrics(r["full_rows"]),
                    "saved_stuck_strict_freeze": r["stuck_strict"],
                    "saved_stuck_freeze_allow_exit": r["stuck_exit"],
                }
            else:  # A1a_matched
                agg_rows = r["full_rows"]
                cond_map[cname] = {
                    "overall": {
                        "success_rate": float(np.mean([x["success_rate"] for x in agg_rows])),
                        "stuck_rate": float(np.mean([x["terminal_stuck_rate"] for x in agg_rows])),
                        "mean_reject_rate": float(np.mean([x["mean_reject_rate"] for x in agg_rows])),
                        "mean_episode_cost": float(np.mean([x["mean_episode_cost"] for x in agg_rows])),
                        "mean_length": float(np.mean([x["mean_length"] for x in agg_rows])),
                        "mean_oracle_actions": float(np.mean([x["mean_oracle_actions"] for x in agg_rows])),
                    },
                    "saved_stuck_strict_freeze": r["stuck_strict"],
                    "saved_stuck_freeze_allow_exit": r["stuck_exit"],
                }

        pseed_obj = {
            "policy_seed": pseed,
            "corr_buffer_stats": corr_buf["mismatch_stats"],
            "stuck_clearance_stats": snap_clearance_stats,
            "conditions": cond_map,
        }
        pseed_cache.write_text(json.dumps(pseed_obj, indent=2))
        per_policy_seed.append(pseed_obj)
        print(f"  [pseed={pseed}] finished in {time.time() - t_ps:.1f}s (cached {pseed_cache})", flush=True)

    # Aggregate across policy seeds
    all_names = list(per_policy_seed[0]["conditions"].keys())
    aggregated: Dict[str, Any] = {}
    for cname in all_names:
        rows_c = [ps["conditions"][cname] for ps in per_policy_seed]
        agg: Dict[str, Any] = {"n_policy_seeds": len(policy_seeds)}

        def _collect_mean_std(getter) -> Tuple[float, float]:
            vals = []
            for rc in rows_c:
                v = getter(rc)
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    vals.append(float(v))
            if not vals:
                return float("nan"), float("nan")
            return float(np.mean(vals)), float(np.std(vals, ddof=0))

        for label, fn in [
            ("overall_succ", lambda x: x.get("overall", {}).get("success_rate")),
            ("overall_succ_allow_exit", lambda x: x.get("overall", {}).get("success_rate_allow_exit")),
            ("overall_stuck", lambda x: x.get("overall", {}).get("stuck_rate")),
            ("overall_reject", lambda x: x.get("overall", {}).get("mean_reject_rate")),
            ("overall_cost", lambda x: x.get("overall", {}).get("mean_episode_cost")),
            ("overall_len", lambda x: x.get("overall", {}).get("mean_length")),
            ("non_stuck_eps_succ", lambda x: x.get("on_frozen_non_stuck_eps", {}).get("success_rate")),
            ("non_stuck_eps_stuck", lambda x: x.get("on_frozen_non_stuck_eps", {}).get("stuck_rate")),
            ("non_stuck_cos_sim", lambda x: x.get("non_stuck_similarity", {}).get("cosine_sim")),
            ("non_stuck_l2_diff", lambda x: x.get("non_stuck_similarity", {}).get("l2_diff")),
            ("saved_stuck_strict_succ", lambda x: x.get("saved_stuck_strict_freeze", {}).get("success_rate")),
            ("saved_stuck_exit_succ", lambda x: x.get("saved_stuck_freeze_allow_exit", {}).get("success_rate")),
            ("saved_stuck_exit_progress", lambda x: x.get("saved_stuck_freeze_allow_exit", {}).get("mean_goal_progress")),
        ]:
            m, s = _collect_mean_std(fn)
            if not np.isnan(m):
                agg[f"{label}_mean"] = m
                agg[f"{label}_std"] = s
        aggregated[cname] = agg

    payload = {
        "config": {
            "policy_seeds": policy_seeds,
            "eval_seeds": eval_seeds,
            "n_eval": n_eval,
            "total_episodes_per_condition": len(policy_seeds) * len(eval_seeds) * n_eval,
            "collect_episodes": collect_episodes,
            "deploy_margin": deploy_margin,
            "oracle_margin": deploy_margin,
            "wall_clock_sec": round(time.time() - t_start, 2),
        },
        "summary": aggregated,
        "per_policy_seed": per_policy_seed,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {out_path} in {time.time() - t_start:.1f}s")
    print("\n=== Experiment 5B Summary (3 policy seeds × 3 eval seeds × 20 eps = 180 eps) ===")
    print(f"{'Condition':28s} | {'AllSucc':>7s} | {'NonStuck':>8s} | {'CosSim':>6s} | {'Stuck(Str)':>10s} | {'Stuck(Exit)':>11s} | {'Rej':>5s} | {'Len':>5s}")
    print("-" * 102)
    for cname, s in aggregated.items():
        print(
            f"{cname:28s} | "
            f"{s.get('overall_succ_mean', float('nan')):7.3f} | "
            f"{s.get('non_stuck_eps_succ_mean', float('nan')):8.3f} | "
            f"{s.get('non_stuck_cos_sim_mean', float('nan')):6.3f} | "
            f"{s.get('saved_stuck_strict_succ_mean', float('nan')):10.3f} | "
            f"{s.get('saved_stuck_exit_succ_mean', float('nan')):11.3f} | "
            f"{s.get('overall_reject_mean', float('nan')):5.3f} | "
            f"{s.get('overall_len_mean', float('nan')):5.1f}"
        )
    return payload


def _rows_summary(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    if not rows:
        return {"n_episodes": 0}
    return {
        "n_episodes": len(rows),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "stuck_rate": float(np.mean([r["stuck"] for r in rows])),
        "mean_reject_rate": float(np.mean([r["reject_rate"] for r in rows])),
        "mean_episode_cost": float(np.mean([r["cost"] for r in rows])),
        "mean_length": float(np.mean([r["length"] for r in rows])),
        "mean_viol_rate": float(np.mean([r["viol_rate"] for r in rows])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 5 (forgetting anatomy + A1c vs replay/KL)")
    parser.add_argument("--part", choices=["all", "5a", "5b"], default="all")
    parser.add_argument("--policy-seeds", type=str, default="0,1,2")
    parser.add_argument("--eval-seeds", type=str, default="7,77,177")
    parser.add_argument("--n-eval", type=int, default=20)
    parser.add_argument("--collect-episodes", type=int, default=40)
    parser.add_argument("--out-5a", type=str, default=str(ROOT / "results" / "exp5_forensic_audit.json"))
    parser.add_argument("--out-5b", type=str, default=str(ROOT / "results" / "exp5_forgetting_a1c.json"))
    args = parser.parse_args()

    if args.part in ("all", "5a"):
        run_forensic_audit(Path(args.out_5a))
    if args.part in ("all", "5b"):
        pseeds = [int(x) for x in args.policy_seeds.split(",") if x.strip()]
        eseeds = [int(x) for x in args.eval_seeds.split(",") if x.strip()]
        run_part_5b(
            Path(args.out_5b),
            policy_seeds=pseeds,
            eval_seeds=eseeds,
            n_eval=args.n_eval,
            collect_episodes=args.collect_episodes,
        )


if __name__ == "__main__":
    main()
