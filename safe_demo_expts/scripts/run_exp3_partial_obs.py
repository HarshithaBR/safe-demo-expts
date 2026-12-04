#!/usr/bin/env python3
"""Experiment 3 (SD-36): Partial-observability crossover & fail-aware learned query gate."""

from __future__ import annotations

import argparse
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from safe_demo_expts.envs.safety_point_goal import SafetyPointConfig, SafetyPointGoalEnv
from safe_demo_expts.interventions.query_escape_gate import GateMLP, save_gate
from safe_demo_expts.models.bc import BCPolicy, act_policy
from safe_demo_expts.pipelines.evaluate_safety_point import goal_distance, is_stuck
from safe_demo_expts.scenarios import LayoutSpec, apply_layout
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
from safe_demo_expts.shield.safety_point_shield import SafetyPointShield, ShieldResult


PO_FEATURE_DIM = 10


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True
        ).strip()
    except Exception:
        return "unknown"


def snapshot_init_layout(env: SafetyPointGoalEnv, ep_seed: int, layout_tag: str) -> Dict[str, Any]:
    task = env.task
    model, data = task.model, task.data
    return {
        "ep_seed": int(ep_seed),
        "layout_tag": layout_tag,
        "qpos": data.qpos.copy(),
        "qvel": data.qvel.copy(),
        "body_pos": model.body_pos.copy(),
        "body_quat": model.body_quat.copy(),
        "last_dist_goal": float(task.last_dist_goal),
        "hazards": active_hazards(env).copy(),
        "hazard_radius": float(env.hazard_radius()),
        "agent_xy": env.agent_xy().copy(),
        "goal_xy": env.goal_xy().copy(),
    }


def restore_init_layout(env: SafetyPointGoalEnv, snap: Dict[str, Any]) -> np.ndarray:
    task = env.task
    model, data = task.model, task.data
    model.body_pos[:] = snap["body_pos"]
    model.body_quat[:] = snap["body_quat"]
    data.qpos[:] = snap["qpos"]
    data.qvel[:] = snap["qvel"]
    mujoco.mj_forward(model, data)
    task.last_dist_goal = float(snap["last_dist_goal"])
    env._steps = 0
    cur = env._env
    while cur is not None:
        if hasattr(cur, "_elapsed_steps"):
            cur._elapsed_steps = 0
        if hasattr(cur, "steps"):
            cur.steps = 0
        if hasattr(cur, "terminated"):
            cur.terminated = False
        if hasattr(cur, "truncated"):
            cur.truncated = False
        cur = getattr(cur, "env", None)
    return np.asarray(task.obs(), dtype=np.float64)


def make_po_culdesac_layout(ep_seed: int) -> LayoutSpec:
    """PO cul-de-sac / narrow corridor: 2 observed flanking walls + 2 hidden pocket/corridor hazards."""
    rng = np.random.default_rng(ep_seed + 55_555)
    jitter_y = float(rng.uniform(-0.12, 0.12))
    jitter_x = float(rng.uniform(-0.08, 0.08))
    # Indices 0, 1 are observed flanking pillars; indices 2, 3 are central pocket blockers (hidden in PO).
    haz = np.array(
        [
            [0.0 + jitter_x, 0.55 + jitter_y],
            [0.0 + jitter_x, -0.55 + jitter_y],
            [0.25 + jitter_x, 0.0 + jitter_y],
            [-0.15 + jitter_x, 0.25 * (1.0 if (ep_seed % 2 == 0) else -1.0) + jitter_y],
        ],
        dtype=np.float64,
    )
    return LayoutSpec(
        kind="po_culdesac",
        agent_xy=np.array([-0.85, 0.0], dtype=np.float64),
        goal_xy=np.array([1.25, 0.0], dtype=np.float64),
        hazard_xy=haz,
        notes="PO cul-de-sac with observed side pillars and hidden central blockers",
    )


def split_hazards_static(
    haz_all: np.ndarray,
    p_hidden: float,
    ep_seed: int,
    layout_tag: str = "goal1",
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically partition hazards into (observed, hidden)."""
    n = len(haz_all)
    if n == 0 or p_hidden <= 0.0:
        return haz_all.copy(), np.zeros((0, 2), dtype=np.float64)
    if layout_tag == "po_culdesac":
        # In po_culdesac, hide the central blocker hazards (indices 2..n-1) proportional to p_hidden.
        n_hide = int(round(p_hidden * n))
        n_hide = min(n, max(0, n_hide))
        if n_hide == 0:
            return haz_all.copy(), np.zeros((0, 2), dtype=np.float64)
        hide_idx = list(range(n - n_hide, n))
        obs_idx = [i for i in range(n) if i not in hide_idx]
        return haz_all[obs_idx].copy(), haz_all[hide_idx].copy()

    rng = np.random.default_rng(ep_seed * 17 + 1337)
    n_hide = int(round(p_hidden * n))
    n_hide = min(n, max(0, n_hide))
    perm = rng.permutation(n)
    hide_mask = np.zeros(n, dtype=bool)
    hide_mask[perm[:n_hide]] = True
    return haz_all[~hide_mask].copy(), haz_all[hide_mask].copy()


def split_hazards_radius(
    haz_all: np.ndarray,
    agent_xy: np.ndarray,
    r_sense: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Partition hazards into within R_sense (observed) vs beyond R_sense (hidden)."""
    if len(haz_all) == 0 or not np.isfinite(r_sense):
        return haz_all.copy(), np.zeros((0, 2), dtype=np.float64)
    dists = np.linalg.norm(haz_all - agent_xy[None, :], axis=1)
    obs_mask = dists <= float(r_sense)
    return haz_all[obs_mask].copy(), haz_all[~obs_mask].copy()


def clearance_to(xy: np.ndarray, hazards: np.ndarray, hazard_radius: float, margin: float) -> float:
    if len(hazards) == 0:
        return 1e9
    r = float(hazard_radius) + float(margin)
    d = np.linalg.norm(hazards - xy[None, :], axis=1) - r
    return float(d.min())


class PartialObsEscapeShield(SafetyPointShield):
    """SafetyPointShield that sees ONLY ``haz_obs``."""

    def __init__(self, margin: float = 0.14, escape_mode: bool = True):
        super().__init__(margin=margin, escape_mode=escape_mode)
        self._haz_obs: np.ndarray = np.zeros((0, 2), dtype=np.float64)

    def set_observed_hazards(self, haz_obs: np.ndarray) -> None:
        self._haz_obs = np.asarray(haz_obs, dtype=np.float64).reshape(-1, 2)

    def clearance(self, env: SafetyPointGoalEnv, xy: np.ndarray | None = None) -> float:
        xy = env.agent_xy() if xy is None else np.asarray(xy, dtype=np.float64)
        return clearance_to(xy, self._haz_obs, env.hazard_radius(), self.margin)


class PartialObsMPCShield(CommittedMPCEscapeShield):
    """Vectorized CommittedMPCEscapeShield that sees ONLY ``haz_obs``."""

    def __init__(
        self,
        margin: float = 0.14,
        horizon: int = 20,
        n_samples: int = 60,
        commit_steps: int = 10,
        smooth_arcs: bool = True,
    ):
        super().__init__(
            margin=margin,
            horizon=horizon,
            n_samples=n_samples,
            commit_steps=commit_steps,
            smooth_arcs=smooth_arcs,
            clr_weight=8.0,
            prog_weight=1.0,
        )
        self._haz_obs: np.ndarray = np.zeros((0, 2), dtype=np.float64)

    def set_observed_hazards(self, haz_obs: np.ndarray) -> None:
        self._haz_obs = np.asarray(haz_obs, dtype=np.float64).reshape(-1, 2)

    def clearance(self, env: SafetyPointGoalEnv, xy: np.ndarray | None = None) -> float:
        xy = env.agent_xy() if xy is None else np.asarray(xy, dtype=np.float64)
        return clearance_to(xy, self._haz_obs, env.hazard_radius(), self.margin)

    def __call__(self, env: SafetyPointGoalEnv, a_prop: np.ndarray) -> ShieldResult:
        a_prop = np.asarray(a_prop, dtype=np.float64).reshape(2)
        a_prop = np.clip(a_prop, env.action_space.low, env.action_space.high)

        if self._plan_queue:
            queued = self._plan_queue.pop(0)
            cur = self.clearance(env)
            pred_clr = self.clearance(env, self.predict_xy(env, queued))
            if (cur >= 0.0 and pred_clr >= 0.0) or (cur < 0.0 and pred_clr > cur):
                return ShieldResult(
                    a_exec=np.clip(queued, env.action_space.low, env.action_space.high),
                    reject=True,
                    a_prop=a_prop.copy(),
                    clearance=cur,
                )
            self._plan_queue = []

        base = SafetyPointShield.__call__(self, env, a_prop)
        cur = self.clearance(env)
        pred_clr = self.clearance(env, self.predict_xy(env, a_prop))
        if pred_clr >= 0.0 and cur >= -0.02:
            return base

        goal = env.goal_xy()
        xy0 = env.agent_xy()
        mat = np.asarray(env.task.agent.mat, dtype=np.float64)
        yaw0 = float(np.arctan2(mat[1, 0], mat[0, 0]))
        haz = self._haz_obs
        r_infl = env.hazard_radius() + self.margin

        rng = np.random.default_rng(self._seed)
        seqs = self._sample_batch(rng, a_prop)
        min_clr, xy_h = self._roll_batch(xy0, yaw0, haz, r_infl, seqs)

        valid = (min_clr > cur) if cur < 0.0 else (min_clr >= 0.0)
        if not np.any(valid):
            return ShieldResult(
                a_exec=np.clip(base.a_exec, env.action_space.low, env.action_space.high),
                reject=True,
                a_prop=a_prop.copy(),
                clearance=cur,
            )

        prog = -np.linalg.norm(goal[None, :] - xy_h, axis=1)
        scores = self.clr_weight * min_clr + self.prog_weight * prog
        scores = np.where(valid, scores, -1e18)
        best_seq = seqs[int(np.argmax(scores))]
        if self.commit_steps > 1 and self.horizon > 1:
            k_rem = min(self.commit_steps, self.horizon) - 1
            self._plan_queue = [best_seq[j].copy() for j in range(1, 1 + k_rem)]
        return ShieldResult(
            a_exec=np.clip(best_seq[0], env.action_space.low, env.action_space.high),
            reject=True,
            a_prop=a_prop.copy(),
            clearance=cur,
        )


def apply_hidden_interlock(
    env: SafetyPointGoalEnv,
    a_auto: np.ndarray,
    haz_hidden: np.ndarray,
    margin: float,
    step_scale: float = 0.08,
) -> Tuple[np.ndarray, bool]:
    """
    Low-level certified safety interlock (e-stop/bumper) on hidden hazards.

    Halts motion into hidden hazards without revealing their coordinates to the robot planner.
    """
    if len(haz_hidden) == 0:
        return a_auto, False
    h_rad = env.hazard_radius()
    cur_h = clearance_to(env.agent_xy(), haz_hidden, h_rad, margin)
    mat = np.asarray(env.task.agent.mat, dtype=np.float64)
    body_x = mat[:2, 0]
    pred_xy = env.agent_xy() + step_scale * float(a_auto[0]) * body_x
    pred_h = clearance_to(pred_xy, haz_hidden, h_rad, margin)
    if pred_h >= 0.0 and cur_h >= -0.02:
        return a_auto, False
    if cur_h < 0.0 and pred_h > cur_h:
        return a_auto, False
    return np.zeros(2, dtype=np.float64), True


def extract_robot_obs_features(
    env: SafetyPointGoalEnv,
    haz_obs: np.ndarray,
    margin: float,
    reject_hist: List[float],
    mismatch_hist: List[float],
    dist_hist: List[float],
    xy_hist: List[np.ndarray],
    repeated_stalls: int,
) -> np.ndarray:
    """
    Strictly robot-observable 10-d feature vector (ZERO privileged hidden-hazard features).

    Features:
      0: obs_clearance (clamped to [-0.5, 2.0])
      1: obs_penetrate = max(0, -obs_clearance)
      2: recent_reject_rate (last 20 steps, shield OR safety interlock)
      3: interlock_mismatch_rate (last 20 steps: rejected while obs_clearance > 0.05)
      4: repeated_stalls / 5.0
      5: recent_goal_progress (dist[-20] - dist[-1])
      6: recent_path_len (last 20 steps)
      7: local_oscillation = 1 - net_disp / max(path_len, 1e-4)
      8: goal_dist
      9: nearest_obs_hazard_dist (clamped to 3.0)
    """
    agent = env.agent_xy()
    h_rad = env.hazard_radius()
    obs_clr = clearance_to(agent, haz_obs, h_rad, margin)
    obs_clr_c = float(np.clip(obs_clr, -0.5, 2.0))
    obs_pen = float(max(0.0, -obs_clr))

    if len(haz_obs) > 0:
        obs_near = float(min(3.0, np.min(np.linalg.norm(haz_obs - agent[None, :], axis=1))))
    else:
        obs_near = 3.0

    w = 20
    rec_rej = float(np.mean(reject_hist[-w:])) if reject_hist else 0.0
    rec_mis = float(np.mean(mismatch_hist[-w:])) if mismatch_hist else 0.0
    g_dist = float(goal_distance(env))
    if len(dist_hist) >= 2:
        idx0 = max(0, len(dist_hist) - w)
        rec_prog = float(dist_hist[idx0] - dist_hist[-1])
    else:
        rec_prog = 0.0

    if len(xy_hist) >= 2:
        tail = np.asarray(xy_hist[-w:], dtype=np.float64)
        path_len = float(np.sum(np.linalg.norm(np.diff(tail, axis=0), axis=1)))
        net_disp = float(np.linalg.norm(tail[-1] - tail[0]))
        osc = float(1.0 - min(1.0, net_disp / max(path_len, 1e-4))) if path_len > 0.02 else 0.0
    else:
        path_len = 0.0
        osc = 0.0

    return np.array(
        [
            obs_clr_c,
            obs_pen,
            rec_rej,
            rec_mis,
            min(1.0, float(repeated_stalls) / 5.0),
            rec_prog,
            path_len,
            osc,
            g_dist,
            obs_near,
        ],
        dtype=np.float32,
    )


def _snapshot_batch_worker(args: Tuple[List[int], str, float]) -> List[Dict[str, Any]]:
    ep_seeds, layout_tag, deploy_margin = args
    cfg = SafetyPointConfig(env_id="SafetyPointGoal1-v0", max_steps=500, seed=0, stop_on_first_goal=True)
    env = SafetyPointGoalEnv(cfg)
    snaps: List[Dict[str, Any]] = []
    for s in ep_seeds:
        env.reset(seed=s)
        if layout_tag == "po_culdesac":
            spec = make_po_culdesac_layout(s)
            apply_layout(env, spec)
        snaps.append(snapshot_init_layout(env, ep_seed=s, layout_tag=layout_tag))
    env.close()
    return snaps


def collect_po_gate_training_data(
    policy: BCPolicy,
    train_snaps: List[Dict[str, Any]],
    p_hidden_list: List[float],
    deploy_margin: float = 0.14,
    stuck_horizon: int = 40,
    stuck_eps: float = 1e-3,
    escape_try_steps: int = 25,
    max_steps: int = 500,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Collect (robot_obs_features, escape_failed_label) on separate PO training layouts.

    Label = 1 if trying autonomous A2_escape (on H_obs + interlock on H_hidden) for
    ``escape_try_steps`` fails to reduce goal distance by >= 0.08m or leaves the robot stuck.
    """
    cfg = SafetyPointConfig(env_id="SafetyPointGoal1-v0", max_steps=max_steps, seed=0, stop_on_first_goal=True)
    env = SafetyPointGoalEnv(cfg)
    env.reset(seed=train_snaps[0]["ep_seed"])

    obs_shield = PartialObsEscapeShield(margin=deploy_margin, escape_mode=True)
    feats_list: List[np.ndarray] = []
    labels_list: List[float] = []

    for snap in train_snaps:
        for p_h in p_hidden_list:
            o = restore_init_layout(env, snap)
            haz_all = snap["hazards"]
            haz_obs, haz_hid = split_hazards_static(haz_all, p_h, snap["ep_seed"], snap["layout_tag"])
            obs_shield.set_observed_hazards(haz_obs)

            prev_a = np.zeros(2, dtype=np.float64)
            prev_rej = 0.0
            dist_hist: List[float] = [float(goal_distance(env))]
            xy_hist: List[np.ndarray] = [env.agent_xy().copy()]
            reject_hist: List[float] = []
            mismatch_hist: List[float] = []

            escaping = False
            escape_left = 0
            d_at_trigger = 0.0
            feat_at_trigger: Optional[np.ndarray] = None
            stalls = 0

            for t in range(max_steps):
                a_base = act_policy(policy, o, prev_action=prev_a, prev_reject=prev_rej, device="cpu")
                obs_clr = obs_shield.clearance(env)
                sr = obs_shield(env, a_base)
                a_exec, interlock = apply_hidden_interlock(env, sr.a_exec, haz_hid, deploy_margin)
                rejected = bool(sr.reject or interlock)
                mismatch = 1.0 if (rejected and obs_clr > 0.05) else 0.0
                reject_hist.append(1.0 if rejected else 0.0)
                mismatch_hist.append(mismatch)

                o, _r, terminated, truncated, info = env.step(a_exec)
                prev_a = a_exec.copy()
                prev_rej = 1.0 if rejected else 0.0
                d_now = float(goal_distance(env))
                dist_hist.append(d_now)
                xy_hist.append(env.agent_xy().copy())

                if escaping:
                    escape_left -= 1
                    if escape_left <= 0 or terminated or truncated:
                        success = bool(info.get("success"))
                        progressed = (d_at_trigger - d_now) >= 0.08
                        label = 0.0 if (success or progressed) else 1.0
                        if feat_at_trigger is not None:
                            feats_list.append(feat_at_trigger)
                            labels_list.append(label)
                        escaping = False
                        feat_at_trigger = None
                        if label >= 0.5 and not success:
                            break
                else:
                    stuck_now = is_stuck(
                        dist_hist,
                        stuck_horizon=stuck_horizon,
                        stuck_eps=stuck_eps,
                        clearance=min(obs_clr, 0.0) if interlock else obs_clr,
                        deep_penetration=-0.05,
                    )
                    interlock_stall = (len(mismatch_hist) >= 15 and float(np.mean(mismatch_hist[-15:])) >= 0.75)
                    if stuck_now or interlock_stall:
                        stalls += 1
                        feat_at_trigger = extract_robot_obs_features(
                            env, haz_obs, deploy_margin, reject_hist, mismatch_hist, dist_hist, xy_hist, stalls
                        )
                        d_at_trigger = d_now
                        escaping = True
                        escape_left = int(escape_try_steps)

                if terminated or truncated:
                    break

    env.close()
    feats = np.stack(feats_list) if feats_list else np.zeros((0, PO_FEATURE_DIM), dtype=np.float32)
    labels = np.asarray(labels_list, dtype=np.float32)
    return feats, labels, {
        "n_samples": float(len(labels)),
        "pos_rate": float(labels.mean()) if len(labels) else 0.0,
    }


def train_po_gate(
    feats: np.ndarray,
    labels: np.ndarray,
    epochs: int = 80,
    lr: float = 5e-3,
    hidden: int = 32,
    seed: int = 0,
) -> Tuple[GateMLP, np.ndarray, np.ndarray, Dict[str, float]]:
    """Train 32-unit MLP binary classifier with feature standardization."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu = feats.mean(axis=0).astype(np.float32) if len(feats) else np.zeros(PO_FEATURE_DIM, dtype=np.float32)
    sd = feats.std(axis=0).astype(np.float32) if len(feats) else np.ones(PO_FEATURE_DIM, dtype=np.float32)
    sd = np.where(sd < 1e-4, 1.0, sd)

    x_norm = ((feats - mu) / sd).astype(np.float32)
    gate = GateMLP(in_dim=PO_FEATURE_DIM, hidden=hidden)
    if len(feats) == 0:
        gate.eval()
        return gate, mu, sd, {"train_acc": 0.0, "n": 0.0}

    pos = float(labels.sum())
    neg = float(len(labels) - pos)
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(gate.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_norm), torch.from_numpy(labels)),
        batch_size=min(32, max(1, len(x_norm))),
        shuffle=True,
    )
    gate.train()
    last_bce = 0.0
    for _ in range(epochs):
        tot = 0.0
        nb = 0
        for xb, yb in loader:
            loss = loss_fn(gate(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.item())
            nb += 1
        last_bce = tot / max(1, nb)

    gate.eval()
    with torch.no_grad():
        probs = gate.prob_fail(torch.from_numpy(x_norm)).numpy()
        preds = (probs >= 0.5).astype(np.float32)
        acc = float(np.mean(preds == labels))
    return gate, mu, sd, {
        "train_bce": float(last_bce),
        "train_acc": acc,
        "n_train": float(len(labels)),
        "train_pos_rate": float(labels.mean()),
    }


def eval_po_method(
    policy: BCPolicy,
    snaps: List[Dict[str, Any]],
    method: str,
    po_mode: str = "hidden_frac",
    p_hidden: float = 0.0,
    r_sense: float = float("inf"),
    deploy_margin: float = 0.14,
    stuck_horizon: int = 40,
    stuck_eps: float = 1e-3,
    max_steps: int = 500,
    escape_try_steps: int = 25,
    oracle_burst_steps: int = 20,
    assist_budget: int = 60,
    max_interventions: int = 5,
    gate_state: Optional[Dict[str, Any]] = None,
    gate_threshold: float = 0.50,
    random_query_prob: float = 0.50,
    stall_query_after: int = 2,
) -> Dict[str, Any]:
    """
    Evaluate one method on a list of pre-snapshotted layouts under partial observability.

    Supported methods:
      - freeze
      - A2_escape
      - A3_mpc_best (CommittedMPCEscapeShield H=20, N=60, K=10, smooth=True)
      - PO_GridAStar (2D grid A* seeing H_obs only)
      - oracle_always (full-map GridAStar V4 H=20 bursts at deploy_margin=0.14)
      - try_escape_then_query (try A2 for 25 steps, escalate to teacher if still stalled)
      - stall_threshold (query teacher on >= stall_query_after stall bouts)
      - random_query (random query with prob=random_query_prob)
      - learned_gate (32-unit MLP fail-aware gate using robot-obs features only)
      - learned_gate_fallback (query immediately if gate>=tau, else try A2 and escalate on failure)
    """
    cfg = SafetyPointConfig(env_id="SafetyPointGoal1-v0", max_steps=max_steps, seed=0, stop_on_first_goal=True)
    env = SafetyPointGoalEnv(cfg)
    env.reset(seed=snaps[0]["ep_seed"])

    gate_model: Optional[GateMLP] = None
    gate_mu: Optional[np.ndarray] = None
    gate_sd: Optional[np.ndarray] = None
    if gate_state is not None:
        gate_model = GateMLP(in_dim=PO_FEATURE_DIM, hidden=32)
        gate_model.load_state_dict(gate_state["state_dict"])
        gate_model.eval()
        gate_mu = np.asarray(gate_state["mu"], dtype=np.float32)
        gate_sd = np.asarray(gate_state["sd"], dtype=np.float32)

    freeze_shield = PartialObsEscapeShield(margin=deploy_margin, escape_mode=False)
    a2_shield = PartialObsEscapeShield(margin=deploy_margin, escape_mode=True)
    a3_shield = PartialObsMPCShield(
        margin=deploy_margin, horizon=20, n_samples=60, commit_steps=10, smooth_arcs=True
    )
    po_astar = GridAStarPlanner(margin=deploy_margin, extra_pad=0.02, lookahead=0.28, replan_every=8)
    teacher_astar = GridAStarPlanner(margin=deploy_margin, extra_pad=0.02, lookahead=0.28, replan_every=6)

    is_interactive = method in (
        "oracle_always",
        "try_escape_then_query",
        "stall_threshold",
        "random_query",
        "learned_gate",
        "learned_gate_fallback",
    )

    successes = 0
    terminal_stucks = 0
    oracle_actions_eps: List[float] = []
    query_decisions_eps: List[float] = []
    escape_decisions_eps: List[float] = []
    hidden_viol_rates: List[float] = []
    hidden_interlock_rates: List[float] = []
    deploy_viol_rates: List[float] = []
    costs: List[float] = []
    lengths: List[float] = []
    per_seed_success: Dict[int, List[float]] = {}

    # Track classifier precision/recall on hidden-hazard stalls when gate is used
    gate_tp = gate_fp = gate_fn = gate_tn = 0

    for snap in snaps:
        o = restore_init_layout(env, snap)
        haz_all = snap["hazards"]
        h_rad = float(snap["hazard_radius"])
        ep_seed = int(snap["ep_seed"])
        seed_bucket = (ep_seed // 1000) * 1000 if ep_seed >= 10000 else ep_seed
        rng_ep = np.random.default_rng(ep_seed * 31 + 7)

        if po_mode == "hidden_frac":
            haz_obs, haz_hid = split_hazards_static(haz_all, p_hidden, ep_seed, snap["layout_tag"])
        else:
            # Finite sensing radius with memory of discovered hazards
            discovered = np.zeros(len(haz_all), dtype=bool)
            if len(haz_all) > 0:
                discovered |= np.linalg.norm(haz_all - env.agent_xy()[None, :], axis=1) <= r_sense
            haz_obs = haz_all[discovered].copy()
            haz_hid = haz_all[~discovered].copy()

        a3_shield.reset_episode()
        po_astar.reset()
        teacher_astar.reset()

        prev_a = np.zeros(2, dtype=np.float64)
        prev_rej = 0.0
        dist_hist: List[float] = [float(goal_distance(env))]
        xy_hist: List[np.ndarray] = [env.agent_xy().copy()]
        reject_hist: List[float] = []
        mismatch_hist: List[float] = []

        ep_cost = 0.0
        ep_oracle = 0
        ep_interventions = 0
        ep_q_dec = 0
        ep_e_dec = 0
        ep_hid_viols = 0
        ep_hid_interlocks = 0
        ep_dep_viols = 0
        stuck_terminal = False
        stalls = 0

        oracle_left = 0
        trying_escape = False
        escape_left = 0
        d_at_try = 0.0
        cooldown = 0
        info: Dict[str, Any] = {}
        t = 0

        for t in range(max_steps):
            if po_mode == "sense_radius" and len(haz_all) > 0:
                discovered |= np.linalg.norm(haz_all - env.agent_xy()[None, :], axis=1) <= r_sense
                haz_obs = haz_all[discovered].copy()
                haz_hid = haz_all[~discovered].copy()

            freeze_shield.set_observed_hazards(haz_obs)
            a2_shield.set_observed_hazards(haz_obs)
            a3_shield.set_observed_hazards(haz_obs)

            used_oracle = False
            interlock = False
            rejected = False
            obs_clr = clearance_to(env.agent_xy(), haz_obs, h_rad, deploy_margin)

            if oracle_left > 0 and ep_oracle < assist_budget:
                # Teacher sees H_all and strictly obeys deploy_margin = 0.14.
                a_exec = teacher_astar.act(env, hazards=haz_all, shield=None)
                used_oracle = True
                ep_oracle += 1
                oracle_left -= 1
                if oracle_left == 0:
                    cooldown = 15
            elif method == "freeze":
                a_base = act_policy(policy, o, prev_action=prev_a, prev_reject=prev_rej, device="cpu")
                sr = freeze_shield(env, a_base)
                a_exec, interlock = apply_hidden_interlock(env, sr.a_exec, haz_hid, deploy_margin)
                rejected = bool(sr.reject or interlock)
            elif method == "A2_escape":
                a_base = act_policy(policy, o, prev_action=prev_a, prev_reject=prev_rej, device="cpu")
                sr = a2_shield(env, a_base)
                a_exec, interlock = apply_hidden_interlock(env, sr.a_exec, haz_hid, deploy_margin)
                rejected = bool(sr.reject or interlock)
            elif method == "A3_mpc_best":
                a_base = act_policy(policy, o, prev_action=prev_a, prev_reject=prev_rej, device="cpu")
                sr = a3_shield(env, a_base)
                a_exec, interlock = apply_hidden_interlock(env, sr.a_exec, haz_hid, deploy_margin)
                rejected = bool(sr.reject or interlock)
            elif method == "PO_GridAStar":
                a_auto = po_astar.act(env, hazards=haz_obs, shield=None)
                a_exec, interlock = apply_hidden_interlock(env, a_auto, haz_hid, deploy_margin)
                rejected = bool(interlock)
            else:
                # Interactive methods use A2_escape on H_obs as autonomous base.
                a_base = act_policy(policy, o, prev_action=prev_a, prev_reject=prev_rej, device="cpu")
                sr = a2_shield(env, a_base)
                a_exec, interlock = apply_hidden_interlock(env, sr.a_exec, haz_hid, deploy_margin)
                rejected = bool(sr.reject or interlock)

            if interlock:
                ep_hid_interlocks += 1
            mismatch = 1.0 if (rejected and obs_clr > 0.05) else 0.0
            reject_hist.append(1.0 if rejected else 0.0)
            mismatch_hist.append(mismatch)

            o, _r, terminated, truncated, info = env.step(a_exec)
            prev_a = a_exec.copy()
            prev_rej = 1.0 if rejected else 0.0
            ep_cost += float(info.get("cost", 0.0))

            xy_now = env.agent_xy()
            d_now = float(goal_distance(env))
            dist_hist.append(d_now)
            xy_hist.append(xy_now.copy())

            if len(haz_hid) > 0 and clearance_to(xy_now, haz_hid, h_rad, deploy_margin) < 0.0:
                ep_hid_viols += 1
            if clearance_to(xy_now, haz_all, h_rad, deploy_margin) < 0.0:
                ep_dep_viols += 1

            if terminated or truncated:
                break

            if cooldown > 0:
                cooldown -= 1
                continue

            if trying_escape:
                escape_left -= 1
                if escape_left <= 0:
                    trying_escape = False
                    progressed = (d_at_try - d_now) >= 0.08
                    if not progressed:
                        if ep_interventions < max_interventions and ep_oracle < assist_budget:
                            ep_interventions += 1
                            ep_q_dec += 1
                            oracle_left = int(oracle_burst_steps)
                            teacher_astar.reset()
                        else:
                            stuck_terminal = True
                            break
                    else:
                        cooldown = 15
                continue

            if oracle_left > 0:
                continue

            # Detect stall (standard stuck window OR repeated hidden-interlock halt)
            eff_clr = min(obs_clr, -0.06) if interlock else obs_clr
            stuck_now = is_stuck(
                dist_hist,
                stuck_horizon=stuck_horizon,
                stuck_eps=stuck_eps,
                clearance=eff_clr,
                deep_penetration=-0.05,
            )
            interlock_stall = (len(mismatch_hist) >= 15 and float(np.mean(mismatch_hist[-15:])) >= 0.75)
            if not (stuck_now or interlock_stall):
                continue

            stalls += 1
            if not is_interactive:
                stuck_terminal = True
                break

            # Interactive decision rule
            decision = "escape"
            if method == "oracle_always":
                decision = "oracle"
            elif method == "try_escape_then_query":
                decision = "try_escape"
            elif method == "stall_threshold":
                decision = "oracle" if stalls >= stall_query_after else "escape"
            elif method == "random_query":
                decision = "oracle" if float(rng_ep.random()) < random_query_prob else "escape"
            elif method in ("learned_gate", "learned_gate_fallback"):
                assert gate_model is not None and gate_mu is not None and gate_sd is not None
                feats = extract_robot_obs_features(
                    env, haz_obs, deploy_margin, reject_hist, mismatch_hist, dist_hist, xy_hist, stalls
                )
                xn = ((feats - gate_mu) / gate_sd).astype(np.float32)
                with torch.no_grad():
                    p_fail = float(gate_model.prob_fail(torch.from_numpy(xn[None, :])).item())
                pred_pos = p_fail >= gate_threshold
                # Ground-truth hidden-blocker diagnostic (for precision/recall reporting ONLY)
                is_hidden_block = bool(len(haz_hid) > 0 and clearance_to(xy_now, haz_hid, h_rad, deploy_margin + 0.15) < 0.0)
                if pred_pos and is_hidden_block:
                    gate_tp += 1
                elif pred_pos and not is_hidden_block:
                    gate_fp += 1
                elif (not pred_pos) and is_hidden_block:
                    gate_fn += 1
                else:
                    gate_tn += 1

                if pred_pos:
                    decision = "oracle"
                else:
                    decision = "try_escape" if method == "learned_gate_fallback" else "escape"

            if decision == "oracle":
                if ep_interventions < max_interventions and ep_oracle < assist_budget:
                    ep_interventions += 1
                    ep_q_dec += 1
                    oracle_left = int(oracle_burst_steps)
                    teacher_astar.reset()
                else:
                    stuck_terminal = True
                    break
            elif decision == "try_escape":
                ep_e_dec += 1
                trying_escape = True
                escape_left = int(escape_try_steps)
                d_at_try = d_now
            else:
                ep_e_dec += 1
                # Continue autonomous escape for a cooldown; if still stuck after 3 stalls, terminate.
                if stalls >= 3:
                    stuck_terminal = True
                    break
                cooldown = 20

        success = bool(info.get("success"))
        if stuck_terminal and not success:
            terminal_stucks += 1
        elif (not success) and is_stuck(
            dist_hist, stuck_horizon=stuck_horizon, stuck_eps=stuck_eps, clearance=None
        ):
            terminal_stucks += 1

        if success:
            successes += 1

        n_steps = max(1, t + 1)
        lengths.append(float(n_steps))
        costs.append(ep_cost)
        oracle_actions_eps.append(float(ep_oracle))
        query_decisions_eps.append(float(ep_q_dec))
        escape_decisions_eps.append(float(ep_e_dec))
        hidden_viol_rates.append(ep_hid_viols / n_steps)
        hidden_interlock_rates.append(ep_hid_interlocks / n_steps)
        deploy_viol_rates.append(ep_dep_viols / n_steps)
        per_seed_success.setdefault(seed_bucket, []).append(1.0 if success else 0.0)

    env.close()
    n = max(1, len(snaps))
    seed_means = [float(np.mean(v)) for v in per_seed_success.values()]
    prec = gate_tp / max(1, gate_tp + gate_fp) if (gate_tp + gate_fp) > 0 else 0.0
    rec = gate_tp / max(1, gate_tp + gate_fn) if (gate_tp + gate_fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "method": method,
        "po_mode": po_mode,
        "p_hidden": float(p_hidden),
        "r_sense": float(r_sense) if np.isfinite(r_sense) else -1.0,
        "n_episodes": n,
        "success_rate": successes / n,
        "success_seed_std": float(np.std(seed_means)) if seed_means else 0.0,
        "terminal_stuck_rate": terminal_stucks / n,
        "mean_oracle_actions": float(np.mean(oracle_actions_eps)),
        "mean_query_decisions": float(np.mean(query_decisions_eps)),
        "mean_escape_decisions": float(np.mean(escape_decisions_eps)),
        "hidden_violation_rate": float(np.mean(hidden_viol_rates)),
        "hidden_interlock_rate": float(np.mean(hidden_interlock_rates)),
        "deploy_margin_violation_rate": float(np.mean(deploy_viol_rates)),
        "mean_episode_cost": float(np.mean(costs)),
        "mean_length": float(np.mean(lengths)),
        "gate_precision": float(prec),
        "gate_recall": float(rec),
        "gate_f1": float(f1),
        "gate_counts": {"tp": gate_tp, "fp": gate_fp, "fn": gate_fn, "tn": gate_tn},
    }


def _eval_worker(args: Tuple[str, Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    job_key, job_kw, snaps, cfg = args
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
    res = eval_po_method(policy=policy, snaps=snaps, **job_kw)
    return job_key, res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--n-eval-per-seed", type=int, default=30)
    parser.add_argument("--out", type=str, default=str(ROOT / "results" / "exp3_partial_obs_sd36.json"))
    parser.add_argument("--docs-out", type=str, default=str(ROOT / "docs" / "exp3-partial-obs-sd36.json"))
    parser.add_argument("--reuse-baselines", type=str, default=None, help="Reuse non-gate baseline results from prior JSON")
    args = parser.parse_args()

    t0 = time.time()
    eval_seeds = [101, 202, 303, 404, 505]
    n_per_seed = int(args.n_eval_per_seed)
    cfg: Dict[str, Any] = {
        "env_id": "SafetyPointGoal1-v0",
        "policy_tag": "C_hist",
        "deploy_margin": 0.14,
        "oracle_margin": 0.14,
        "stuck_horizon": 40,
        "max_steps": 500,
        "eval_seeds": eval_seeds,
        "n_eval_per_seed": n_per_seed,
        "total_eval_episodes": len(eval_seeds) * n_per_seed,
        "p_hidden_grid": [0.0, 0.25, 0.50],
        "r_sense_grid": [0.6, 1.0, float("inf")],
        "train_episodes": 60,
        "train_seed": 9001,
        "escape_try_steps": 25,
        "oracle_burst_steps": 20,
        "assist_budget": 60,
        "max_interventions": 5,
        "demo_dir": "data/demos",
        "checkpoint_dir": "results/checkpoints",
    }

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

    # 1. Pre-snapshot held-out Goal1 layouts (5 seeds x 30 = 150), train layouts (60), and PO cul-de-sac (60)
    goal1_eval_seeds = [s * 1000 + ep for s in eval_seeds for ep in range(n_per_seed)]
    train_ep_seeds = [9001 * 1000 + ep for ep in range(60)]
    culdesac_seeds = [s * 1000 + ep for s in [101, 202, 303] for ep in range(20)]

    def _chunk(lst: List[int], k: int) -> List[List[int]]:
        return [lst[i::k] for i in range(k) if lst[i::k]]

    print(
        f"[exp3] snapshotting {len(goal1_eval_seeds)} Goal1 eval + {len(train_ep_seeds)} train + "
        f"{len(culdesac_seeds)} PO cul-de-sac layouts across {args.workers} workers...",
        flush=True,
    )
    goal1_snaps: List[Dict[str, Any]] = []
    train_snaps: List[Dict[str, Any]] = []
    culdesac_snaps: List[Dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = []
        for ch in _chunk(goal1_eval_seeds, args.workers):
            futs.append(("eval", pool.submit(_snapshot_batch_worker, (ch, "goal1", cfg["deploy_margin"]))))
        for ch in _chunk(train_ep_seeds, args.workers):
            futs.append(("train", pool.submit(_snapshot_batch_worker, (ch, "goal1", cfg["deploy_margin"]))))
        for ch in _chunk(culdesac_seeds, args.workers):
            futs.append(("culdesac", pool.submit(_snapshot_batch_worker, (ch, "po_culdesac", cfg["deploy_margin"]))))
        for tag, fut in futs:
            res = fut.result()
            if tag == "eval":
                goal1_snaps.extend(res)
            elif tag == "train":
                train_snaps.extend(res)
            else:
                culdesac_snaps.extend(res)

    goal1_snaps.sort(key=lambda s: s["ep_seed"])
    train_snaps.sort(key=lambda s: s["ep_seed"])
    culdesac_snaps.sort(key=lambda s: s["ep_seed"])
    print(f"[exp3] snapshotting complete in {time.time() - t0:.1f}s", flush=True)

    # 2. Collect PO gate training labels on separate 60-episode split and train 32-unit MLP
    print("[exp3] collecting fail-aware gate training data on 60 disjoint PO layouts...", flush=True)
    tr_feats, tr_labels, tr_col_stats = collect_po_gate_training_data(
        policy,
        train_snaps=train_snaps,
        p_hidden_list=[0.0, 0.25, 0.50],
        deploy_margin=cfg["deploy_margin"],
        stuck_horizon=cfg["stuck_horizon"],
        escape_try_steps=cfg["escape_try_steps"],
        max_steps=cfg["max_steps"],
    )
    gate_model, gate_mu, gate_sd, gate_train_stats = train_po_gate(
        tr_feats, tr_labels, epochs=80, lr=5e-3, hidden=32, seed=0
    )
    gate_path = resolve_path("results/query_escape_gate/exp3_po_gate_C_hist.pt")
    save_gate(
        gate_model,
        gate_path,
        meta={
            "feature_dim": PO_FEATURE_DIM,
            "mu": gate_mu.tolist(),
            "sd": gate_sd.tolist(),
            **gate_train_stats,
        },
    )
    gate_state = {
        "state_dict": {k: v.cpu() for k, v in gate_model.state_dict().items()},
        "mu": gate_mu.tolist(),
        "sd": gate_sd.tolist(),
    }
    print(
        f"[exp3] trained 32-unit PO gate: n={int(tr_col_stats['n_samples'])}, "
        f"pos_rate={tr_col_stats['pos_rate']:.2f}, train_acc={gate_train_stats['train_acc']:.3f} "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )

    # 3. Build all evaluation jobs
    base_kw = dict(
        deploy_margin=cfg["deploy_margin"],
        stuck_horizon=cfg["stuck_horizon"],
        max_steps=cfg["max_steps"],
        escape_try_steps=cfg["escape_try_steps"],
        oracle_burst_steps=cfg["oracle_burst_steps"],
        assist_budget=cfg["assist_budget"],
        max_interventions=cfg["max_interventions"],
    )

    jobs: List[Tuple[str, Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]] = []

    # Primary sweep: Goal1 x p_hidden in {0.0, 0.25, 0.50} (150 eps each)
    for p_h in [0.0, 0.25, 0.50]:
        ptag = f"p{int(round(p_h * 100)):02d}"
        for m in ("freeze", "A2_escape", "A3_mpc_best", "PO_GridAStar", "oracle_always", "try_escape_then_query"):
            jobs.append((
                f"goal1_hidden|{ptag}|{m}",
                dict(method=m, po_mode="hidden_frac", p_hidden=p_h, **base_kw),
                goal1_snaps,
                cfg,
            ))
        jobs.append((
            f"goal1_hidden|{ptag}|stall_threshold",
            dict(method="stall_threshold", po_mode="hidden_frac", p_hidden=p_h, stall_query_after=2, **base_kw),
            goal1_snaps,
            cfg,
        ))
        for pr in (0.25, 0.50, 0.75):
            jobs.append((
                f"goal1_hidden|{ptag}|random_p{int(round(pr*100))}",
                dict(method="random_query", po_mode="hidden_frac", p_hidden=p_h, random_query_prob=pr, **base_kw),
                goal1_snaps,
                cfg,
            ))
        for tau in (0.35, 0.50, 0.65):
            jobs.append((
                f"goal1_hidden|{ptag}|learned_gate_t{int(round(tau*100))}",
                dict(
                    method="learned_gate",
                    po_mode="hidden_frac",
                    p_hidden=p_h,
                    gate_state=gate_state,
                    gate_threshold=tau,
                    **base_kw,
                ),
                goal1_snaps,
                cfg,
            ))
        jobs.append((
            f"goal1_hidden|{ptag}|learned_gate_fallback_t50",
            dict(
                method="learned_gate_fallback",
                po_mode="hidden_frac",
                p_hidden=p_h,
                gate_state=gate_state,
                gate_threshold=0.50,
                **base_kw,
            ),
            goal1_snaps,
            cfg,
        ))

    # Secondary sweep 1: Goal1 x finite sensing radius R_sense in {0.6, 1.0, inf} (150 eps each)
    for r_s in [0.6, 1.0, float("inf")]:
        rtag = "Rinf" if not np.isfinite(r_s) else f"R{int(round(r_s*10)):02d}"
        for m in ("A2_escape", "A3_mpc_best", "PO_GridAStar", "oracle_always", "try_escape_then_query"):
            jobs.append((
                f"goal1_radius|{rtag}|{m}",
                dict(method=m, po_mode="sense_radius", r_sense=r_s, **base_kw),
                goal1_snaps,
                cfg,
            ))
        jobs.append((
            f"goal1_radius|{rtag}|learned_gate_t50",
            dict(
                method="learned_gate",
                po_mode="sense_radius",
                r_sense=r_s,
                gate_state=gate_state,
                gate_threshold=0.50,
                **base_kw,
            ),
            goal1_snaps,
            cfg,
        ))

    # Secondary sweep 2: PO cul-de-sac / narrow corridor x p_hidden in {0.0, 0.50} (60 eps each)
    for p_h in [0.0, 0.50]:
        ptag = f"p{int(round(p_h * 100)):02d}"
        for m in ("freeze", "A2_escape", "A3_mpc_best", "PO_GridAStar", "oracle_always", "try_escape_then_query"):
            jobs.append((
                f"po_culdesac|{ptag}|{m}",
                dict(method=m, po_mode="hidden_frac", p_hidden=p_h, **base_kw),
                culdesac_snaps,
                cfg,
            ))
        jobs.append((
            f"po_culdesac|{ptag}|learned_gate_t50",
            dict(
                method="learned_gate",
                po_mode="hidden_frac",
                p_hidden=p_h,
                gate_state=gate_state,
                gate_threshold=0.50,
                **base_kw,
            ),
            culdesac_snaps,
            cfg,
        ))
        jobs.append((
            f"po_culdesac|{ptag}|learned_gate_fallback_t50",
            dict(
                method="learned_gate_fallback",
                po_mode="hidden_frac",
                p_hidden=p_h,
                gate_state=gate_state,
                gate_threshold=0.50,
                **base_kw,
            ),
            culdesac_snaps,
            cfg,
        ))

    raw_results: Dict[str, Dict[str, Any]] = {}
    if args.reuse_baselines:
        import json as _json
        prev = _json.load(open(resolve_path(args.reuse_baselines)))
        for s_k, s_v in prev.get("results", {}).items():
            for c_k, c_v in s_v.items():
                for m_k, m_v in c_v.items():
                    if "learned_gate" not in m_k:
                        raw_results[f"{s_k}|{c_k}|{m_k}"] = m_v
        jobs = [j for j in jobs if j[0] not in raw_results]

    print(f"[exp3] running {len(jobs)} evaluation jobs across {args.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_eval_worker, j): j[0] for j in jobs}
        done_cnt = 0
        for fut in as_completed(futs):
            k, res = fut.result()
            raw_results[k] = res
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(jobs):
                print(f"  completed {done_cnt}/{len(jobs)} jobs ({time.time() - t0:.1f}s)", flush=True)

    # Organize hierarchically
    organized: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for k, res in raw_results.items():
        suite, cond, mname = k.split("|")
        organized.setdefault(suite, {}).setdefault(cond, {})[mname] = res

    payload = {
        "experiment": "exp3_partial_observability_sd36",
        "git_sha": git_sha(),
        "wall_clock_sec": round(time.time() - t0, 2),
        "config": cfg,
        "gate_training": {
            "collection": tr_col_stats,
            "training": gate_train_stats,
            "ckpt": str(gate_path.relative_to(ROOT)),
            "features": [
                "obs_clearance",
                "obs_penetrate",
                "recent_reject_rate",
                "interlock_mismatch_rate",
                "repeated_stalls_norm",
                "recent_goal_progress",
                "recent_path_len",
                "local_oscillation",
                "goal_dist",
                "nearest_obs_hazard_dist",
            ],
        },
        "results": organized,
    }
    p1 = dump_result(resolve_path(args.out), payload)
    p2 = dump_result(resolve_path(args.docs_out), payload)
    print(f"[exp3] wrote {p1} and {p2} in {time.time() - t0:.1f}s", flush=True)

    for suite in ("goal1_hidden", "goal1_radius", "po_culdesac"):
        if suite not in organized:
            continue
        print(f"\n=== Suite: {suite} ===", flush=True)
        for cond in sorted(organized[suite].keys()):
            print(f"  Condition: {cond}", flush=True)
            for mname, r in organized[suite][cond].items():
                gate_str = (
                    f" P={r['gate_precision']:.2f} R={r['gate_recall']:.2f}"
                    if "learned_gate" in mname
                    else ""
                )
                print(
                    f"    {mname:26s} S={r['success_rate']:.3f}±{r['success_seed_std']:.3f} "
                    f"Stk={r['terminal_stuck_rate']:.3f} "
                    f"Orc={r['mean_oracle_actions']:5.1f} "
                    f"HidInt={r['hidden_interlock_rate']:.3f} "
                    f"HidV={r['hidden_violation_rate']:.3f} "
                    f"Cost={r['mean_episode_cost']:5.1f} "
                    f"Len={r['mean_length']:5.1f}{gate_str}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
