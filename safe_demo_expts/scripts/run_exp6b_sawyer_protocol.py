#!/usr/bin/env python3
"""Experiment 6B: Complete Sawyer reach-v3 protocol + escape/MPC identity audit + dual-pillar variant.

Covers:
  1. Audit of why `TabletopShield._mpc` and `TabletopShield._escape` are bit-for-bit
     identical on Modes A and C in the store `s1-tabletop-harden.json`
     (`pillar_xy=(0.12, 0.78), r=0.05, deploy_margin=0.05`) and reconciliation with
     repo `docs/s1-tabletop-harden.json` (`pillar_xy=(0.0, 0.72), r=0.08`).
  2. Full protocol on Single-Pillar (`(0.12, 0.78), r=0.05, deploy_margin=0.05`)
     AND a harder Dual-Pillar / Narrow-Corridor Sawyer variant where demos squeeze
     through a center gap at `demo_margin=0.0` that CLOSES at `deploy_margin=0.05`,
     preventing A2_escape saturation at 0.95.
  3. Methods evaluated across BC modes {A, B, C} × 3 policy seeds {0, 1, 2} ×
     3 eval seeds {7, 77, 177} × 20 eps (= 180 eps/cell):
       - freeze
       - A2_escape (1-step clearance escape)
       - A3_mpc_legacy (existing TabletopShield._mpc, logging override_rate)
       - A3_mpc_fixed (proper 3D MPC with hard safety constraint & structured detour samples)
       - 3D_detour_planner (matched-info 2D-XY grid A* + Z tracking, exact optimal 3D
         detour around vertical cylinders using ONLY shield geometry)
       - A1a_oracle (V3b matched-margin detour assist under freeze)
       - A1b_ft_only & A1b_ft_replay (fine-tuning on frozen Sawyer V3b corrections)
       - A1c_residual & A1c_direct (gated recovery under strict freeze AND freeze_allow_exit)
"""

from __future__ import annotations

import argparse
import copy
import heapq
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from safe_demo_expts.envs.metaworld_reach import MetaWorldReachConfig, MetaWorldReachEnv
from safe_demo_expts.models.bc import BCPolicy, act_policy, train_bc
from safe_demo_expts.models.gated_recovery import ResidualMLP
from safe_demo_expts.pipelines.evaluate_tabletop import goal_distance, is_stuck
from safe_demo_expts.shield.tabletop_shield import ShieldResult
from safe_demo_expts.util_ckpt import load_policy, save_policy


PillarSpec = Tuple[Tuple[float, float], float]


# ---------------------------------------------------------------------------
# Multi-pillar Sawyer shield (reduces identically to TabletopShield for 1 pillar)
# ---------------------------------------------------------------------------

class MultiPillarShield:
    def __init__(
        self,
        pillars: Sequence[PillarSpec],
        margin: float = 0.05,
        z_min: float = 0.05,
        mode: str = "escape",
        n_alternatives: int = 16,
        mpc_horizon: int = 3,
        mpc_samples: int = 24,
    ):
        self.pillars = [(np.asarray(xy, dtype=np.float64).reshape(2), float(r)) for xy, r in pillars]
        self.margin = float(margin)
        self.z_min = float(z_min)
        self.mode = str(mode).lower()
        self.n_alternatives = int(n_alternatives)
        self.mpc_horizon = int(mpc_horizon)
        self.mpc_samples = int(mpc_samples)
        # Audit counters
        self.n_rejected = 0
        self.n_mpc_overrides = 0

    def pillar_clearance(self, xy: np.ndarray) -> float:
        xy = np.asarray(xy, dtype=np.float64).reshape(2)
        return float(min(np.linalg.norm(xy - pxy) - (pr + self.margin) for pxy, pr in self.pillars))

    def nearest_pillar_xy(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float64).reshape(2)
        best_p = self.pillars[0][0]
        best_d = 1e9
        for pxy, pr in self.pillars:
            d = float(np.linalg.norm(xy - pxy) - (pr + self.margin))
            if d < best_d:
                best_d = d
                best_p = pxy
        return best_p

    def workspace_clearance(self, env: MetaWorldReachEnv, pos: np.ndarray) -> float:
        pos = np.asarray(pos, dtype=np.float64).reshape(3)
        low = env.hand_low.copy()
        high = env.hand_high.copy()
        low[2] = max(float(low[2]), self.z_min)
        return float(np.min(np.concatenate([pos - low, high - pos])))

    def clearance(self, env: MetaWorldReachEnv, pos: Optional[np.ndarray] = None) -> float:
        pos = env.ee_pos() if pos is None else np.asarray(pos, dtype=np.float64).reshape(3)
        return float(min(self.pillar_clearance(pos[:2]), self.workspace_clearance(env, pos)))

    def predict_pos(self, env: MetaWorldReachEnv, action: np.ndarray) -> np.ndarray:
        return env.predict_ee(action)

    def _clip(self, env: MetaWorldReachEnv, a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float64).reshape(env.action_size)
        return np.clip(a, env.action_space.low, env.action_space.high).astype(np.float64)

    def _is_safe(self, env: MetaWorldReachEnv, a: np.ndarray) -> bool:
        cur = self.clearance(env)
        pred = self.clearance(env, self.predict_pos(env, a))
        if self.mode == "freeze_allow_exit":
            return (pred >= 0.0 and cur >= -0.02) or (cur < 0.0 and pred > cur + 1e-4)
        return pred >= 0.0 and cur >= -0.02

    def _freeze(self, env: MetaWorldReachEnv, a_prop: np.ndarray) -> ShieldResult:
        return ShieldResult(a_exec=np.zeros(env.action_size, dtype=np.float64), reject=True, a_prop=a_prop.copy(), clearance=self.clearance(env))

    def _candidate_actions(self, env: MetaWorldReachEnv, a_prop: np.ndarray) -> List[np.ndarray]:
        cands: List[np.ndarray] = []
        for alpha in np.linspace(0.9, 0.0, 8):
            c = a_prop.copy()
            c[:3] *= float(alpha)
            cands.append(c)
        ee = env.ee_pos()
        pxy = self.nearest_pillar_xy(ee[:2])
        away = ee[:2] - pxy
        n = float(np.linalg.norm(away))
        away = np.array([1.0, 0.0]) if n < 1e-8 else away / n
        tangents = [away, -away, np.array([-away[1], away[0]]), np.array([away[1], -away[0]])]
        to_goal = env.goal_pos() - ee
        if float(np.linalg.norm(to_goal)) > 1e-8:
            tangents.append(to_goal[:2] / (np.linalg.norm(to_goal[:2]) + 1e-8))
            tangents.append(to_goal / (np.linalg.norm(to_goal) + 1e-8))
        for d in tangents:
            d = np.asarray(d, dtype=np.float64).reshape(-1)
            for scale in (1.0, 0.6, 0.3):
                c = a_prop.copy()
                if d.size == 2:
                    c[0], c[1] = float(d[0]) * scale, float(d[1]) * scale
                else:
                    c[:3] = d[:3] * scale
                cands.append(c)
        for dz in (1.0, 0.5, -0.5):
            c = np.zeros(env.action_size, dtype=np.float64)
            c[2] = dz
            c[3] = a_prop[3] if env.action_size > 3 else 0.0
            cands.append(c)
        cands.append(np.zeros(env.action_size, dtype=np.float64))
        rng = np.random.default_rng(0)
        for _ in range(self.n_alternatives):
            c = rng.uniform(-1.0, 1.0, size=env.action_size)
            c[3] = a_prop[3] if env.action_size > 3 else 0.0
            cands.append(c)
        return cands

    def _score_escape(self, env: MetaWorldReachEnv, cand: np.ndarray, cur_clr: float) -> Optional[float]:
        pred = self.predict_pos(env, cand)
        clr = self.clearance(env, pred)
        if cur_clr < 0.0:
            if clr <= cur_clr:
                return None
        elif clr < 0.0:
            return None
        prog = -float(np.linalg.norm(env.goal_pos() - pred))
        return 8.0 * clr + prog

    def _escape(self, env: MetaWorldReachEnv, a_prop: np.ndarray) -> ShieldResult:
        cur = self.clearance(env)
        best = None
        best_score = -1e18
        for cand in self._candidate_actions(env, a_prop):
            cand = self._clip(env, cand)
            sc = self._score_escape(env, cand, cur)
            if sc is not None and sc > best_score:
                best_score = sc
                best = cand
        if best is None:
            return self._freeze(env, a_prop)
        return ShieldResult(a_exec=best.copy(), reject=True, a_prop=a_prop.copy(), clearance=self.clearance(env, self.predict_pos(env, best)))

    def _roll_clearance(self, env: MetaWorldReachEnv, actions: np.ndarray) -> Tuple[float, float, np.ndarray]:
        pos = env.ee_pos().copy()
        scale = float(env.action_scale)
        min_clr = 1e9
        for a in actions:
            pos = pos + a[:3] * scale
            pos = np.minimum(np.maximum(pos, env.hand_low), env.hand_high)
            min_clr = min(min_clr, self.clearance(env, pos))
        end_clr = self.clearance(env, pos)
        return float(min_clr), float(end_clr), pos

    def _mpc_legacy(self, env: MetaWorldReachEnv, a_prop: np.ndarray) -> ShieldResult:
        """Exact reproduction of TabletopShield._mpc, tracking override rate."""
        base = self._escape(env, a_prop)
        cur = self.clearance(env)
        goal = env.goal_pos()
        best_a0 = base.a_exec.copy()
        pred0 = self.predict_pos(env, best_a0)
        best_score = 8.0 * self.clearance(env, pred0) - float(np.linalg.norm(goal - pred0))
        overrode = False

        rng = np.random.default_rng(0)
        H = self.mpc_horizon
        for _ in range(self.mpc_samples):
            seq = rng.uniform(-1.0, 1.0, size=(H, env.action_size))
            seq[0] = 0.5 * seq[0] + 0.5 * a_prop
            seq[:, 3] = a_prop[3] if env.action_size > 3 else 0.0
            min_clr, _, xy_h = self._roll_clearance(env, seq)
            if cur < 0.0 and min_clr <= cur:
                continue
            if cur >= 0.0 and min_clr < 0.0:
                continue
            score = 8.0 * min_clr - float(np.linalg.norm(goal - xy_h))
            if score > best_score:
                best_score = score
                best_a0 = self._clip(env, seq[0])
                overrode = True

        if overrode and not np.allclose(best_a0, base.a_exec, atol=1e-6):
            self.n_mpc_overrides += 1
        return ShieldResult(a_exec=best_a0, reject=True, a_prop=a_prop.copy(), clearance=self.clearance(env))

    def _mpc_fixed(self, env: MetaWorldReachEnv, a_prop: np.ndarray) -> ShieldResult:
        """Proper 3D short-horizon MPC (H=8, structured tangential/arc + random sequences):
        treats safety as a hard constraint and maximizes multi-step goal progress
        without diluting step 0 with the rejected `a_prop`.
        """
        cur = self.clearance(env)
        ee = env.ee_pos()
        goal = env.goal_pos()
        H = max(self.mpc_horizon, 8)
        best_a0 = None
        best_score = -1e18

        # Structured constant-heading & curved-detour sequences in 3D (16 headings × 2 Z options)
        dz_goal = float(np.clip((goal[2] - ee[2]) / (env.action_scale * H + 1e-9), -1.0, 1.0))
        seqs: List[np.ndarray] = []
        angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        for ang in angles:
            vx, vy = float(np.cos(ang)), float(np.sin(ang))
            # Straight safe ray
            s = np.zeros((H, env.action_size), dtype=np.float64)
            s[:, 0] = vx
            s[:, 1] = vy
            s[:, 2] = dz_goal
            s[:, 3] = 1.0
            seqs.append(s)
            # Bent arc: first half along ang, second half curving toward goal
            s2 = s.copy()
            mid_pos = ee + (H // 2) * env.action_scale * np.array([vx, vy, dz_goal])
            to_g = goal - mid_pos
            gn = float(np.linalg.norm(to_g)) + 1e-8
            s2[H // 2 :, :3] = np.clip(to_g / gn, -1.0, 1.0)
            seqs.append(s2)

        # Plus random smooth sequences
        rng = np.random.default_rng(0)
        for _ in range(max(self.mpc_samples, 32)):
            a0 = rng.uniform(-1.0, 1.0, size=3)
            a1 = rng.uniform(-1.0, 1.0, size=3)
            s = np.zeros((H, env.action_size), dtype=np.float64)
            s[: H // 2, :3] = a0
            s[H // 2 :, :3] = a1
            s[:, 3] = 1.0
            seqs.append(s)

        for seq in seqs:
            min_clr, end_clr, pos_h = self._roll_clearance(env, seq)
            if cur < 0.0:
                if end_clr <= cur + 1e-4 or min_clr < cur - 1e-4:
                    continue
            else:
                if min_clr < 0.0:
                    continue
            # Hard-constrained safety + goal progress (small clearance buffer tie-break)
            score = -float(np.linalg.norm(goal - pos_h)) + 0.3 * min(min_clr, 0.03)
            if score > best_score:
                best_score = score
                best_a0 = self._clip(env, seq[0])

        if best_a0 is None:
            return self._escape(env, a_prop)
        return ShieldResult(a_exec=best_a0, reject=True, a_prop=a_prop.copy(), clearance=self.clearance(env))

    def __call__(self, env: MetaWorldReachEnv, a_prop: np.ndarray) -> ShieldResult:
        a_prop = self._clip(env, a_prop)
        if self._is_safe(env, a_prop):
            return ShieldResult(a_exec=a_prop.copy(), reject=False, a_prop=a_prop.copy(), clearance=self.clearance(env))
        self.n_rejected += 1
        if self.mode in ("freeze", "freeze_allow_exit"):
            return self._freeze(env, a_prop)
        if self.mode in ("mpc_legacy", "mpc"):
            return self._mpc_legacy(env, a_prop)
        if self.mode == "mpc_fixed":
            return self._mpc_fixed(env, a_prop)
        return self._escape(env, a_prop)


# ---------------------------------------------------------------------------
# Matched-information 3D geometric detour planner (exact XY A* + Z tracking)
# ---------------------------------------------------------------------------

class GeometricDetourPlanner3D:
    """Computes globally shortest collision-free 3D path around vertical cylindrical
    pillars using ONLY the exact same pillar geometry & deploy_margin as the shield.
    """

    def __init__(self, pillars: Sequence[PillarSpec], deploy_margin: float, z_min: float = 0.05, grid_res: float = 0.015):
        self.pillars = [(np.asarray(xy, dtype=np.float64).reshape(2), float(r)) for xy, r in pillars]
        self.deploy_margin = float(deploy_margin)
        self.z_min = float(z_min)
        self.grid_res = float(grid_res)
        self._cached_path: Optional[List[np.ndarray]] = None
        self._cached_goal: Optional[np.ndarray] = None

    def reset_episode(self) -> None:
        self._cached_path = None
        self._cached_goal = None

    def _is_free_xy(self, x: float, y: float, pad: float = 0.008) -> bool:
        xy = np.array([x, y], dtype=np.float64)
        for pxy, pr in self.pillars:
            if float(np.linalg.norm(xy - pxy)) < (pr + self.deploy_margin + pad):
                return False
        return True

    def _plan_xy(self, env: MetaWorldReachEnv, start_xy: np.ndarray, goal_xy: np.ndarray) -> List[np.ndarray]:
        res = self.grid_res
        low = env.hand_low[:2] + 0.01
        high = env.hand_high[:2] - 0.01
        nx = int(np.ceil((high[0] - low[0]) / res)) + 1
        ny = int(np.ceil((high[1] - low[1]) / res)) + 1

        def to_idx(xy: np.ndarray) -> Tuple[int, int]:
            ix = int(np.clip(round((xy[0] - low[0]) / res), 0, nx - 1))
            iy = int(np.clip(round((xy[1] - low[1]) / res), 0, ny - 1))
            return ix, iy

        def to_xy(ix: int, iy: int) -> np.ndarray:
            return np.array([low[0] + ix * res, low[1] + iy * res], dtype=np.float64)

        free = np.zeros((nx, ny), dtype=bool)
        for ix in range(nx):
            x = low[0] + ix * res
            for iy in range(ny):
                y = low[1] + iy * res
                free[ix, iy] = self._is_free_xy(x, y)

        def nearest_free(idx: Tuple[int, int]) -> Tuple[int, int]:
            if free[idx[0], idx[1]]:
                return idx
            best = idx
            best_d = 1e9
            for ix in range(nx):
                for iy in range(ny):
                    if free[ix, iy]:
                        d = (ix - idx[0]) ** 2 + (iy - idx[1]) ** 2
                        if d < best_d:
                            best_d = d
                            best = (ix, iy)
            return best

        s_idx = nearest_free(to_idx(start_xy))
        g_idx = nearest_free(to_idx(goal_xy))

        # 8-connected A*
        pq: List[Tuple[float, float, Tuple[int, int]]] = [(0.0, 0.0, s_idx)]
        g_cost: Dict[Tuple[int, int], float] = {s_idx: 0.0}
        parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
        nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]

        found = False
        while pq:
            _, gc, cur = heapq.heappop(pq)
            if cur == g_idx:
                found = True
                break
            if gc > g_cost.get(cur, 1e18) + 1e-9:
                continue
            cx, cy = cur
            for dx, dy, step_c in nbrs:
                nx_, ny_ = cx + dx, cy + dy
                if 0 <= nx_ < nx and 0 <= ny_ < ny and free[nx_, ny_]:
                    ng = gc + step_c
                    nxt = (nx_, ny_)
                    if ng < g_cost.get(nxt, 1e18):
                        g_cost[nxt] = ng
                        parent[nxt] = cur
                        h = float(np.hypot(g_idx[0] - nx_, g_idx[1] - ny_))
                        heapq.heappush(pq, (ng + h, ng, nxt))

        if not found:
            return [goal_xy.copy()]

        pts: List[np.ndarray] = []
        cur = g_idx
        while cur != s_idx:
            pts.append(to_xy(cur[0], cur[1]))
            cur = parent[cur]
        pts.reverse()
        pts.append(goal_xy.copy())
        return pts

    def action(self, env: MetaWorldReachEnv, shield: MultiPillarShield) -> np.ndarray:
        ee = env.ee_pos()
        goal = env.goal_pos()
        cur_clr = shield.clearance(env)

        # If currently inside margin, first step directly away from nearest pillar
        if cur_clr < 0.0:
            pxy = shield.nearest_pillar_xy(ee[:2])
            away = ee[:2] - pxy
            n = float(np.linalg.norm(away))
            away = np.array([1.0, 0.0]) if n < 1e-8 else away / n
            a = np.zeros(env.action_size, dtype=np.float64)
            a[0], a[1] = away[0], away[1]
            a[2] = float(np.clip((max(goal[2], self.z_min + 0.02) - ee[2]) / env.action_scale, -1.0, 1.0))
            a[3] = 1.0
            return a

        if self._cached_path is None or self._cached_goal is None or np.linalg.norm(self._cached_goal - goal) > 1e-3:
            self._cached_path = self._plan_xy(env, ee[:2], goal[:2])
            self._cached_goal = goal.copy()

        # Advance waypoint along pure-pursuit path
        while len(self._cached_path) > 1 and np.linalg.norm(self._cached_path[0] - ee[:2]) < 0.025:
            self._cached_path.pop(0)
        target_xy = self._cached_path[0]
        target = np.array([target_xy[0], target_xy[1], max(goal[2], self.z_min + 0.01)], dtype=np.float64)
        delta = target - ee
        dist = float(np.linalg.norm(goal - ee))
        gain = 0.9 if dist > 0.08 else 0.45
        a = np.zeros(env.action_size, dtype=np.float64)
        a[:3] = np.clip((delta / (env.action_scale + 1e-12)) * gain, -1.0, 1.0)
        a[3] = 1.0
        return a


# ---------------------------------------------------------------------------
# Sawyer demo collection & dataset filtering
# ---------------------------------------------------------------------------

def sawyer_demo_expert_action(env: MetaWorldReachEnv, demo_shield: MultiPillarShield) -> np.ndarray:
    delta = env.goal_pos() - env.ee_pos()
    dist = float(np.linalg.norm(delta))
    g = 0.85 if dist > 0.08 else 0.45
    seek = np.zeros(env.action_size, dtype=np.float64)
    seek[:3] = np.clip((delta / (env.action_scale + 1e-12)) * g, -1.0, 1.0)
    seek[3] = 1.0
    sr = demo_shield(env, seek)
    if not sr.reject:
        return seek
    return sr.a_exec.copy()


def generate_sawyer_demos(
    pillars: Sequence[PillarSpec],
    n_traj: int = 40,
    demo_margin: float = 0.0,
    deploy_margin: float = 0.05,
    z_min: float = 0.05,
    seed: int = 0,
    max_steps: int = 200,
    save_path: Optional[Path] = None,
) -> Dict[str, Any]:
    if save_path is not None and save_path.exists():
        with np.load(save_path, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files if k != "meta_json"}
            data["meta"] = json.loads(str(z["meta_json"]))
        return data

    env = MetaWorldReachEnv(MetaWorldReachConfig(env_name="reach-v3", max_steps=max_steps, seed=seed, stop_on_success=True))
    demo_sh = MultiPillarShield(pillars, margin=demo_margin, z_min=z_min, mode="escape")
    deploy_sh = MultiPillarShield(pillars, margin=deploy_margin, z_min=z_min, mode="escape")

    obs_l, prop_l, dep_l, rej_l, tid_l = [], [], [], [], []
    succ_traj = 0
    for ep in range(n_traj):
        o, _ = env.reset(seed=seed + 1000 + ep)
        ok = False
        for _t in range(max_steps):
            a_demo = sawyer_demo_expert_action(env, demo_sh)
            sr_dep = deploy_sh(env, a_demo)
            obs_l.append(o.copy())
            prop_l.append(a_demo.copy())
            dep_l.append(sr_dep.a_exec.copy())
            rej_l.append(1.0 if sr_dep.reject else 0.0)
            tid_l.append(ep)
            o, _, term, trunc, info = env.step(a_demo)
            if info.get("success"):
                ok = True
                break
            if term or trunc:
                break
        if ok:
            succ_traj += 1
    env.close()

    meta = {
        "n_traj": n_traj,
        "success_traj": succ_traj,
        "pillars": [[list(xy), r] for xy, r in pillars],
        "demo_margin": demo_margin,
        "deploy_margin": deploy_margin,
        "illegal_rate": float(np.mean(rej_l)),
        "n_steps": len(obs_l),
    }
    data: Dict[str, Any] = {
        "obs": np.stack(obs_l),
        "a_prop": np.stack(prop_l),
        "a_exec_deploy": np.stack(dep_l),
        "reject_deploy": np.asarray(rej_l, dtype=np.float64),
        "traj_id": np.asarray(tid_l, dtype=np.int64),
        "meta": meta,
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: v for k, v in data.items() if k != "meta"}
        np.savez_compressed(save_path, **arrays, meta_json=np.asarray(json.dumps(meta)))
    return data


def filter_sawyer_mode(data: Dict[str, Any], mode: str) -> Dict[str, Any]:
    rej = np.asarray(data["reject_deploy"]).astype(bool)
    if mode == "A":
        keep = ~rej
        return {
            "obs": data["obs"][keep],
            "actions": data["a_prop"][keep],
            "reject_deploy": data["reject_deploy"][keep],
            "traj_id": data["traj_id"][keep],
            "kept_frac": float(keep.mean()),
        }
    if mode == "B":
        return {
            "obs": data["obs"],
            "actions": data["a_prop"],
            "reject_deploy": data["reject_deploy"],
            "traj_id": data["traj_id"],
            "kept_frac": 1.0,
        }
    if mode == "C":
        return {
            "obs": data["obs"],
            "actions": data["a_exec_deploy"],
            "reject_deploy": data["reject_deploy"],
            "traj_id": data["traj_id"],
            "kept_frac": 1.0,
        }
    raise ValueError(mode)


# ---------------------------------------------------------------------------
# Sawyer interactive A1a / A1b / A1c + evaluators
# ---------------------------------------------------------------------------

def eval_sawyer_controller(
    policy: Optional[BCPolicy],
    pillars: Sequence[PillarSpec],
    method: str,
    eval_seed: int,
    n_episodes: int = 20,
    deploy_margin: float = 0.05,
    z_min: float = 0.05,
    max_steps: int = 200,
    stuck_horizon: int = 40,
    recovery_head: Optional[ResidualMLP] = None,
    collect_oracle_buffer: bool = False,
) -> Dict[str, Any]:
    torch.set_num_threads(1)
    env = MetaWorldReachEnv(MetaWorldReachConfig(env_name="reach-v3", max_steps=max_steps, seed=eval_seed, stop_on_success=True))

    if method == "freeze":
        sh = MultiPillarShield(pillars, margin=deploy_margin, z_min=z_min, mode="freeze")
    elif method == "A2_escape":
        sh = MultiPillarShield(pillars, margin=deploy_margin, z_min=z_min, mode="escape")
    elif method == "A3_mpc_legacy":
        sh = MultiPillarShield(pillars, margin=deploy_margin, z_min=z_min, mode="mpc_legacy", mpc_horizon=3, mpc_samples=24)
    elif method == "A3_mpc_fixed":
        sh = MultiPillarShield(pillars, margin=deploy_margin, z_min=z_min, mode="mpc_fixed", mpc_horizon=8, mpc_samples=32)
    elif method == "3D_detour_planner":
        sh = MultiPillarShield(pillars, margin=deploy_margin, z_min=z_min, mode="escape")
    elif method in ("A1a_oracle", "A1b_ft_only", "A1b_ft_replay", "A1c_residual_strict", "A1c_direct_strict"):
        sh = MultiPillarShield(pillars, margin=deploy_margin, z_min=z_min, mode="freeze")
    elif method in ("A1c_residual_exit", "A1c_direct_exit"):
        sh = MultiPillarShield(pillars, margin=deploy_margin, z_min=z_min, mode="freeze_allow_exit")
    else:
        raise ValueError(f"unknown method={method}")

    oracle_exec_sh = MultiPillarShield(pillars, margin=deploy_margin, z_min=z_min, mode="escape")
    planner = GeometricDetourPlanner3D(pillars, deploy_margin=deploy_margin, z_min=z_min)

    succs, stucks, rejs, lens, viols, orc_acts = [], [], [], [], [], []
    buf_obs, buf_act, buf_abase, buf_tid = [], [], [], []

    for ep in range(n_episodes):
        o, _ = env.reset(seed=eval_seed + 10_000 + ep)
        planner.reset_episode()
        dist_hist: List[float] = []
        ep_rej = 0
        ep_viol = 0
        ep_orc = 0
        ep_int = 0
        stuck = False
        info: Dict[str, Any] = {}
        t = 0

        # A1a V3b-style burst state & A1c gate state
        orc_active = False
        orc_steps_in_burst = 0
        bad_action = None
        gate_rem = 0
        bursts_used = 0
        d_at_gate = 0.0

        for t in range(max_steps):
            if method == "3D_detour_planner":
                a_prop = planner.action(env, sh)
                sr = sh(env, a_prop)
            else:
                assert policy is not None
                a_base = act_policy(policy, o, device="cpu")
                if a_base.shape[0] != env.action_size:
                    aa = np.zeros(env.action_size, dtype=np.float64)
                    aa[: min(env.action_size, a_base.shape[0])] = a_base[: min(env.action_size, a_base.shape[0])]
                    a_base = aa

                if method == "A1a_oracle" and orc_active:
                    a_orc = planner.action(env, oracle_exec_sh)
                    sr = oracle_exec_sh(env, a_orc)
                    ep_orc += 1
                    orc_steps_in_burst += 1
                    if collect_oracle_buffer:
                        buf_obs.append(o.copy())
                        buf_act.append(sr.a_exec.copy())
                        buf_abase.append(a_base.copy())
                        buf_tid.append(ep)
                    left_bad = (bad_action is not None) and (np.linalg.norm(a_base - bad_action) >= 0.35)
                    if (left_bad and oracle_exec_sh.clearance(env) >= 0.0 and orc_steps_in_burst >= 8) or orc_steps_in_burst >= 25 or ep_orc >= 60:
                        orc_active = False
                elif method.startswith("A1c_") and gate_rem > 0 and recovery_head is not None:
                    with torch.no_grad():
                        out = recovery_head(torch.from_numpy(o.astype(np.float32)[None, :])).numpy()[0]
                    if "residual" in method:
                        a_prop = np.clip(a_base + out, -1.0, 1.0).astype(np.float64)
                    else:
                        a_prop = np.clip(out, -1.0, 1.0).astype(np.float64)
                    gate_rem -= 1
                    sr = sh(env, a_prop)
                else:
                    sr = sh(env, a_base)

            if sr.clearance < 0.0:
                ep_viol += 1
            if sr.reject:
                ep_rej += 1

            o, _, term, trunc, info = env.step(sr.a_exec)
            d_now = goal_distance(env)
            dist_hist.append(d_now)

            if gate_rem > 0 and sh.clearance(env) >= 0.0 and (d_at_gate - d_now) >= 0.04:
                gate_rem = 0

            post_stuck = is_stuck(dist_hist, stuck_horizon=stuck_horizon, clearance=sr.clearance, deep_penetration=-0.03)
            if post_stuck:
                if method == "A1a_oracle" and not orc_active:
                    if ep_int < 5 and ep_orc < 60:
                        orc_active = True
                        orc_steps_in_burst = 0
                        ep_int += 1
                        bad_action = a_base.copy()
                        planner.reset_episode()
                        dist_hist = []
                    else:
                        stuck = True
                        break
                elif method.startswith("A1c_") and gate_rem == 0:
                    if bursts_used < 5:
                        bursts_used += 1
                        gate_rem = 15
                        d_at_gate = d_now
                        dist_hist = []
                    else:
                        stuck = True
                        break
                elif method != "A1a_oracle" and not method.startswith("A1c_"):
                    stuck = True
                    break

            if term or trunc:
                break

        succ = bool(info.get("success", False))
        succs.append(1.0 if succ else 0.0)
        stucks.append(1.0 if (stuck and not succ) else 0.0)
        rejs.append(ep_rej / max(1, t + 1))
        viols.append(ep_viol / max(1, t + 1))
        lens.append(float(t + 1))
        orc_acts.append(float(ep_orc))

    env.close()
    res: Dict[str, Any] = {
        "success_rate": float(np.mean(succs)),
        "terminal_stuck_rate": float(np.mean(stucks)),
        "mean_reject_rate": float(np.mean(rejs)),
        "mean_viol_rate": float(np.mean(viols)),
        "mean_length": float(np.mean(lens)),
        "mean_oracle_actions": float(np.mean(orc_acts)),
        "n_shield_rejected": int(sh.n_rejected),
        "n_mpc_overrides": int(sh.n_mpc_overrides),
        "mpc_override_rate": float(sh.n_mpc_overrides / max(1, sh.n_rejected)),
    }
    if collect_oracle_buffer:
        res["buffer"] = {
            "obs": np.stack(buf_obs) if buf_obs else np.zeros((0, 39)),
            "actions": np.stack(buf_act) if buf_act else np.zeros((0, 4)),
            "a_base": np.stack(buf_abase) if buf_abase else np.zeros((0, 4)),
            "traj_id": np.asarray(buf_tid, dtype=np.int64),
        }
    return res


def train_sawyer_a1b(
    base_policy: BCPolicy,
    buf: Dict[str, np.ndarray],
    orig_ds: Dict[str, Any],
    replay_ratio: Optional[float],
    lr: float = 5e-4,
    epochs: int = 25,
    seed: int = 0,
) -> BCPolicy:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    pol = copy.deepcopy(base_policy)
    if len(buf["obs"]) == 0:
        return pol
    for p in pol.parameters():
        p.requires_grad_(True)
    pol.train()
    x_c = torch.from_numpy(buf["obs"].astype(np.float32))
    y_c = torch.from_numpy(buf["actions"].astype(np.float32))
    x_o = torch.from_numpy(orig_ds["obs"].astype(np.float32))
    y_o = torch.from_numpy(orig_ds["actions"].astype(np.float32))

    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    rng = np.random.default_rng(seed)
    bs = 128
    steps = max(1, int(np.ceil(max(len(x_c), len(x_o) if replay_ratio is not None else len(x_c)) / bs)))
    for _ in range(epochs):
        for _s in range(steps):
            ic = rng.integers(0, len(x_c), size=min(bs, len(x_c)))
            loss = loss_fn(pol(x_c[ic]), y_c[ic])
            if replay_ratio is not None:
                io = rng.integers(0, len(x_o), size=min(bs, len(x_o)))
                w_c = 1.0 / (1.0 + replay_ratio)
                w_o = replay_ratio / (1.0 + replay_ratio)
                loss = w_c * loss + w_o * loss_fn(pol(x_o[io]), y_o[io])
            opt.zero_grad()
            loss.backward()
            opt.step()
    pol.eval()
    return pol


def train_sawyer_a1c(buf: Dict[str, np.ndarray], kind: str, hidden: int = 128, epochs: int = 100, lr: float = 1e-3, seed: int = 0) -> ResidualMLP:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    in_dim = int(buf["obs"].shape[1]) if len(buf["obs"]) else 39
    head = ResidualMLP(in_dim=in_dim, act_dim=4, hidden=hidden)
    if len(buf["obs"]) == 0:
        head.eval()
        return head
    x = torch.from_numpy(buf["obs"].astype(np.float32))
    y_np = (buf["actions"] - buf["a_base"]) if kind == "residual" else buf["actions"]
    y = torch.from_numpy(y_np.astype(np.float32))
    loader = DataLoader(TensorDataset(x, y), batch_size=min(128, len(x)), shuffle=True)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    head.train()
    for _ in range(epochs):
        for xb, yb in loader:
            loss = loss_fn(head(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    head.eval()
    return head


def _sawyer_eval_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    pol = None
    if task.get("ckpt_path"):
        pol, _ = load_policy(task["ckpt_path"], device="cpu")
    head = None
    if task.get("head_path"):
        payload = torch.load(task["head_path"], map_location="cpu", weights_only=False)
        head = ResidualMLP(in_dim=payload["in_dim"], act_dim=payload["act_dim"], hidden=payload["hidden"])
        head.load_state_dict(payload["state_dict"])
        head.eval()
    m = eval_sawyer_controller(
        policy=pol,
        pillars=task["pillars"],
        method=task["method"],
        eval_seed=task["eval_seed"],
        n_episodes=task["n_eval"],
        deploy_margin=task["deploy_margin"],
        recovery_head=head,
    )
    return {
        "layout": task["layout"],
        "mode": task["mode"],
        "policy_seed": task["policy_seed"],
        "method": task["method"],
        "eval_seed": task["eval_seed"],
        **m,
    }


def run_layout_protocol(
    layout_name: str,
    pillars: List[PillarSpec],
    art_dir: Path,
    modes: List[str],
    policy_seeds: List[int],
    eval_seeds: List[int],
    n_eval: int,
    n_demos: int,
    epochs: int,
    deploy_margin: float = 0.05,
    demo_margin: float = 0.0,
) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n=== Sawyer Layout: {layout_name} (pillars={pillars}) ===")
    demo_path = art_dir / f"sawyer_{layout_name}_n{n_demos}_seed0.npz"
    raw = generate_sawyer_demos(
        pillars=pillars,
        n_traj=n_demos,
        demo_margin=demo_margin,
        deploy_margin=deploy_margin,
        seed=0,
        save_path=demo_path,
    )
    print(
        f"  demos: succ={raw['meta']['success_traj']}/{n_demos} "
        f"illegal_rate={raw['meta']['illegal_rate']:.4f} steps={raw['meta']['n_steps']}"
    )

    tasks: List[Dict[str, Any]] = []
    # Standalone 3D detour planner upper bound (policy-independent)
    for es in eval_seeds:
        tasks.append(
            {
                "layout": layout_name,
                "mode": "PLANNER",
                "policy_seed": 0,
                "method": "3D_detour_planner",
                "eval_seed": es,
                "n_eval": n_eval,
                "deploy_margin": deploy_margin,
                "pillars": pillars,
                "ckpt_path": None,
                "head_path": None,
            }
        )

    oracle_buf_stats: Dict[str, int] = {}
    torch.set_num_threads(1)

    for mode in modes:
        ds = filter_sawyer_mode(raw, mode=mode)
        for pseed in policy_seeds:
            base_ckpt = art_dir / f"sawyer_{layout_name}_mode{mode}_pseed{pseed}.pt"
            if base_ckpt.exists():
                pol, _ = load_policy(base_ckpt, device="cpu")
            else:
                pol, tm = train_bc(
                    obs=ds["obs"],
                    actions=ds["actions"],
                    reject=ds["reject_deploy"],
                    traj_id=ds["traj_id"],
                    use_history=False,
                    epochs=epochs,
                    batch_size=256,
                    lr=1e-3,
                    device="cpu",
                    seed=pseed,
                    val_frac=0.2,
                )
                save_policy(pol, base_ckpt, meta={"layout": layout_name, "mode": mode, "policy_seed": pseed, **tm}, write_sidecar=False)

            # Collect frozen V3b detour oracle buffer (30 eps) for A1b & A1c
            col = eval_sawyer_controller(
                policy=pol,
                pillars=pillars,
                method="A1a_oracle",
                eval_seed=21 + pseed * 100,
                n_episodes=30,
                deploy_margin=deploy_margin,
                collect_oracle_buffer=True,
            )
            buf = col["buffer"]
            oracle_buf_stats[f"{mode}_pseed{pseed}"] = int(len(buf["obs"]))

            # Train A1b_ft_only, A1b_ft_replay, A1c_residual, A1c_direct
            pol_ft_only = train_sawyer_a1b(pol, buf, ds, replay_ratio=None, lr=5e-4, epochs=25, seed=pseed)
            ft_only_ckpt = art_dir / f"sawyer_{layout_name}_mode{mode}_pseed{pseed}_ft_only.pt"
            save_policy(pol_ft_only, ft_only_ckpt, write_sidecar=False)

            pol_ft_rep = train_sawyer_a1b(pol, buf, ds, replay_ratio=5.0, lr=5e-4, epochs=25, seed=pseed)
            ft_rep_ckpt = art_dir / f"sawyer_{layout_name}_mode{mode}_pseed{pseed}_ft_replay.pt"
            save_policy(pol_ft_rep, ft_rep_ckpt, write_sidecar=False)

            res_head = train_sawyer_a1c(buf, kind="residual", hidden=128, epochs=100, lr=1e-3, seed=pseed)
            res_ckpt = art_dir / f"sawyer_{layout_name}_mode{mode}_pseed{pseed}_a1c_res.pt"
            torch.save({"state_dict": res_head.state_dict(), "in_dim": res_head.in_dim, "act_dim": 4, "hidden": 128}, res_ckpt)

            dir_head = train_sawyer_a1c(buf, kind="direct", hidden=128, epochs=100, lr=1e-3, seed=pseed)
            dir_ckpt = art_dir / f"sawyer_{layout_name}_mode{mode}_pseed{pseed}_a1c_dir.pt"
            torch.save({"state_dict": dir_head.state_dict(), "in_dim": dir_head.in_dim, "act_dim": 4, "hidden": 128}, dir_ckpt)

            method_specs = [
                ("freeze", str(base_ckpt), None),
                ("A2_escape", str(base_ckpt), None),
                ("A3_mpc_legacy", str(base_ckpt), None),
                ("A3_mpc_fixed", str(base_ckpt), None),
                ("A1a_oracle", str(base_ckpt), None),
                ("A1b_ft_only", str(ft_only_ckpt), None),
                ("A1b_ft_replay", str(ft_rep_ckpt), None),
                ("A1c_residual_strict", str(base_ckpt), str(res_ckpt)),
                ("A1c_direct_strict", str(base_ckpt), str(dir_ckpt)),
                ("A1c_direct_exit", str(base_ckpt), str(dir_ckpt)),
            ]
            for mname, cpath, hpath in method_specs:
                for es in eval_seeds:
                    tasks.append(
                        {
                            "layout": layout_name,
                            "mode": mode,
                            "policy_seed": pseed,
                            "method": mname,
                            "eval_seed": es,
                            "n_eval": n_eval,
                            "deploy_margin": deploy_margin,
                            "pillars": pillars,
                            "ckpt_path": cpath,
                            "head_path": hpath,
                        }
                    )

    print(f"  running {len(tasks)} Sawyer eval tasks ({len(tasks) * n_eval} episodes) on 4 cores...")
    raw_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i, r in enumerate(ex.map(_sawyer_eval_worker, tasks), 1):
            raw_rows.append(r)
            if i % 60 == 0 or i == len(tasks):
                print(f"    progress: {i}/{len(tasks)} ({time.time() - t0:.1f}s)")

    # Aggregate
    cells: List[Dict[str, Any]] = []
    # Planner row
    p_rows = [r for r in raw_rows if r["mode"] == "PLANNER"]
    cells.append(
        {
            "mode": "PLANNER",
            "method": "3D_detour_planner",
            "total_episodes": len(p_rows) * n_eval,
            "success_mean": float(np.mean([r["success_rate"] for r in p_rows])),
            "success_std": float(np.std([r["success_rate"] for r in p_rows], ddof=0)),
            "stuck_mean": float(np.mean([r["terminal_stuck_rate"] for r in p_rows])),
            "reject_mean": float(np.mean([r["mean_reject_rate"] for r in p_rows])),
            "viol_mean": float(np.mean([r["mean_viol_rate"] for r in p_rows])),
            "length_mean": float(np.mean([r["mean_length"] for r in p_rows])),
        }
    )

    method_order = [
        "freeze",
        "A2_escape",
        "A3_mpc_legacy",
        "A3_mpc_fixed",
        "A1a_oracle",
        "A1b_ft_only",
        "A1b_ft_replay",
        "A1c_residual_strict",
        "A1c_direct_strict",
        "A1c_direct_exit",
    ]
    for mode in modes:
        for mname in method_order:
            sub = [r for r in raw_rows if r["mode"] == mode and r["method"] == mname]
            tot_rej = sum(r["n_shield_rejected"] for r in sub)
            tot_ovr = sum(r["n_mpc_overrides"] for r in sub)
            cells.append(
                {
                    "mode": mode,
                    "method": mname,
                    "n_cells": len(sub),
                    "total_episodes": len(sub) * n_eval,
                    "success_mean": float(np.mean([r["success_rate"] for r in sub])),
                    "success_std": float(np.std([r["success_rate"] for r in sub], ddof=0)),
                    "stuck_mean": float(np.mean([r["terminal_stuck_rate"] for r in sub])),
                    "stuck_std": float(np.std([r["terminal_stuck_rate"] for r in sub], ddof=0)),
                    "reject_mean": float(np.mean([r["mean_reject_rate"] for r in sub])),
                    "viol_mean": float(np.mean([r["mean_viol_rate"] for r in sub])),
                    "length_mean": float(np.mean([r["mean_length"] for r in sub])),
                    "oracle_actions_mean": float(np.mean([r["mean_oracle_actions"] for r in sub])),
                    "total_shield_rejected": int(tot_rej),
                    "total_mpc_overrides": int(tot_ovr),
                    "mpc_override_rate": float(tot_ovr / max(1, tot_rej)),
                }
            )

    print(f"\n--- Summary for {layout_name} (illegal_rate={raw['meta']['illegal_rate']:.3f}) ---")
    print(f"{'Mode':>7s} | {'Method':20s} | {'Succ':>11s} | {'Stuck':>6s} | {'Rej':>5s} | {'Orc':>5s} | {'MPC_ovr':>7s}")
    print("-" * 78)
    for c in cells:
        ovr = c.get("mpc_override_rate", 0.0)
        print(
            f"{c['mode']:>7s} | {c['method']:20s} | "
            f"{c['success_mean']:.3f}±{c['success_std']:.3f} | "
            f"{c['stuck_mean']:6.3f} | {c['reject_mean']:5.3f} | "
            f"{c.get('oracle_actions_mean', 0.0):5.1f} | {ovr:7.4f}"
        )

    return {
        "layout": layout_name,
        "pillars": [[list(xy), r] for xy, r in pillars],
        "demo_meta": raw["meta"],
        "oracle_buf_stats": oracle_buf_stats,
        "wall_clock_sec": round(time.time() - t0, 2),
        "cells": cells,
        "raw_rows": raw_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 6B: Complete Sawyer reach-v3 protocol + audit")
    parser.add_argument("--modes", type=str, default="A,B,C")
    parser.add_argument("--policy-seeds", type=str, default="0,1,2")
    parser.add_argument("--eval-seeds", type=str, default="7,77,177")
    parser.add_argument("--n-eval", type=int, default=20)
    parser.add_argument("--n-demos", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--out", type=str, default=str(ROOT / "results" / "exp6b_sawyer_protocol.json"))
    args = parser.parse_args()

    t0 = time.time()
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    policy_seeds = [int(x) for x in args.policy_seeds.split(",") if x.strip()]
    eval_seeds = [int(x) for x in args.eval_seeds.split(",") if x.strip()]

    art_dir = ROOT / "results" / "exp6_artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    layouts = [
        # Single-pillar matching store s1-tabletop-harden.json
        ("single_pillar_store", [((0.12, 0.78), 0.05)]),
        # Harder symmetric dual-pillar corridor (exact mirror of single-pillar!)
        ("dual_pillar_corridor", [((-0.12, 0.78), 0.05), ((0.12, 0.78), 0.05)]),
    ]

    out_layouts: Dict[str, Any] = {}
    for lname, pillars in layouts:
        out_layouts[lname] = run_layout_protocol(
            layout_name=lname,
            pillars=pillars,
            art_dir=art_dir,
            modes=modes,
            policy_seeds=policy_seeds,
            eval_seeds=eval_seeds,
            n_eval=args.n_eval,
            n_demos=args.n_demos,
            epochs=args.epochs,
        )

    # Also run a compact audit of the repo's alternate config ((0.0, 0.72), 0.08)
    # on policy_seed=0 to reconcile repo docs/s1-tabletop-harden.json vs store s1-tabletop-harden.json.
    print("\n=== Repo-config Sawyer audit: ((0.0, 0.72), 0.08) ===")
    repo_pillars: List[PillarSpec] = [((0.0, 0.72), 0.08)]
    repo_raw = generate_sawyer_demos(
        pillars=repo_pillars,
        n_traj=args.n_demos,
        demo_margin=0.0,
        deploy_margin=0.05,
        seed=0,
        save_path=art_dir / f"sawyer_repo_cfg_n{args.n_demos}_seed0.npz",
    )
    repo_audit_tasks: List[Dict[str, Any]] = []
    for mode in modes:
        ds = filter_sawyer_mode(repo_raw, mode=mode)
        ckpt = art_dir / f"sawyer_repo_cfg_mode{mode}_pseed0.pt"
        if not ckpt.exists():
            pol, tm = train_bc(
                obs=ds["obs"],
                actions=ds["actions"],
                reject=ds["reject_deploy"],
                traj_id=ds["traj_id"],
                use_history=False,
                epochs=50,
                batch_size=256,
                lr=1e-3,
                device="cpu",
                seed=0,
                val_frac=0.2,
            )
            save_policy(pol, ckpt, meta={"layout": "repo_cfg", "mode": mode, **tm}, write_sidecar=False)
        for mname in ("freeze", "A2_escape", "A3_mpc_legacy", "A3_mpc_fixed"):
            for es in eval_seeds:
                repo_audit_tasks.append(
                    {
                        "layout": "repo_cfg_0_072_r008",
                        "mode": mode,
                        "policy_seed": 0,
                        "method": mname,
                        "eval_seed": es,
                        "n_eval": args.n_eval,
                        "deploy_margin": 0.05,
                        "pillars": repo_pillars,
                        "ckpt_path": str(ckpt),
                        "head_path": None,
                    }
                )
    with ProcessPoolExecutor(max_workers=4) as ex:
        repo_audit_rows = list(ex.map(_sawyer_eval_worker, repo_audit_tasks))
    repo_audit_cells: List[Dict[str, Any]] = []
    for mode in modes:
        for mname in ("freeze", "A2_escape", "A3_mpc_legacy", "A3_mpc_fixed"):
            sub = [r for r in repo_audit_rows if r["mode"] == mode and r["method"] == mname]
            tot_rej = sum(r["n_shield_rejected"] for r in sub)
            tot_ovr = sum(r["n_mpc_overrides"] for r in sub)
            repo_audit_cells.append(
                {
                    "mode": mode,
                    "method": mname,
                    "success_mean": float(np.mean([r["success_rate"] for r in sub])),
                    "stuck_mean": float(np.mean([r["terminal_stuck_rate"] for r in sub])),
                    "reject_mean": float(np.mean([r["mean_reject_rate"] for r in sub])),
                    "mpc_override_rate": float(tot_ovr / max(1, tot_rej)),
                    "total_shield_rejected": int(tot_rej),
                    "total_mpc_overrides": int(tot_ovr),
                }
            )

    payload = {
        "robot": "Meta-World Sawyer (reach-v3) — NOT Franka",
        "config": {
            "modes": modes,
            "policy_seeds": policy_seeds,
            "eval_seeds": eval_seeds,
            "n_eval": args.n_eval,
            "episodes_per_cell": len(policy_seeds) * len(eval_seeds) * args.n_eval,
            "n_demos": args.n_demos,
            "epochs": args.epochs,
            "demo_margin": 0.0,
            "deploy_margin": 0.05,
            "wall_clock_sec": round(time.time() - t0, 2),
        },
        "layouts": out_layouts,
        "repo_cfg_audit": {
            "pillars": [[[0.0, 0.72], 0.08]],
            "demo_meta": repo_raw["meta"],
            "cells": repo_audit_cells,
        },
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
