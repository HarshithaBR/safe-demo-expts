"""Matched-information 2D grid A* planner and multi-step committed MPC shield."""

from __future__ import annotations

import heapq
import math
from typing import List, Optional, Tuple

import numpy as np

from safe_demo_expts.envs.safety_point_goal import SafetyPointGoalEnv
from safe_demo_expts.interventions.oracle import _dir_to_action
from safe_demo_expts.shield.mpc_escape import MPCEscapeShield
from safe_demo_expts.shield.safety_point_shield import SafetyPointShield, ShieldResult


def active_hazards(env: SafetyPointGoalEnv, max_coord: float = 20.0) -> np.ndarray:
    """Return active hazards (excluding off-arena parked hazards)."""
    haz = env.hazard_xy()
    if len(haz) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    mask = np.linalg.norm(haz, axis=1) < max_coord
    return haz[mask]


class GridAStarPlanner:
    """
    2D occupancy-grid A* planner using ONLY hazard circles, radius, margin, pose, and goal.

    Designed as a matched-information geometric upper bound for Experiment 2 and
    as a partial-observability planner (when given observed hazards only) for Experiment 3.
    """

    def __init__(
        self,
        margin: float = 0.14,
        resolution: float = 0.05,
        bounds: Tuple[float, float, float, float] = (-3.0, 3.0, -3.0, 3.0),
        extra_pad: float = 0.02,
        lookahead: float = 0.28,
        replan_every: int = 8,
    ):
        self.margin = float(margin)
        self.resolution = float(resolution)
        self.xmin, self.xmax, self.ymin, self.ymax = bounds
        self.nx = int(round((self.xmax - self.xmin) / self.resolution)) + 1
        self.ny = int(round((self.ymax - self.ymin) / self.resolution)) + 1
        self.extra_pad = float(extra_pad)
        self.lookahead = float(lookahead)
        self.replan_every = int(replan_every)

        self._xs = self.xmin + np.arange(self.nx, dtype=np.float64) * self.resolution
        self._ys = self.ymin + np.arange(self.ny, dtype=np.float64) * self.resolution
        self._gx, self._gy = np.meshgrid(self._xs, self._ys, indexing="ij")

        self._cached_path: Optional[np.ndarray] = None
        self._steps_since_plan: int = 999
        self._last_obs_haz_hash: Optional[bytes] = None

    def reset(self) -> None:
        self._cached_path = None
        self._steps_since_plan = 999
        self._last_obs_haz_hash = None

    def _xy_to_ij(self, xy: np.ndarray) -> Tuple[int, int]:
        i = int(np.clip(round((float(xy[0]) - self.xmin) / self.resolution), 0, self.nx - 1))
        j = int(np.clip(round((float(xy[1]) - self.ymin) / self.resolution), 0, self.ny - 1))
        return i, j

    def _ij_to_xy(self, i: int, j: int) -> np.ndarray:
        return np.array([self.xmin + i * self.resolution, self.ymin + j * self.resolution], dtype=np.float64)

    def _build_occupancy(
        self,
        hazards: np.ndarray,
        hazard_radius: float,
        pad: float,
    ) -> np.ndarray:
        occ = np.zeros((self.nx, self.ny), dtype=bool)
        if len(hazards) == 0:
            return occ
        r = float(hazard_radius) + self.margin + float(pad)
        r2 = r * r
        for h in hazards:
            d2 = (self._gx - h[0]) ** 2 + (self._gy - h[1]) ** 2
            occ |= d2 < r2
        return occ

    def _nearest_free(self, occ: np.ndarray, start_ij: Tuple[int, int], max_rad: int = 12) -> Optional[Tuple[int, int]]:
        si, sj = start_ij
        if not occ[si, sj]:
            return (si, sj)
        best = None
        best_d2 = 1e18
        for r in range(1, max_rad + 1):
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    if abs(di) != r and abs(dj) != r:
                        continue
                    ni, nj = si + di, sj + dj
                    if 0 <= ni < self.nx and 0 <= nj < self.ny and not occ[ni, nj]:
                        d2 = di * di + dj * dj
                        if d2 < best_d2:
                            best_d2 = d2
                            best = (ni, nj)
            if best is not None:
                return best
        return None

    def plan_path(
        self,
        start_xy: np.ndarray,
        goal_xy: np.ndarray,
        hazards: np.ndarray,
        hazard_radius: float,
        pad: Optional[float] = None,
        allow_start_snap: bool = True,
    ) -> Optional[np.ndarray]:
        """Return (M, 2) waypoint array in world XY, or None if unreachable."""
        pad_val = self.extra_pad if pad is None else float(pad)
        occ = self._build_occupancy(hazards, hazard_radius, pad_val)

        s_ij = self._xy_to_ij(start_xy)
        g_ij = self._xy_to_ij(goal_xy)

        if occ[s_ij]:
            if not allow_start_snap:
                return None
            snapped = self._nearest_free(occ, s_ij, max_rad=10)
            if snapped is None:
                return None
            s_ij = snapped

        # Goal radius in SafetyPointGoal1-v0 is 0.3m; accept reaching any free cell within 0.25m of goal.
        goal_tol_cells = max(1, int(round(0.22 / self.resolution)))
        if occ[g_ij]:
            snapped_g = self._nearest_free(occ, g_ij, max_rad=goal_tol_cells)
            if snapped_g is None:
                return None
            g_ij = snapped_g

        gi, gj = g_ij
        sqrt2 = math.sqrt(2.0)
        neighbors = (
            (-1, 0, 1.0),
            (1, 0, 1.0),
            (0, -1, 1.0),
            (0, 1, 1.0),
            (-1, -1, sqrt2),
            (-1, 1, sqrt2),
            (1, -1, sqrt2),
            (1, 1, sqrt2),
        )

        g_score = np.full((self.nx, self.ny), np.inf, dtype=np.float64)
        g_score[s_ij] = 0.0
        came_from: dict[Tuple[int, int], Tuple[int, int]] = {}
        closed = np.zeros((self.nx, self.ny), dtype=bool)

        def h_fn(i: int, j: int) -> float:
            return math.hypot(i - gi, j - gj)

        heap: List[Tuple[float, float, int, int]] = [(h_fn(*s_ij), 0.0, s_ij[0], s_ij[1])]
        found_node: Optional[Tuple[int, int]] = None

        while heap:
            _f, cur_g, ci, cj = heapq.heappop(heap)
            if closed[ci, cj]:
                continue
            closed[ci, cj] = True
            if (ci - gi) * (ci - gi) + (cj - gj) * (cj - gj) <= 2:
                found_node = (ci, cj)
                break
            for di, dj, step_cost in neighbors:
                ni, nj = ci + di, cj + dj
                if ni < 0 or ni >= self.nx or nj < 0 or nj >= self.ny:
                    continue
                if closed[ni, nj] or occ[ni, nj]:
                    continue
                # Prevent corner-cutting through diagonal obstacle pinch.
                if di != 0 and dj != 0 and (occ[ci + di, cj] and occ[ci, cj + dj]):
                    continue
                ng = cur_g + step_cost
                if ng < g_score[ni, nj]:
                    g_score[ni, nj] = ng
                    came_from[(ni, nj)] = (ci, cj)
                    heapq.heappush(heap, (ng + h_fn(ni, nj), ng, ni, nj))

        if found_node is None:
            return None

        pts: List[np.ndarray] = [np.asarray(goal_xy, dtype=np.float64)]
        node = found_node
        while node in came_from:
            pts.append(self._ij_to_xy(*node))
            node = came_from[node]
        pts.append(self._ij_to_xy(*s_ij))
        pts.reverse()
        return np.asarray(pts, dtype=np.float64)

    def check_reachable(
        self,
        start_xy: np.ndarray,
        goal_xy: np.ndarray,
        hazards: np.ndarray,
        hazard_radius: float,
    ) -> bool:
        """Exact geometric reachability check at margin + 0.0 pad."""
        path = self.plan_path(
            start_xy, goal_xy, hazards, hazard_radius, pad=0.0, allow_start_snap=True
        )
        return path is not None

    def act(
        self,
        env: SafetyPointGoalEnv,
        hazards: Optional[np.ndarray] = None,
        shield: Optional[SafetyPointShield] = None,
    ) -> np.ndarray:
        """Compute pure-pursuit action along A* path, filtered by matched shield if provided."""
        agent_xy = env.agent_xy()
        goal_xy = env.goal_xy()
        haz = active_hazards(env) if hazards is None else np.asarray(hazards, dtype=np.float64).reshape(-1, 2)
        h_rad = env.hazard_radius()

        # If currently inside keep-out margin of visible hazards, step outward first.
        if len(haz) > 0:
            dists = np.linalg.norm(haz - agent_xy[None, :], axis=1) - (h_rad + self.margin)
            if float(dists.min()) < 0.0:
                nearest = haz[int(np.argmin(dists))]
                away = agent_xy - nearest
                a_prop = _dir_to_action(env, away, speed=0.8)
                return shield(env, a_prop).a_exec if shield is not None else a_prop

        haz_hash = haz.tobytes()
        need_replan = (
            self._cached_path is None
            or self._steps_since_plan >= self.replan_every
            or haz_hash != self._last_obs_haz_hash
        )
        if need_replan:
            path = self.plan_path(agent_xy, goal_xy, haz, h_rad, pad=self.extra_pad)
            if path is None and self.extra_pad > 0.0:
                path = self.plan_path(agent_xy, goal_xy, haz, h_rad, pad=0.0)
            self._cached_path = path
            self._steps_since_plan = 0
            self._last_obs_haz_hash = haz_hash
        else:
            self._steps_since_plan += 1

        if self._cached_path is None or len(self._cached_path) == 0:
            return np.zeros(2, dtype=np.float64)

        # Pure-pursuit target: first point on path at least ``lookahead`` ahead of closest point.
        d_path = np.linalg.norm(self._cached_path - agent_xy[None, :], axis=1)
        idx = int(np.argmin(d_path))
        target = self._cached_path[-1]
        for k in range(idx, len(self._cached_path)):
            if float(np.linalg.norm(self._cached_path[k] - agent_xy)) >= self.lookahead:
                target = self._cached_path[k]
                break

        delta = target - agent_xy
        # Moderate speed when near hazards to prevent momentum overshoot.
        min_clr = (
            float(np.min(np.linalg.norm(haz - agent_xy[None, :], axis=1) - (h_rad + self.margin)))
            if len(haz)
            else 10.0
        )
        speed = 0.55 if min_clr < 0.15 else 0.85
        a_prop = _dir_to_action(env, delta, speed=speed)
        if shield is not None:
            return shield(env, a_prop).a_exec
        return a_prop


class CommittedMPCEscapeShield(MPCEscapeShield):
    """
    Vectorized MPC escape shield supporting multi-step open-loop commitment K and optional smooth arc sampling.

    Mathematically identical to ``MPCEscapeShield`` when ``commit_steps=1, smooth_arcs=False,
    clr_weight=8.0, prog_weight=1.0``, but evaluates all ``n_samples`` rollouts in NumPy (~100x faster).
    """

    def __init__(
        self,
        margin: float = 0.14,
        step_scale: float = 0.08,
        horizon: int = 3,
        n_samples: int = 20,
        n_alternatives: int = 12,
        commit_steps: int = 1,
        smooth_arcs: bool = False,
        clr_weight: float = 8.0,
        prog_weight: float = 1.0,
        seed: int = 0,
    ):
        super().__init__(
            margin=margin,
            step_scale=step_scale,
            horizon=horizon,
            n_samples=n_samples,
            n_alternatives=n_alternatives,
        )
        self.commit_steps = max(1, int(commit_steps))
        self.smooth_arcs = bool(smooth_arcs)
        self.clr_weight = float(clr_weight)
        self.prog_weight = float(prog_weight)
        self._seed = int(seed)
        self._plan_queue: List[np.ndarray] = []

    def reset_episode(self) -> None:
        self._plan_queue = []

    def _sample_batch(self, rng: np.random.Generator, a_prop: np.ndarray) -> np.ndarray:
        if not self.smooth_arcs:
            seqs = rng.uniform(-1.0, 1.0, size=(self.n_samples, self.horizon, 2))
            seqs[:, 0, :] = 0.5 * seqs[:, 0, :] + 0.5 * a_prop[None, :]
            return seqs
        seqs = np.zeros((self.n_samples, self.horizon, 2), dtype=np.float64)
        n_iid = self.n_samples // 3
        if n_iid > 0:
            seqs[:n_iid] = rng.uniform(-1.0, 1.0, size=(n_iid, self.horizon, 2))
            seqs[:n_iid, 0, :] = 0.5 * seqs[:n_iid, 0, :] + 0.5 * a_prop[None, :]
        for i in range(n_iid, self.n_samples):
            split = int(rng.integers(1, max(2, self.horizon)))
            a1 = rng.uniform(-1.0, 1.0, size=2)
            a2 = np.array([rng.uniform(0.1, 1.0), rng.uniform(-1.0, 1.0)], dtype=np.float64)
            seqs[i, :split] = a1
            seqs[i, split:] = a2
        return seqs

    def _roll_batch(
        self,
        xy0: np.ndarray,
        yaw0: float,
        haz: np.ndarray,
        r_infl: float,
        seqs: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = seqs.shape[0]
        fwd = np.clip(seqs[:, :, 0], -1.0, 1.0)
        turn = np.clip(seqs[:, :, 1], -1.0, 1.0)
        yaws = yaw0 + np.cumsum(0.35 * turn, axis=1)
        dx = self.step_scale * fwd * np.cos(yaws)
        dy = self.step_scale * fwd * np.sin(yaws)
        xs = xy0[0] + np.cumsum(dx, axis=1)  # (N, H)
        ys = xy0[1] + np.cumsum(dy, axis=1)  # (N, H)
        if len(haz) == 0:
            min_clr = np.full(n, 1e9, dtype=np.float64)
        else:
            # (N, H, K)
            ddx = xs[:, :, None] - haz[None, None, :, 0]
            ddy = ys[:, :, None] - haz[None, None, :, 1]
            clr_all = np.sqrt(ddx * ddx + ddy * ddy) - r_infl
            min_clr = clr_all.min(axis=(1, 2))
        xy_h = np.stack([xs[:, -1], ys[:, -1]], axis=1)
        return min_clr, xy_h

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
        haz = env.hazard_xy()
        r_infl = env.hazard_radius() + self.margin

        rng = np.random.default_rng(self._seed)
        seqs = self._sample_batch(rng, a_prop)
        min_clr, xy_h = self._roll_batch(xy0, yaw0, haz, r_infl, seqs)

        if cur < 0.0:
            valid = min_clr > cur
        else:
            valid = min_clr >= 0.0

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
        best_idx = int(np.argmax(scores))
        best_seq = seqs[best_idx]

        if self.commit_steps > 1 and self.horizon > 1:
            k_rem = min(self.commit_steps, self.horizon) - 1
            self._plan_queue = [best_seq[j].copy() for j in range(1, 1 + k_rem)]

        return ShieldResult(
            a_exec=np.clip(best_seq[0], env.action_space.low, env.action_space.high),
            reject=True,
            a_prop=a_prop.copy(),
            clearance=cur,
        )
