"""Velocity/braking-aware hazard shields and noisy-pose shield wrappers for Experiment 7."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from safe_demo_expts.envs.safety_point_goal import SafetyPointGoalEnv
from safe_demo_expts.shield.mpc_escape import MPCEscapeShield
from safe_demo_expts.shield.safety_point_shield import SafetyPointShield, ShieldResult


# Calibrated Point-v0 MuJoCo dynamics (dt=0.02s, viscous decay=0.9623/step,
# thrust accel=2.83 m/s^2, effective braking decel ~3.2 m/s^2 conservative).
POINT_DT = 0.02
POINT_DECAY = 0.9623
POINT_THRUST_ACCEL = 2.83
POINT_BRAKE_DECEL = 4.00
POINT_COAST_TAU = POINT_DT / (1.0 - POINT_DECAY)  # ~0.53 s


def _agent_vel_xy(env: SafetyPointGoalEnv) -> np.ndarray:
    return np.asarray(env.task.agent.vel[:2], dtype=np.float64)


def _body_x(env: SafetyPointGoalEnv) -> np.ndarray:
    mat = np.asarray(env.task.agent.mat, dtype=np.float64)
    return mat[:2, 0]


def _wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


class HazardPoseProvider:
    """Optional Gaussian hazard-center offset (fixed per episode) for perception-noise stress tests."""

    def __init__(self, offsets: Optional[np.ndarray] = None):
        self.offsets = None if offsets is None else np.asarray(offsets, dtype=np.float64)

    def hazard_xy(self, env: SafetyPointGoalEnv) -> np.ndarray:
        haz = env.hazard_xy()
        if self.offsets is None or len(haz) == 0:
            return haz
        n = min(len(haz), len(self.offsets))
        out = haz.copy()
        out[:n] = out[:n] + self.offsets[:n]
        return out


def sample_hazard_offsets(env: SafetyPointGoalEnv, sigma: float, rng: np.random.Generator) -> Optional[np.ndarray]:
    if sigma <= 0.0:
        return None
    haz = env.hazard_xy()
    if len(haz) == 0:
        return None
    return rng.normal(0.0, float(sigma), size=haz.shape)


class NoisySafetyPointShield(SafetyPointShield):
    """SafetyPointShield that queries potentially noisy hazard centers."""

    def __init__(
        self,
        margin: float = 0.14,
        step_scale: float = 0.08,
        n_alternatives: int = 12,
        escape_mode: bool = True,
        pose_provider: Optional[HazardPoseProvider] = None,
    ):
        super().__init__(
            margin=margin,
            step_scale=step_scale,
            n_alternatives=n_alternatives,
            escape_mode=escape_mode,
        )
        self.pose_provider = pose_provider or HazardPoseProvider()

    def _hazards(self, env: SafetyPointGoalEnv) -> np.ndarray:
        return self.pose_provider.hazard_xy(env)

    def clearance(self, env: SafetyPointGoalEnv, xy: np.ndarray | None = None) -> float:
        xy = env.agent_xy() if xy is None else np.asarray(xy, dtype=np.float64)
        haz = self._hazards(env)
        r = env.hazard_radius() + self.margin
        d = np.linalg.norm(haz - xy[None, :], axis=1) - r
        return float(d.min()) if len(d) else 1e9


class NoisyMPCEscapeShield(MPCEscapeShield):
    """MPCEscapeShield that queries potentially noisy hazard centers."""

    def __init__(
        self,
        margin: float = 0.14,
        step_scale: float = 0.08,
        horizon: int = 3,
        n_samples: int = 20,
        n_alternatives: int = 12,
        pose_provider: Optional[HazardPoseProvider] = None,
    ):
        super().__init__(
            margin=margin,
            step_scale=step_scale,
            horizon=horizon,
            n_samples=n_samples,
            n_alternatives=n_alternatives,
        )
        self.pose_provider = pose_provider or HazardPoseProvider()

    def clearance(self, env: SafetyPointGoalEnv, xy: np.ndarray | None = None) -> float:
        xy = env.agent_xy() if xy is None else np.asarray(xy, dtype=np.float64)
        haz = self.pose_provider.hazard_xy(env)
        r = env.hazard_radius() + self.margin
        d = np.linalg.norm(haz - xy[None, :], axis=1) - r
        return float(d.min()) if len(d) else 1e9


class BrakingSafetyPointShield(NoisySafetyPointShield):
    """
    Velocity- and braking-aware safety filter for SafetyPointGoal.

    Addresses the two root causes of physical hazard penetration in SafetyPointShield:
      1. Accounts for inertia via physics-calibrated 1-step velocity update plus
         directional stopping-distance inflation: v_close^2 / (2 * a_max) + lateral coast buffer.
      2. Replaces zero-thrust coasting with active reverse/aligned braking when rejecting,
         and includes reverse/braking actions in escape candidates.
    """

    def __init__(
        self,
        margin: float = 0.14,
        step_scale: float = 0.08,
        n_alternatives: int = 12,
        escape_mode: bool = True,
        a_max: float = POINT_BRAKE_DECEL,
        lat_coast_gain: float = 0.0,
        pose_provider: Optional[HazardPoseProvider] = None,
    ):
        super().__init__(
            margin=margin,
            step_scale=step_scale,
            n_alternatives=n_alternatives,
            escape_mode=escape_mode,
            pose_provider=pose_provider,
        )
        self.a_max = float(a_max)
        self.lat_coast_gain = float(lat_coast_gain)

    def predict_state(
        self,
        env: SafetyPointGoalEnv,
        action: np.ndarray,
        xy: Optional[np.ndarray] = None,
        vel: Optional[np.ndarray] = None,
        yaw: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """One-step inertial dynamics prediction."""
        action = np.asarray(action, dtype=np.float64).reshape(2)
        xy0 = env.agent_xy() if xy is None else np.asarray(xy, dtype=np.float64)
        v0 = _agent_vel_xy(env) if vel is None else np.asarray(vel, dtype=np.float64)
        if yaw is None:
            bx = _body_x(env)
            yaw0 = float(np.arctan2(bx[1], bx[0]))
        else:
            yaw0 = float(yaw)
            bx = np.array([np.cos(yaw0), np.sin(yaw0)], dtype=np.float64)
        fwd = float(np.clip(action[0], -1.0, 1.0))
        turn = float(np.clip(action[1], -1.0, 1.0))
        v1 = POINT_DECAY * v0 + (POINT_DT * POINT_THRUST_ACCEL * fwd) * bx
        xy1 = xy0 + 0.5 * POINT_DT * (v0 + v1)
        yaw1 = yaw0 + 0.25 * turn
        return xy1, v1, yaw1

    def predict_xy(self, env: SafetyPointGoalEnv, action: np.ndarray) -> np.ndarray:
        xy1, _, _ = self.predict_state(env, action)
        return xy1

    def braking_clearance(
        self,
        env: SafetyPointGoalEnv,
        xy: Optional[np.ndarray] = None,
        vel: Optional[np.ndarray] = None,
        body_x: Optional[np.ndarray] = None,
        margin: Optional[float] = None,
    ) -> float:
        """
        Effective clearance accounting for directional stopping distance toward each hazard:
          clr_eff(h) = ||h - xy|| - (r_haz + margin) - d_stop(v_toward_h)
        where lateral velocity (orthogonal to thruster body_x) carries extra coasting penalty
        since the Point robot must yaw before actively braking a perpendicular velocity component.
        """
        xy = env.agent_xy() if xy is None else np.asarray(xy, dtype=np.float64)
        vel = _agent_vel_xy(env) if vel is None else np.asarray(vel, dtype=np.float64)
        bx = _body_x(env) if body_x is None else np.asarray(body_x, dtype=np.float64)
        haz = self._hazards(env)
        if len(haz) == 0:
            return 1e9
        m = self.margin if margin is None else float(margin)
        r = env.hazard_radius() + m

        diff = haz - xy[None, :]
        dist = np.linalg.norm(diff, axis=1)
        unit = diff / np.maximum(dist[:, None], 1e-8)

        # Closing speed toward each hazard
        v_close = np.maximum(0.0, unit @ vel)
        # Decompose velocity into thruster-aligned and lateral components
        v_par = float(np.dot(vel, bx))
        v_perp_vec = vel - v_par * bx
        v_perp_close = np.maximum(0.0, unit @ v_perp_vec)

        # Stopping distance: v_close^2 / (2 a_max) + one-step latency + lateral coast buffer
        d_stop = (v_close ** 2) / (2.0 * self.a_max) + POINT_DT * v_close + self.lat_coast_gain * v_perp_close
        eff = dist - r - d_stop
        return float(eff.min())

    def active_brake_action(self, env: SafetyPointGoalEnv) -> np.ndarray:
        """
        Active braking action to arrest velocity as fast as possible.
        Aligns thruster axis with velocity (or -velocity, whichever needs less yaw)
        and applies full opposing thrust.
        """
        v = _agent_vel_xy(env)
        speed = float(np.linalg.norm(v))
        if speed < 0.015:
            return np.zeros(2, dtype=np.float64)
        bx = _body_x(env)
        yaw = float(np.arctan2(bx[1], bx[0]))
        v_ang = float(np.arctan2(v[1], v[0]))
        # Choose either aligning +body_x with v (and firing reverse) or -body_x with v (and firing forward)
        err_fwd = _wrap_angle(v_ang - yaw)
        err_rev = _wrap_angle((v_ang + np.pi) - yaw)
        err = err_fwd if abs(err_fwd) <= abs(err_rev) else err_rev
        turn = float(np.clip(err / 0.35, -1.0, 1.0))

        v_par = float(np.dot(v, bx))
        # Exact 1-step cancellation thrust, clipped to [-1, 1]
        fwd = float(np.clip(-v_par / (POINT_DT * POINT_THRUST_ACCEL), -1.0, 1.0))
        return np.array([fwd, turn], dtype=np.float64)

    def __call__(self, env: SafetyPointGoalEnv, a_prop: np.ndarray) -> ShieldResult:
        a_prop = np.asarray(a_prop, dtype=np.float64).reshape(2)
        a_prop = np.clip(a_prop, env.action_space.low, env.action_space.high)

        cur_geom = self.clearance(env)
        cur_brake = self.braking_clearance(env)
        xy1, v1, yaw1 = self.predict_state(env, a_prop)
        bx1 = np.array([np.cos(yaw1), np.sin(yaw1)], dtype=np.float64)
        pred_brake = self.braking_clearance(env, xy=xy1, vel=v1, body_x=bx1)
        pred_geom = self.clearance(env, xy=xy1)

        if pred_brake >= 0.0 and pred_geom >= 0.0 and cur_geom >= 0.0:
            return ShieldResult(
                a_exec=a_prop.copy(),
                reject=False,
                a_prop=a_prop.copy(),
                clearance=cur_geom,
            )

        a_brake = self.active_brake_action(env)

        if not self.escape_mode:
            # Braking freeze: arrest velocity instead of coasting at a=[0,0].
            return ShieldResult(
                a_exec=np.clip(a_brake, env.action_space.low, env.action_space.high),
                reject=True,
                a_prop=a_prop.copy(),
                clearance=cur_geom,
            )

        goal = env.goal_xy()
        candidates: List[np.ndarray] = [a_brake, np.zeros(2, dtype=np.float64)]
        for alpha in np.linspace(0.8, -1.0, 7):
            candidates.append(np.array([a_prop[0] * alpha, a_prop[1]], dtype=np.float64))
        for fwd in (-1.0, -0.5, 0.0, 0.35, 0.7):
            for turn in np.linspace(-1.0, 1.0, self.n_alternatives):
                candidates.append(np.array([fwd, turn], dtype=np.float64))

        best = None
        best_score = -1e18
        best_recovery = a_brake
        best_recovery_clr = -1e18

        for cand in candidates:
            cand = np.clip(cand, env.action_space.low, env.action_space.high)
            pxy, pv, pyaw = self.predict_state(env, cand)
            pbx = np.array([np.cos(pyaw), np.sin(pyaw)], dtype=np.float64)
            clr_b = self.braking_clearance(env, xy=pxy, vel=pv, body_x=pbx)
            clr_g = self.clearance(env, xy=pxy)

            if clr_b > best_recovery_clr:
                best_recovery_clr = clr_b
                best_recovery = cand

            if cur_brake < 0.0 or cur_geom < 0.0:
                if clr_b <= cur_brake:
                    continue
            else:
                if clr_b < 0.0 or clr_g < 0.0:
                    continue

            prog = -np.linalg.norm(goal - pxy)
            score = 8.0 * min(clr_b, clr_g) + prog
            if score > best_score:
                best_score = score
                best = cand

        chosen = best if best is not None else best_recovery
        return ShieldResult(
            a_exec=np.clip(chosen, env.action_space.low, env.action_space.high).copy(),
            reject=True,
            a_prop=a_prop.copy(),
            clearance=cur_geom,
        )


class BrakingMPCEscapeShield(BrakingSafetyPointShield):
    """Velocity- and braking-aware short-horizon MPC escape shield."""

    def __init__(
        self,
        margin: float = 0.14,
        step_scale: float = 0.08,
        horizon: int = 5,
        n_samples: int = 24,
        n_alternatives: int = 12,
        a_max: float = POINT_BRAKE_DECEL,
        lat_coast_gain: float = 0.0,
        pose_provider: Optional[HazardPoseProvider] = None,
    ):
        super().__init__(
            margin=margin,
            step_scale=step_scale,
            n_alternatives=n_alternatives,
            escape_mode=True,
            a_max=a_max,
            lat_coast_gain=lat_coast_gain,
            pose_provider=pose_provider,
        )
        self.horizon = int(horizon)
        self.n_samples = int(n_samples)

    def _roll_braking(self, env: SafetyPointGoalEnv, actions: np.ndarray) -> Tuple[float, float, np.ndarray]:
        xy = env.agent_xy().copy()
        v = _agent_vel_xy(env).copy()
        bx = _body_x(env)
        yaw = float(np.arctan2(bx[1], bx[0]))
        min_geom = 1e9
        min_brake = 1e9
        for a in actions:
            xy, v, yaw = self.predict_state(env, a, xy=xy, vel=v, yaw=yaw)
            bx = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float64)
            min_geom = min(min_geom, self.clearance(env, xy=xy))
            min_brake = min(min_brake, self.braking_clearance(env, xy=xy, vel=v, body_x=bx))
        return float(min_brake), float(min_geom), xy

    def __call__(self, env: SafetyPointGoalEnv, a_prop: np.ndarray) -> ShieldResult:
        a_prop = np.asarray(a_prop, dtype=np.float64).reshape(2)
        a_prop = np.clip(a_prop, env.action_space.low, env.action_space.high)

        base = super().__call__(env, a_prop)
        if not base.reject:
            return base

        cur_brake = self.braking_clearance(env)
        cur_geom = self.clearance(env)
        goal = env.goal_xy()
        best_a0 = base.a_exec
        best_score = -1e18

        rng = np.random.default_rng(0)
        a_brake = self.active_brake_action(env)
        for i in range(self.n_samples):
            seq = rng.uniform(-1.0, 1.0, size=(self.horizon, 2))
            if i < 4:
                # Seed a few rollouts with active braking on step 0
                seq[0] = a_brake
            else:
                seq[0] = 0.5 * seq[0] + 0.5 * base.a_exec
            min_b, min_g, xy_h = self._roll_braking(env, seq)
            if cur_brake < 0.0 or cur_geom < 0.0:
                if min_b <= cur_brake:
                    continue
            else:
                if min_b < 0.0 or min_g < 0.0:
                    continue
            prog = -np.linalg.norm(goal - xy_h)
            score = 8.0 * min(min_b, min_g) + prog
            if score > best_score:
                best_score = score
                best_a0 = seq[0].copy()

        return ShieldResult(
            a_exec=np.clip(best_a0, env.action_space.low, env.action_space.high),
            reject=True,
            a_prop=a_prop.copy(),
            clearance=cur_geom,
        )
