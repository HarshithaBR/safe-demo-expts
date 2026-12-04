# Strengthening Experiments — Track A Results (Experiments 1, 2, and 3 / SD-36)

Executed on branch `cursor/strengthen-track-a-c306` (base `main` at `8b63d76d1d4c4ba6910408abefa75408877b05b2`). All frozen midterm JSONs remain untouched; new results are saved as separate artifacts:

- **Experiment 1**: `results/exp1_spine_reconciliation.json` & `docs/exp1-spine-reconciliation.json` (`safe_demo_expts/scripts/run_exp1_spine_audit.py`)
- **Experiment 2**: `results/exp2_stuck_state_replay.json` & `docs/exp2-stuck-state-replay.json` (`safe_demo_expts/scripts/run_exp2_stuck_replay.py`, `safe_demo_expts/shield/geometric_planner.py`)
- **Experiment 3 (SD-36)**: `results/exp3_partial_obs_sd36.json` & `docs/exp3-partial-obs-sd36.json` (`safe_demo_expts/scripts/run_exp3_partial_obs.py`)

Also fixed on this branch: `try_set_hazards_goal` / `reset_with_layout` in `safe_demo_expts/scenarios/__init__.py` now overrides MuJoCo `model.body(...).pos` + `mujoco.mj_forward`, parks unused hazards and free-joint `vase0` off-arena, and refreshes `task.obs()`, restoring `layout_override_rate = 1.00` across all E3 layouts (`main` still had the broken read-only `haz.pos` setter).

---

## Executive Takeaway (How Track A Changes the Story)

1. **Experiment 1 clears every active panel contradiction and uncovers two major code/eval artifacts**:
   - **A3 is `0.583 / 0.033` on the locked current codebase** (not `0.933 / 0.050`, which belongs strictly to pre-rebuild historical artifacts). Of A3's 25/60 non-successes on `C_hist` Goal1, **23/25 are `max_steps = 500` timeouts** (`10` oscillating, `11` slow plateau, `2` drifting) driven by `8.0 * min_clr + prog` keeping clearance high (`Cost = 2.1`, lowest of any method) at the expense of goal completion.
   - **A1c's `0.783 / 0.117` in IEEE Table 1 was 100% a shield-swap artifact in `evaluate_flexible.py`**, NOT learned residual skill: a **zero-residual control (`δ ≡ 0`)** passed through the exact same `evaluate_flexible` path scores **`0.783 / 0.100`** (`Cost = 66.2`), because line 225 silently swapped `freeze` → `escape_mode=True` whenever `used_recovery` fired (with unbounded triggers). Under strict `freeze` (1-step or 10-step hold, `m=0.04` or `m=0.14`), trained A1c is **seed-for-seed identical to `freeze` (`0.600 / 0.400`)**.
   - **The E3 `infeasible` / `narrow` leak is BOTH `oracle_margin = 0.04` AND the inertia-blind 1-step kinematic shield**: 100% of successes on `infeasible` (`A2 = 0.683`, `A1a = 0.783` at both `m=0.04` and `m=0.14`) and all successes above `0.217` on `narrow` violated `deploy_margin = 0.14` (`0-viol = 0.000` on `infeasible`, `0.217` across all methods on `narrow`).
2. **Experiment 2 decisively triggers Decision Map Branch A on full-observability layouts**:
   - On 176 identical saved first-stuck states across `goal1`, `simple`, `narrow`, `u_trap`, and `infeasible` (strictly matched `deploy_margin = 0.14`), the matched-information **2D grid A* upper bound (`GridAStar_m014`, 0 queries, ~0.2 ms/step)** matches or beats every scripted teacher (`A1a V2/V3b/V4`): `0.875 vs 0.833` on `goal1`, `1.000 vs 1.000` on `simple` & `narrow`, and **`1.000 (60/60) vs 0.217` on `u_trap`**.
   - **E3 `narrow` is 0% missing information** (all autonomous controllers solve `1.000` of saved stuck states); **`u_trap` is 100% reachable at `deploy_margin = 0.14`** (`GridAStar_m014 = 1.000`, while both A3 and the scripted teacher fail due to myopia, not hidden information); **`infeasible` is formally 0.00 reachable from `t=0` at `deploy_margin = 0.14`** and `1.00` reachable at `oracle_margin = 0.04`.
   - Committed smooth-arc MPC (`A3_commit_H20_K10`) lifts `goal1` conditional recovery from `0.667 → 0.833` (matching `V4` at 0 queries and `0.53 ms/step`), confirming full-obs recovery belongs in **shield/horizon/planner design**, not interactive learning.
3. **Experiment 3 (SD-36) establishes the genuine interactive-learning regime via a sharp partial-observability crossover — and shows simple escape-first escalation (`try_escape_then_query`) is near-optimal**:
   - On 150 held-out Goal1 layouts (`5 seeds × 30`) at matched `deploy_margin = 0.14`: at `p_hidden = 0.00`, autonomous `PO_GridAStar = 1.000` (0 queries) dominates all interactive methods (`0.907`). As hidden-hazard fraction rises to `p_hidden = 0.25 → 0.50`, autonomous planners degrade sharply (`PO_GridAStar: 1.000 → 0.853 → 0.767`; `A2_escape: 0.833 → 0.753 → 0.673`), while **`try_escape_then_query` holds `0.913` (`0.000` stuck, `5.2` oracle actions — 43% fewer than `oracle_always`)**.
   - On structured `po_culdesac` (`60 eps`, `p_hidden = 0.50`), `PO_GridAStar` collapses from **`1.000 → 0.083`** (`A2 = 0.550`), while **`try_escape_then_query` achieves `0.917`** (`0.000` stuck, `8.9` oracle actions vs `18.3` for `oracle_always`).
   - **Gate verdict**: A robot-observable 32-unit MLP fail-aware gate (`learned_gate`) beats random querying at matched budget (`0.860–0.880` vs `0.847`), **but does not beat `try_escape_then_query`** (`0.913` at `5.2` oracle actions), and adding fallback (`learned_gate_fallback`) only matches `try_escape_then_query` within noise at slightly higher oracle cost (`6.6–7.0`). **Clean claim**: escape-first escalation is a strong, near-optimal zero-training query rule even under partial observability.

---

## Experiment 1: Spine Reconciliation & `oracle_margin` Leak Audit

Locked commit `8b63d76` (+ E3 MuJoCo override fix), checkpoints `C_hist` (`s1_mid_modeC_hist1_seed0.pt:6f565c40290b623c`) and `A_nohist` (`s1_mid_modeA_hist0_seed0.pt:888b27f39f4fec48`), `seeds = {7, 77, 177}`, `n_eval = 20`/seed (**60 episodes/cell**), `deploy_margin = 0.14`, `max_steps = 500`.

### 1A. Random `SafetyPointGoal1-v0` (`C_hist`, 60 episodes/cell)

| Method | Success | 0-Viol Succ | Stuck | Timeout Osc / Plat / Drift | DepViol | Cost | Len | Orc Acts |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `freeze` | `0.600 ± 0.082` | `0.467` | `0.400` | `0 / 0 / 0` | `0.319` | `30.3` | `131.2` | `0.0` |
| `A2_escape` | `0.850 ± 0.071` | `0.467` | `0.133` | `0 / 1 / 0` | `0.234` | `15.1` | `123.1` | `0.0` |
| `A3_mpc (H=3, N=20)` | `0.583 ± 0.131` | `0.467` | `0.033` | **`10 / 11 / 2`** | **`0.099`** | **`2.1`** | `272.9` | `0.0` |
| `A1a_V3b (escape, m=0.04)` | `0.867 ± 0.062` | `0.467` | `0.117` | `0 / 1 / 0` | `0.241` | `23.0` | `142.8` | `5.2` |
| `A1a_V3b (escape, m=0.14)` | `0.850 ± 0.071` | `0.467` | `0.117` | `0 / 2 / 0` | `0.244` | `29.2` | `148.7` | `5.3` |
| `A1a_V3b (freeze, m=0.04)` | `0.867 ± 0.047` | `0.467` | `0.117` | `0 / 0 / 1` | `0.317` | `43.3` | `174.6` | `10.5` |
| `A1a_V3b (freeze, m=0.14)` | `0.817 ± 0.024` | `0.467` | `0.117` | `0 / 0 / 4` | `0.308` | `44.2` | `193.6` | `11.0` |
| `A1b_postft (m=0.04)` | `0.600 ± 0.041` | `0.417` | `0.400` | `0 / 0 / 0` | `0.317` | `28.3` | `126.7` | `0.0` |
| `A1b_postft (m=0.14)` | `0.517 ± 0.062` | `0.350` | `0.467` | `0 / 0 / 1` | `0.353` | `28.1` | `144.6` | `0.0` |
| `A1c_flex_current (m=0.04)` | **`0.783 ± 0.062`** | `0.467` | `0.117` | `0 / 5 / 1` | `0.359` | `71.5` | `227.4` | `0.0` |
| **`A1c_zero_residual_control`** (`δ≡0`) | **`0.783 ± 0.062`** | `0.467` | `0.100` | `0 / 7 / 0` | `0.357` | `66.2` | `225.2` | `0.0` |
| `A1c_strict_freeze (1-step / 10-step, m=0.04 & 0.14)` | **`0.600 ± 0.082`** | `0.467` | **`0.400`** | `0 / 0 / 0` | `0.323–0.347` | `31.4–41.4` | `133–152` | `0.0` |

`A_nohist` sanity check (60 eps): `freeze = 0.550 / 0.417`, `A2_escape = 0.917 / 0.033`, `A3_mpc = 0.667 / 0.150` (`7` oscillating + `4` drifting timeouts), `A1a_V3b (escape) = 0.917 / 0.033` at both `m=0.04` and `m=0.14`, `A1a_V3b (freeze) = 0.817 (m=0.04) → 0.783 (m=0.14)`.

### 1B. E3 Forced Layouts (`C_hist`, `override_rate = 1.00`, 60 episodes/cell)

| Layout | `freeze` S (0-viol) | `A2_escape` S (0-viol) | `A3_mpc` S (0-viol) | `A1a m=0.04` S (0-viol) | `A1a m=0.14` S (0-viol) |
|---|---|---|---|---|---|
| `simple` | `0.883 (0.733)` | `1.000 (0.733)` | `0.950 (0.733)` | `1.000 (0.733)` | `1.000 (0.733)` |
| `narrow` | `0.583 (0.217)` | `0.833 (0.217)` | `0.567 (0.217)` | `0.833 (0.217)` | `0.850 (0.217)` |
| `u_trap` | `0.000 (0.000)` | `0.017 (0.000)` | `0.017 (0.000)` | `0.250 (0.000)` | `0.250 (0.000)` |
| `infeasible` | `0.000 (0.000)` | `0.683 (0.000)` | `0.050 (0.000)` | `0.783 (0.000)` | `0.783 (0.000)` |

**Key Audit Findings**:
1. **A3 Panel Resolution**: On the current codebase, A3 is `0.583 / 0.033` (reproducing IEEE Table 1). The `0.933 / 0.050` numbers in `docs/s1-paper-bakeoff-c-hist.json` and `docs/s1-mpc-harden.json` come from the pre-rebuild codebase/checkpoint. On the current codebase, A3 forms a genuine **safety-cost vs success Pareto** (`Cost = 2.1`, `DepViol = 0.099` vs A2's `Cost = 15.1`, `DepViol = 0.234`), with 23/25 failures being `max_steps = 500` timeouts.
2. **A1c Panel Resolution**: IEEE Table 1's `0.78 / 0.12` is **invalidated** — `A1c_zero_residual_control` (`δ ≡ 0`) produces the exact same `0.783 / 0.100` because `evaluate_flexible.py:225` silently substitutes `oracle_exec_shield` (`escape_mode=True`) on recovery steps and never increments `ep_interventions`. Under strict `freeze`, A1c (`mean ‖δ‖ = 0.23–0.31`, `gate_fire_rate = 0.012–0.092`) yields **zero lift over `freeze`** (`0.600 / 0.400`). Remove `0.78 / 0.12` from all drafts.
3. **Constraint Leak Resolution**: `oracle_margin = 0.04` adds a +3.4–5.0 pp bias under `freeze` on Goal1 (`0.867 → 0.817` on `C_hist`, `0.817 → 0.783` on `A_nohist`), **and** a far larger structural leak exists in `SafetyPointShield.predict_xy` (1-step inertia-blind kinematics + `cur < 0` recovery rule): **every single success on `infeasible` (`0-viol = 0.000`, `MinClr = -0.20`) and `u_trap` (`0-viol = 0.000`) and all successes above `0.217` on `narrow` violated `deploy_margin = 0.14`**.

---

## Experiment 2: Saved-Stuck-State Matched-Info Planner & Horizon/Commit Sweep

Collected first-stuck states under `C_hist + freeze` (`deploy_margin = 0.14`, `seeds = {7, 77, 177}`, `n_eval = 20`/seed) and replayed 20 controllers from identical restored MuJoCo states (`qpos`, `qvel`, `body_pos`, `body_quat`, `SafeTimeLimit._elapsed_steps`) with identical remaining step budgets and strictly matched `deploy_margin = 0.14`.

### 2A. Exact Geometric Reachability Certificates (2D Grid A* from `t = 0`, 0.05 m grid, `pad = 0.0`)

| Layout | Saved Stuck States (`n / 60`) | `freeze` Full-Ep Succ | Reachable at `m = 0.14` | Reachable at `m = 0.04` |
|---|---:|---:|---:|---:|
| `goal1` | `24 / 60` | `0.60` | **`1.00`** | `1.00` |
| `simple` | `7 / 60` | `0.88` | **`1.00`** | `1.00` |
| `narrow` | `25 / 60` | `0.58` | **`1.00`** | `1.00` |
| `u_trap` | `60 / 60` | `0.00` | **`1.00`** | `1.00` |
| `infeasible` | `60 / 60` | `0.00` | **`0.00`** | **`1.00`** |

### 2B. Conditional Recovery Success `P(success | stuck)` on Identical Saved Stuck States (`deploy_margin = 0.14`)

| Controller | `goal1` (`n=24`) | `simple` (`n=7`) | `narrow` (`n=25`) | `u_trap` (`n=60`) | `infeasible`* (`n=60`) | Plan ms/step (`goal1`) | Orc Acts (`goal1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A2_escape` (1-step) | `0.792` | `1.000` | `1.000` | `0.033` | `0.667` | `1.79` | `0.0` |
| `A3_H1_N20` | `0.792` | `1.000` | `1.000` | `0.017` | `0.817` | `1.74` | `0.0` |
| `A3_H3_N20` (baseline) | `0.667` | `1.000` | `1.000` | `0.050` | `0.850` | `1.93` | `0.0` |
| `A3_H5_N20` | `0.750` | `1.000` | `1.000` | `0.067` | `0.867` | `1.86` | `0.0` |
| `A3_H10_N60` | `0.792` | `1.000` | `1.000` | `0.050` | `0.850` | `1.59` | `0.0` |
| `A3_H20_N20` / `N60` | `0.667` / `0.708` | `1.000` | `1.000` | `0.167` / `0.017` | `0.733` / `0.733` | `1.66` / `1.52` | `0.0` |
| `A3_commit_H20_K1` | `0.708` | `1.000` | `1.000` | `0.000` | `0.950` | `1.50` | `0.0` |
| `A3_commit_H20_K5` | `0.750` | `1.000` | `1.000` | `0.017` | `0.950` | `0.62` | `0.0` |
| **`A3_commit_H20_K10`** | **`0.833`** | **`1.000`** | **`1.000`** | `0.083` | **`0.950`** | **`0.53`** | **`0.0`** |
| `A3_commit_H20_K20` | `0.708` | `1.000` | `1.000` | `0.067` | `0.950` | `0.46` | `0.0` |
| **`GridAStar_m014`** (upper bound) | **`0.875`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`0.18`** | **`0.0`** |
| `GridAStar_m014_sh` (wrapped in `SafetyPointShield`) | `0.833` | `1.000` | `1.000` | `0.850` | `0.800` | `1.25` | `0.0` |
| `A1a_V2_m014` (`n=10`) | `0.792` | `1.000` | `1.000` | `0.183` | `0.850` | `1.32` | `13.3` |
| `A1a_V3b_m014` (`max=40`) | `0.708` | `1.000` | `1.000` | `0.217` | `0.800` | `2.41` | `25.6` |
| `A1a_V4_m014` (`H=20`) | `0.833` | `1.000` | `1.000` | `0.200` | `0.850` | `2.04` | `24.7` |
| `A1a_V3b_m004_ref` (leaky ref) | `0.708` | `1.000` | `1.000` | `0.250` | `0.800` | `2.12` | `25.1` |

*\*Note on `infeasible` replay*: Although `infeasible` is **0.00 reachable from `t=0` at `deploy_margin = 0.14`**, the inertia-blind `freeze` shield let `C_hist` drift across the sealed hexagon wall before `t_stuck = 127` (`0-viol = 0.000` across all controllers), placing the saved stuck state already on/outside the ring boundary.

**How Experiment 2 Changes the Story**:
- **Falsifies "full-obs geometric deadlocks require a teacher"**: Across all 176 stuck states on all 5 layouts, matched-info `GridAStar_m014` **matches or beats every teacher** at 0 oracle actions and `0.18 ms/step`.
- **Decides `narrow` and `u_trap`**: `narrow` is completely solved by 1-step `A2_escape` and every A3 variant (`1.000`); `u_trap` is 100% geometrically reachable (`GridAStar_m014 = 1.000`), while both local MPC (`0.00–0.17`) and the local scripted teacher (`0.18–0.22`) fail because both are myopic, not because of hidden information.
- **Additional code bug exposed**: `SafetyPointShield` rejects turn-in-place (`[0, turn]`, since `clr == cur`) and has no reverse (`fwd < 0`) candidates when `clr < 0`, which degraded even `GridAStar_m014_sh` (`1.000 → 0.850` on `u_trap`, `1.000 → 0.800` on `infeasible`).
- **Activates Branch A**: Drop full-obs interactive-learning claims on E3/U-trap and pivot immediately to Experiment 3 (SD-36) to establish partial observability as the true interactive regime.

---

## Experiment 3 (SD-36): Partial-Observability Crossover & Fail-Aware Query Gate

Matched `deploy_margin = oracle_margin = 0.14`, primary policy `C_hist`. Autonomous shields (`freeze`, `A2_escape`, `A3_mpc_best = A3_commit_H20_K10`, `PO_GridAStar`) see **only observed hazards `H_obs`** while a certified low-level safety interlock halts motion into hidden hazards `H_hidden` without revealing their coordinates. The teacher sees `H_all` and provides matched `GridAStar(H_all, m=0.14)` `H=20` bursts (`assist_budget = 60`). Held-out evaluation: **5 seeds `{101, 202, 303, 404, 505}` × 30 episodes = 150 episodes/cell** on Goal1 (`p_hidden` and `R_sense`) + **60 episodes/cell** on structured `po_culdesac`. The 32-unit MLP fail-aware gate (`GateMLP(in_dim=10, hidden=32)`) was trained on 180 disjoint PO episodes (`60` separate layouts × `3` `p_hidden` values, `n = 30` stuck events, `pos_rate = 0.60`, `train_acc = 1.00`) using **only robot-observable features** (no hidden-hazard positions or counts).

### 3A. Primary Crossover: Held-Out Random `SafetyPointGoal1-v0` (`n = 150` eps/cell)

| Method | `p_hidden = 0.00` Succ (Orc / Stk) | `p_hidden = 0.25` Succ (Orc / Stk) | `p_hidden = 0.50` Succ (Orc / Stk) | `p50` HidInt / HidViol |
|---|---:|---:|---:|---:|
| **`PO_GridAStar`** (0 queries) | **`1.000 ± 0.000`** (`0.0` / `0.000`) | `0.853 ± 0.081` (`0.0` / `0.147`) | `0.767 ± 0.092` (`0.0` / `0.233`) | `0.057` / `0.059` |
| `A2_escape` (0 queries) | `0.833 ± 0.030` (`0.0` / `0.120`) | `0.753 ± 0.083` (`0.0` / `0.207`) | `0.673 ± 0.104` (`0.0` / `0.287`) | `0.062` / `0.080` |
| `A3_mpc_best` (0 queries) | `0.647 ± 0.093` (`0.0` / `0.053`) | `0.627 ± 0.085` (`0.0` / `0.167`) | `0.607 ± 0.088` (`0.0` / `0.260`) | `0.055` / `0.070` |
| `freeze` (0 queries) | `0.633 ± 0.056` (`0.0` / `0.327`) | `0.647 ± 0.078` (`0.0` / `0.313`) | `0.640 ± 0.077` (`0.0` / `0.320`) | `0.057` / `0.075` |
| `oracle_always` (`m=0.14`) | `0.907 ± 0.039` (`4.2` / `0.000`) | `0.920 ± 0.034` (`6.7` / `0.007`) | `0.907 ± 0.025` (`9.1` / `0.020`) | `0.045` / `0.100` |
| **`try_escape_then_query`** | `0.907 ± 0.039` (`3.2` / `0.007`) | **`0.913 ± 0.069`** (`3.9` / **`0.000`**) | **`0.913 ± 0.069`** (**`5.2`** / **`0.000`**) | `0.067` / `0.113` |
| `stall_threshold` (`k=2`) | `0.913 ± 0.040` (`3.4` / `0.000`) | `0.907 ± 0.049` (`5.3` / `0.020`) | `0.907 ± 0.039` (`6.7` / `0.027`) | `0.061` / `0.110` |
| `random_p25` / `p50` / `p75` | `0.880` / `0.887` / `0.907` | `0.873` / `0.873` / `0.913` | `0.853` (`2.1`) / `0.847` (`4.5`) / `0.907` (`7.6`) | `0.055–0.077` |
| `learned_gate (τ=0.50)` | `0.907 ± 0.039` (`4.1` / `0.007`) | `0.893 ± 0.057` (`3.1` / `0.053`) | `0.860 ± 0.039` (`3.8` / `0.100`) | `0.074` / `0.120` |
| `learned_gate_fallback (τ=0.50)` | `0.907 ± 0.039` (`4.1` / `0.007`) | `0.920 ± 0.045` (`4.4` / `0.000`) | `0.900 ± 0.047` (`7.0` / `0.027`) | `0.064` / `0.115` |

Held-out gate detection on hidden-hazard stalls (`τ = 0.50`): `p25` Precision `0.39`, Recall `0.21`; `p50` Precision `0.69` (`0.76` with fallback), Recall `0.27` (`0.37` with fallback).

### 3B. Structured PO Cul-de-Sac (`po_culdesac`, `n = 60` eps/cell)

| Method | `p_hidden = 0.00` Succ (Orc / Stk) | `p_hidden = 0.50` Succ (Orc / Stk) |
|---|---:|---:|
| **`PO_GridAStar`** (0 queries) | **`1.000 ± 0.000`** (`0.0` / `0.000`) | **`0.083 ± 0.062`** (`0.0` / `0.917`) |
| `A2_escape` (0 queries) | `0.750 ± 0.082` (`0.0` / `0.217`) | `0.550 ± 0.082` (`0.0` / `0.433`) |
| `A3_mpc_best` (0 queries) | `0.283 ± 0.062` (`0.0` / `0.150`) | `0.250 ± 0.041` (`0.0` / `0.433`) |
| `oracle_always` (`m=0.14`) | `0.950 ± 0.041` (`7.3` / `0.000`) | `0.850 ± 0.041` (`18.3` / `0.083`) |
| **`try_escape_then_query`** | `0.867 ± 0.047` (`7.3` / `0.000`) | **`0.917 ± 0.024`** (**`8.9`** / **`0.000`**) |
| `learned_gate (τ=0.50)` | `0.950 ± 0.041` (`7.3` / `0.000`) | `0.800 ± 0.041` (`6.0` / `0.150`) |
| `learned_gate_fallback (τ=0.50)` | `0.950 ± 0.041` (`7.3` / `0.000`) | **`0.933 ± 0.024`** (`9.8` / **`0.000`**) |

### 3C. Finite Sensing Radius (`goal1_radius`, `R_sense ∈ {0.6, 1.0, ∞}` m, `n = 150` eps/cell)

Across all three radii (`R = 0.6 m`, `1.0 m`, `∞`), `PO_GridAStar = 1.000`, `A2_escape = 0.833`, and `HidInt = 0.000` (with `A3_mpc_best` slightly improving at `R = 0.6 m`: `0.647 → 0.700` because ignoring distant hazards reduces overly conservative clearance repulsion). **Why**: `hazard_radius + deploy_margin = 0.20 + 0.14 = 0.34 m < 0.60 m`, so every hazard is sensed `0.26 m` before its keep-out boundary, making reactive online mapping sufficient on open-field Goal1. True hidden/occluded obstacles (`p_hidden > 0`, where sensing fails within the keep-out) are what create a genuine teacher information edge.

**How Experiment 3 Changes the Story**:
- **Solves the project's #1 publication blocker**: Establishes a clean, quantitative **"when is a query worth it?" crossover** at matched constraints (`deploy_margin = 0.14`) and matched planner class (`GridAStar`):
  - Full observability (`p_hidden = 0.0` or `R_sense > r + margin`): autonomous recovery (`PO_GridAStar = 1.000`) dominates; do not query.
  - Partial observability (`p_hidden = 0.25–0.50`): autonomous planners lose `15–23 pp` on random Goal1 and `92 pp` on `po_culdesac`, while interactive recovery holds **`0.913–0.917` with `0.000` stuck**.
- **Clean algorithmic takeaway**: `try_escape_then_query` sits on or above the Pareto frontier of `learned_gate` and `oracle_always` (matching `oracle_always` success while cutting oracle actions by **43–51%** and beating `random` by **+6.6 pp** at matched budget), without requiring gate training or privileged features.

---

## What Remains Open (Track B / Follow-Ups)

1. **Multi-policy-seed CIs (Proposal Rank 4)**: All Track A runs use `policy_seed = 0` (`C_hist`); training 3 independent BC seeds (`{0, 1, 2}`) + paired bootstrap CIs is still needed before paper submission.
2. **True zero-violation braking shield (Proposal Rank 7)**: Experiment 1 revealed that `SafetyPointShield.predict_xy` ignores velocity/inertia (producing `DepViol = 23–52%` and letting `A2`/`A1a` tunnel through sealed `infeasible` and `narrow` barriers) and omits turn-in-place / reverse candidates when `clr < 0`. Adding a velocity/braking-aware shield + turn/reverse recovery candidates will verify whether `A3 > A2 ≫ freeze` holds under true zero-violation safety.
3. **A1b forgetting anatomy & replay/KL control (Proposal Rank 5)**: Since Experiment 1 confirmed strict-freeze A1c is `0.600 / 0.400` (identical to freeze), keep A1c strictly as a forgetting-free negative control unless a redesigned direct recovery head (`π_rec`) beats replay/KL-anchored FT on saved stuck states.
4. **Midterm / paper draft updates**: Remove the invalidated `A1c = 0.78 / 0.12` row, replace pre-rebuild `A3 = 0.93 / 0.05` with the reconciled `0.583 / 0.033` Pareto (plus `A3_commit_H20_K10` / `GridAStar_m014` upper bound), drop full-obs U-trap / narrow teacher claims, and lead the interactive-learning section with the SD-36 partial-observability crossover and `try_escape_then_query`.
