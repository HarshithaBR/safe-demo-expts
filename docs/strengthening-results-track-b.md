# Strengthening Experiments — Track B Results (Experiments #4 and #7)

Summary of Track B experiments on branch `cursor/strengthen-track-b-7208` (`SafetyPointGoal1-v0`, `deploy_margin=0.14`, `max_steps=500`, `stuck_horizon=40`).

## Artifacts

- Scripts/modules: `safe_demo_expts/scripts/run_exp4_multiseed_ci.py`, `safe_demo_expts/scripts/run_exp7_safety_audit.py`, `safe_demo_expts/shield/braking_shield.py`, `safe_demo_expts/stats_utils.py`, `safe_demo_expts/interventions/variants.py` (`V_backoff`), `safe_demo_expts/pipelines/evaluate_flexible.py`, `safe_demo_expts/scenarios/__init__.py` (MuJoCo E3 layout override fix).
- Result JSONs (new files alongside existing results):
  - `results/exp4_checkpoints.json`
  - `results/exp4_bakeoff_multiseed.json`
  - `results/exp4_assists_multiseed.json`
  - `results/exp4_budget_curves_multiseed.json`
  - `results/exp4_matrix_multiseed.json`
  - `results/exp7_safety_audit.json`

## Key Findings

### Experiment 4: Multi-Seed & Multi-Policy-Seed CIs (3 policy seeds × 5 eval seeds × 20 eps = 300 eps/cell)
- **Locked nav bake-off (`C_hist`, `C_nohist` [queued step], `A_nohist`):**
  - `C_hist`: `A2_escape` `0.860 [0.820, 0.897]` succ / `0.133` stuck / `17.08` cost vs `A3_mpc` `0.570 [0.513, 0.627]` succ / `0.013` stuck / `1.68` cost (`p=8.6e-22` succ, `p=5.6e-9` stuck).
  - `A1c_gated_residual` is genuinely non-null on all three policies (`C_hist` `0.727/0.083`, `C_nohist` `0.743/0.083`, `A_nohist` `0.677/0.110`; all `p < 2e-12` vs `freeze` and `p < 7e-8` vs `A1b_postft`), but incurs high hazard cost (`53.8–63.5`) and trails `A2_escape`.
  - `A2_escape` vs `A1a_m14` is statistically tied on success across all three policies (`p=0.125–0.50`).
- **Assists & `V_backoff` under `freeze`:** With `max_interventions=5` (avoiding the `max_interventions=3` truncation in SD-28 that capped holds at `2+4+8`), `V_backoff` (`0.797/0.090 @ 5.23` oracle acts on `C_hist`) is statistically tied with `V3b` (`0.823/0.063 @ 17.55`, `p=0.152`) while saving 70% of oracle actions. On budget curves (`B ∈ {10, 20}`), `V_backoff` strictly dominates `V3b` and `V4` on stuck across all three policies (`C_hist` `B=20`: `0.090` vs `0.220/0.227`, `p ≤ 2.2e-10`).
- **Matrix (`A/B/C × hist × {low, mid, high}`):** History modestly lifts Mode C under `escape` (`+5.3 pp p=0.044` on `mid`, `+8.0 pp p=9.4e-4` on `high`), severely hurts Mode B (`-15.0 pp p=3.0e-9` on `mid`), and Mode A (`0.90–0.93`) beats `C_hist` (`0.85–0.90`). Under `freeze`, all six cells cluster at `0.54–0.58`.

### Experiment 7: Safety-Violation Audit, Braking Shield & Noisy Geometry (`C_hist`, `n=60`/cell)
- **Root cause of `mean_episode_cost`:** 100% of Goal1 hazard entries under kinematic shields (`24/24` `freeze`, `24/24` `A2`, `9/9` `A3`) are inertia coasting after shield rejection (`a=[0,0]` coasts `0.53·v` m up to `0.71 m`; `A2` lacks `a[0]<0` braking candidates), with `93–99%` of cost steps from dwelling inside `r_haz = 0.20 m`.
- **Braking-aware shield (`a_max=4.0 m/s²`):** Drives physical cost to **0.00 across 100% of episodes** on Goal1 and all four fixed E3 layouts. Goal1 raw success drops `0.850 → 0.633` (`p=0.0002`, exposing ~22 pp of soft-penetration shortcuts), yet `A2_braking` achieves the highest safety-weighted success (`0.633` vs kinematic `A2` `0.583`). On E3 `infeasible`, kinematic `A2`/`A1a` cheated via inertia (`0.683–0.800` succ, `cost=32–44`) while all braking shields stay at `0.000` succ / `0.00` cost.
- **Gaussian hazard-pose noise (`σ ∈ {0, 0.03, 0.06, 0.10}` m):** Up to `σ = 0.06 m`, `A2_braking` maintains `cost ≤ 0.07` and `zc_succ ≥ 0.617`. At `σ = 0.10 m`, `A3_mpc` cost surges to `45.1` and `A2_braking` to `30.9`, while exact-geometry `A1a_exact_escape` beats noisy `A2_escape` on stuck (`0.050` vs `0.150`, `p=0.031`) and beats `A3_mpc` on both success (`+31.7 pp, p<1e-4`) and cost (`-27.1, p=0.041`).
