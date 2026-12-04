# Strengthening Results — Track C (Experiments 5 & 6)

Summary of Experiments 5 and 6 run on branch `cursor/exp-strengthen-track-c-3d15` under matched constraints (`oracle_margin = deploy_margin`).

## Result Files & Scripts

- `safe_demo_expts/scripts/run_exp5_forgetting_a1c.py` → `results/exp5_forensic_audit.json`, `results/exp5_forgetting_a1c.json`
- `safe_demo_expts/scripts/run_exp6a_nav_margin_ladder.py` → `results/exp6a_nav_margin_ladder.json`
- `safe_demo_expts/scripts/run_exp6b_sawyer_protocol.py` → `results/exp6b_sawyer_protocol.json`, `results/exp6b_sawyer_exit_control.json`

## Experiment 5: A1b Forgetting Anatomy & A1c vs Replay/KL-Anchored Control

1. **Forensic audit (`results/exp5_forensic_audit.json`):**
   - Pre-rebuild `docs/s1-paper-bakeoff-c-hist.json` `A1b_postft` (`0.42/0.55, reject 0.06, len 81, cost 0.0`) is bit-for-bit identical (to 16 decimals on seeds 77/177) to pre-rebuild `docs/s1-gated-recovery-c-hist.json` `A1b_naive_ft` (oracle-only), and matches the `reject≈0.05–0.06, cost=0.0, len≈76` signature of **un-finetuned `base_auto`** in pre-rebuild `docs/s1-minidagger.json`. Thus that signature was a pre-rebuild evaluator mismatch, not caused by `mix_original_demos=true`.
   - Post-rebuild `A1c_gated_residual = 0.783/0.117` in `results/s1_gated_recovery_C_hist.json` was **100% caused by a shield-swap leak** in `evaluate_flexible.py` line 225 (`oracle_exec_shield` swaps `freeze` for `escape_mode=True` whenever `use_recovery_fn` fires): `A1c_zero_residual_leaky` (`δ ≡ 0`) reproduces `0.783±0.062` (stuck `0.100`), while strict-freeze drops saved `A1c` right back to `0.600±0.082` (identical to `freeze`).
   - Across 3 policy seeds, **72/72 (100%)** of Nav stuck states under strict `freeze` have `clearance < -0.02` (mean `-0.170` m), where `SafetyPointShield(escape_mode=False)` permanently rejects every action (`0.000` recovery for all policies).

2. **Controlled comparison on one frozen correction buffer (`results/exp5_forgetting_a1c.json`, 180 eps/condition across 3 policy seeds × 3 eval seeds × 20 eps):**
   - `Frozen_BC`: `0.600` overall, `1.000` non-stuck eps, `0.000` strict-freeze stuck recovery, **`0.819` allow-exit stuck recovery** (no escape synthesis).
   - `A1b_only_lr5e4`: `0.406` overall, **`0.537` non-stuck eps** (genuine forgetting), `0.655` allow-exit stuck recovery.
   - Replay (`1:10` lr=5e-4: `0.539` overall, `0.824` non-stuck, `0.777` allow-exit), L2 anchor (`0.567` / `0.806` / `0.681`), KL anchor (`0.522` / `0.795` / `0.710`), and low LR (`0.578` / `0.767` / `0.667`) strongly mitigate forgetting, but none outperforms `Frozen_BC`.
   - Debugged `A1c_residual` (`0.832–0.833` allow-exit) and `A1c_direct` (`0.793–0.846` allow-exit) preserve `1.000` non-stuck competence but do not meaningfully beat `A1c_zero_residual` (`0.819`) on Nav.

## Experiment 6: Offline Relabel (Mode C) vs Deploy Shield vs Interaction

1. **Nav margin ladder (`results/exp6a_nav_margin_ladder.json`, 5,184 eps, 108 eps/cell, `demo_margin=0.04`):**
   - `deploy_margin ∈ {0.10, 0.14, 0.20, 0.26}` → `illegal_rate ∈ {22.9%, 26.5%, 32.0%, 37.7%}`.
   - `Mode C + freeze` (`0.713, 0.593, 0.500, 0.444`) **never substitutes** for `Mode B + A2_escape` (`0.806, 0.759, 0.704, 0.574`; deficit `−9.3` to `−20.4` pts).
   - `A3_mpc` cuts stuck to `0.000–0.028` across all margins on Modes B/C, but loses `10–25` pts of success to `A2_escape` at `0.10–0.20` from non-stuck timeouts before tying at `0.26` (`0.574`).

2. **Sawyer `reach-v3` audit + single-pillar + dual-pillar (`results/exp6b_sawyer_protocol.json`, `results/exp6b_sawyer_exit_control.json`, 180 eps/cell):**
   - **Audit:** `TabletopShield._mpc` has **`0.0000` override rate** across all 3 Sawyer layouts and all modes A/B/C because it seeds `best_score = 8.0*clr(pred0) - dist(pred0)` from `_escape` while mixing 50% of the rejected `a_prop` into `seq[0]`. Fixing this (`A3_mpc_fixed`, H=8 hard-constrained) jumps Mode B from `0.583 → 0.661` (single-pillar), `0.544 → 0.728` (dual-pillar), and `0.367 → 0.650` (repo-cfg `(0.0, 0.72), r=0.08`).
   - **Mode C + freeze fails on Sawyer** (`0.306` single-pillar, `0.139` dual-pillar — worse than `Mode B + freeze` `0.444 / 0.267`).
   - **Harder dual-pillar corridor (`(±0.12, 0.78), r=0.05`, `51.3%` illegal, Mode B):** `freeze` `0.267`, `freeze_allow_exit (no A1c)` `0.294`, `A1b_ft_only` `0.000`, `A1b_ft_replay` `0.372`, `A2_escape` `0.544`, **`A1c_direct_exit` `0.678`** (+38.4 pts over exit control, +13.4 over `A2_escape`!), **`A3_mpc_fixed` `0.728`**, `A1a_oracle` `0.733`, **`3D_detour_planner` `0.950`**.
