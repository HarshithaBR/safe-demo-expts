#!/usr/bin/env python3
"""
Experiment 4: Multi-seed & multi-policy-seed statistical hardening.

3 BC policy seeds {0, 1, 2} (trained on the same 40-traj demo bank, different train/val
splits and weight init) x 5 eval seeds {7, 77, 177, 277, 377} x 20 episodes = 300 eps/cell.

Modular parts (run individually or all together via --part):
  - checkpoints: ensure 3 policy seeds for all needed specs (never overwrites seed0)
  - bakeoff:     locked nav bake-off (freeze, A1a_m14, A1a_m04, A1b_postft, A1c_gated_residual, A2_escape, A3_mpc)
                 on C_hist, C_nohist, A_nohist (includes queued C_nohist A1c step)
  - assists:     V1-V4 + V_backoff under freeze on A_nohist, C_nohist, C_hist (+ legacy A_nohist m04/max3 check)
  - budgets:     budget curves {0,5,10,20,40,80} for V2, V3b, V4, V_backoff on A_nohist, C_nohist, C_hist
  - matrix:      A/B/C x hist x {low, mid, high} under escape (+ mid under freeze), replacing s1-matrix-results.json
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from safe_demo_expts.data.generate_safety_point_demos import (
    filter_dataset,
    generate_demos,
    load_demos_npz,
    s1_margin_pair,
)
from safe_demo_expts.models.bc import BCPolicy, finetune_bc, train_bc
from safe_demo_expts.models.gated_recovery import act_with_residual, save_residual, train_residual
from safe_demo_expts.pipelines.evaluate_flexible import evaluate_flexible
from safe_demo_expts.scripts._s1_common import ROOT, demo_path, dump_result, resolve_path
from safe_demo_expts.stats_utils import (
    bootstrap_ci,
    paired_binary_summary,
    paired_permutation_test,
    stratified_bootstrap_ci,
)
from safe_demo_expts.util_ckpt import load_policy, resolve_policy_path, save_policy


DEFAULT_POLICY_SEEDS = [0, 1, 2]
DEFAULT_EVAL_SEEDS = [7, 77, 177, 277, 377]
CORE_POLICIES = [
    {"tag": "C_hist", "illegal_level": "mid", "mode": "C", "use_history": True},
    {"tag": "C_nohist", "illegal_level": "mid", "mode": "C", "use_history": False},
    {"tag": "A_nohist", "illegal_level": "mid", "mode": "A", "use_history": False},
]
MATRIX_MID_EXTRA = [
    {"tag": "A_hist", "illegal_level": "mid", "mode": "A", "use_history": True},
    {"tag": "B_nohist", "illegal_level": "mid", "mode": "B", "use_history": False},
    {"tag": "B_hist", "illegal_level": "mid", "mode": "B", "use_history": True},
]


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT)).decode().strip()
    except Exception:
        return "unknown"


def _load_or_gen_demo_seed0(demo_dir: Path, illegal: str, deploy_margin: float = 0.14) -> Dict[str, Any]:
    path = demo_path(demo_dir, illegal, n_demos=40, seed=0)
    demo_m, deploy_m = s1_margin_pair(illegal, deploy_margin=deploy_margin)
    if path.exists():
        raw = load_demos_npz(path)
        meta = dict(raw.get("meta") or {})
        meta.setdefault("demo_margin", demo_m)
        meta.setdefault("deploy_margin", deploy_m)
        meta.setdefault("illegal_rate", float(np.mean(raw["reject_deploy"])) if len(raw["reject_deploy"]) else 0.0)
        raw["meta"] = meta
        return raw
    print(f"[exp4] generating demo bank {path}...")
    return generate_demos(
        n_traj=40,
        deploy_margin=deploy_m,
        demo_margin=demo_m,
        seed=0,
        max_steps=500,
        env_id="SafetyPointGoal1-v0",
        save_path=path,
    )


def ensure_multiseed_checkpoint(
    spec: Dict[str, Any],
    policy_seed: int,
    ckpt_dir: Path,
    demo_dir: Path,
    epochs: int = 60,
    deploy_margin: float = 0.14,
) -> Dict[str, Any]:
    """
    Ensure BC checkpoint for (illegal_level, mode, use_history, policy_seed) trained on
    the SAME seed=0 40-traj demo bank. Never overwrites existing checkpoints.
    """
    illegal = spec["illegal_level"]
    mode = spec["mode"]
    use_history = bool(spec["use_history"])
    ckpt = resolve_policy_path(ckpt_dir, illegal, mode, use_history, seed=policy_seed)
    if ckpt.exists():
        _, meta = load_policy(ckpt, device="cpu")
        return {"tag": spec["tag"], "policy_seed": policy_seed, "ckpt": str(ckpt), "cached": True, "meta": meta}

    raw = _load_or_gen_demo_seed0(demo_dir, illegal=illegal, deploy_margin=deploy_margin)
    ds = filter_dataset(raw, mode=mode)
    torch.set_num_threads(1)
    policy, train_metrics = train_bc(
        obs=ds["obs"],
        actions=ds["actions"],
        reject=ds["reject_deploy"],
        traj_id=ds["traj_id"],
        use_history=use_history,
        epochs=epochs,
        batch_size=256,
        lr=1e-3,
        device="cpu",
        seed=policy_seed,
        val_frac=0.2,
    )
    demo_m, deploy_m = s1_margin_pair(illegal, deploy_margin=deploy_margin)
    meta = {
        "illegal_level": illegal,
        "mode": mode,
        "use_history": use_history,
        "history": use_history,
        "seed": policy_seed,
        "demo_seed": 0,
        "obs_dim": int(ds["obs"].shape[1]),
        "act_dim": int(ds["actions"].shape[1]),
        "history_extra": int(getattr(policy, "history_extra", 0)),
        "deploy_margin": deploy_m,
        "demo_margin": demo_m,
        "illegal_rate": float(raw["meta"].get("illegal_rate", 0.0)),
        "kept_frac": float(ds["kept_frac"]),
        "env_id": "SafetyPointGoal1-v0",
        "tag": spec["tag"],
        **train_metrics,
    }
    save_policy(policy, ckpt, meta=meta, write_sidecar=True)
    return {"tag": spec["tag"], "policy_seed": policy_seed, "ckpt": str(ckpt), "cached": False, "meta": meta}


def _aggregate_multiseed_episodes(
    records_by_pseed: Dict[int, List[Dict[str, Any]]],
    keys: Sequence[str] = (
        "success",
        "terminal_stuck",
        "ever_stuck",
        "assisted_success",
        "unassisted_success",
        "oracle_actions",
        "interventions",
        "reject_rate",
        "cost",
        "length",
    ),
) -> Dict[str, Any]:
    """
    Aggregate episodes across policy_seeds x eval_seeds.
    Computes:
      - stratified 95% bootstrap CI (resampling within each policy_seed stratum)
      - hierarchical 95% bootstrap CI (resampling policy_seeds AND episodes)
      - per_policy_seed means
      - flat sorted episode list keyed by (policy_seed, eval_seed, ep)
    """
    pseeds = sorted(records_by_pseed.keys())
    flat: List[Dict[str, Any]] = []
    for ps in pseeds:
        eps = sorted(records_by_pseed[ps], key=lambda r: (r["eval_seed"], r["ep"]))
        flat.extend(eps)

    out: Dict[str, Any] = {
        "n_policy_seeds": len(pseeds),
        "n_episodes": len(flat),
        "policy_seeds": pseeds,
    }
    for k in keys:
        groups = [[r[k] for r in sorted(records_by_pseed[ps], key=lambda x: (x["eval_seed"], x["ep"]))] for ps in pseeds]
        strat = stratified_bootstrap_ci(groups, n_boot=4000, seed=42, resample_groups=False)
        hier = stratified_bootstrap_ci(groups, n_boot=4000, seed=43, resample_groups=True)
        out[k] = {
            "mean": strat["mean"],
            "ci_low": strat["ci_low"],
            "ci_high": strat["ci_high"],
            "hier_ci_low": hier["ci_low"],
            "hier_ci_high": hier["ci_high"],
            "policy_seed_means": {str(ps): float(m) for ps, m in zip(pseeds, strat["group_means"])},
            "policy_seed_std": strat["group_std"],
            "n_total": strat["n_total"],
        }
    out["episodes"] = flat
    return out


def _paired_cells(cell_a: Dict[str, Any], cell_b: Dict[str, Any]) -> Dict[str, Any]:
    ea = cell_a["episodes"]
    eb = cell_b["episodes"]
    assert len(ea) == len(eb), f"length mismatch {len(ea)} vs {len(eb)}"
    # Verify exact episode alignment
    for ra, rb in zip(ea, eb):
        assert (ra["policy_seed"], ra["eval_seed"], ra["ep"]) == (
            rb["policy_seed"],
            rb["eval_seed"],
            rb["ep"],
        )
    return {
        "success": paired_binary_summary([r["success"] for r in ea], [r["success"] for r in eb]),
        "terminal_stuck": paired_binary_summary([r["terminal_stuck"] for r in ea], [r["terminal_stuck"] for r in eb]),
        "cost": paired_permutation_test([r["cost"] for r in ea], [r["cost"] for r in eb]),
        "oracle_actions": paired_permutation_test([r["oracle_actions"] for r in ea], [r["oracle_actions"] for r in eb]),
    }


def _eval_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    """Run one (policy_seed, eval_seed, method) evaluation job."""
    torch.set_num_threads(1)
    policy, _ = load_policy(job["ckpt_path"], device="cpu")
    recovery_fn = None
    if job.get("residual_path"):
        from safe_demo_expts.models.gated_recovery import load_residual

        residual, _ = load_residual(job["residual_path"], device="cpu")

        def _rec(obs, a_base, env, stuck_info):
            del a_base, env
            return act_with_residual(
                policy,
                residual,
                obs,
                prev_a=stuck_info.get("prev_action"),
                prev_rej=float(stuck_info.get("prev_reject", 0.0)),
                device="cpu",
            )

        recovery_fn = _rec

    ep_indices = job.get("episode_indices")
    if ep_indices is not None and len(ep_indices) == 0:
        return {
            "key": job["key"],
            "policy_seed": job["policy_seed"],
            "eval_seed": job["eval_seed"],
            "episodes": [],
        }

    m = evaluate_flexible(
        policy,
        n_episodes=int(job["n_eval"]),
        seed=int(job["eval_seed"]),
        deploy_margin=float(job["deploy_margin"]),
        oracle_margin=float(job["oracle_margin"]),
        stuck_horizon=int(job.get("stuck_horizon", 40)),
        device="cpu",
        max_steps=int(job.get("max_steps", 500)),
        env_id="SafetyPointGoal1-v0",
        shield=job["shield"],
        escape_mode=job.get("escape_mode"),
        intervention_variant=job.get("variant"),
        assist_budget=job.get("assist_budget"),
        max_interventions_per_episode=int(job.get("max_interventions", 5)),
        use_recovery_fn=recovery_fn,
        v2_n=int(job.get("v2_n", 10)),
        v3_agree_tol=float(job.get("v3_agree_tol", 0.35)),
        v3_disagree_tol=float(job.get("v3_disagree_tol", 0.45)),
        v3_max_steps=int(job.get("v3_max_steps", 40)),
        v4_horizon=int(job.get("v4_horizon", 20)),
        backoff_base=int(job.get("backoff_base", 2)),
        backoff_factor=float(job.get("backoff_factor", 2.0)),
        backoff_cap=int(job.get("backoff_cap", 40)),
        backoff_cell=float(job.get("backoff_cell", 0.25)),
        mpc_horizon=int(job.get("mpc_horizon", 3)),
        mpc_samples=int(job.get("mpc_samples", 20)),
        return_episode_metrics=True,
        episode_indices=ep_indices,
    )
    eps = m["episodes"]
    for r in eps:
        r["policy_seed"] = int(job["policy_seed"])
        r["eval_seed"] = int(job["eval_seed"])
    return {
        "key": job["key"],
        "policy_seed": int(job["policy_seed"]),
        "eval_seed": int(job["eval_seed"]),
        "episodes": eps,
    }


def _train_a1b_a1c_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    """Collect oracle buffers and train A1b_postft + A1c_gated_residual once per (tag, policy_seed)."""
    torch.set_num_threads(1)
    spec = job["spec"]
    ps = int(job["policy_seed"])
    ckpt_path = job["ckpt_path"]
    demo_dir = Path(job["demo_dir"])
    out_dir = Path(job["artifact_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    deploy_margin = float(job["deploy_margin"])
    oracle_margin = float(job["oracle_margin"])
    collect_episodes = int(job["collect_episodes"])
    ft_epochs = int(job["ft_epochs"])
    res_epochs = int(job["residual_epochs"])
    use_history = bool(spec["use_history"])
    tag = spec["tag"]

    policy, _ = load_policy(ckpt_path, device="cpu")

    # 1) A1b collect (escape + V3b at matched oracle_margin, matching run_s1_paper_bakeoff.py)
    collect_a1b = evaluate_flexible(
        policy,
        seed=21 + ps * 100,
        n_episodes=collect_episodes,
        deploy_margin=deploy_margin,
        oracle_margin=oracle_margin,
        stuck_horizon=40,
        device="cpu",
        max_steps=500,
        shield="escape",
        escape_mode=True,
        intervention_variant="V3b",
        assist_budget=40,
        max_interventions_per_episode=5,
        v3_disagree_tol=0.45,
        v3_max_steps=40,
        collect_oracle_buffer=True,
    )
    buf_b = collect_a1b["oracle_transitions"]
    n_ora_b = int(collect_a1b["n_oracle_transitions"])

    # Mix original demos (same seed=0 demo bank)
    raw = _load_or_gen_demo_seed0(demo_dir, illegal=spec["illegal_level"], deploy_margin=deploy_margin)
    ds = filter_dataset(raw, mode=spec["mode"])
    obs_ft, act_ft, rej_ft, traj_ft = buf_b["obs"], buf_b["actions"], buf_b["reject_deploy"], buf_b["traj_id"]
    if n_ora_b > 0 and len(ds["obs"]):
        offset = int(ds["traj_id"].max()) + 1
        obs_ft = np.concatenate([ds["obs"], obs_ft], axis=0)
        act_ft = np.concatenate([ds["actions"], act_ft], axis=0)
        rej_ft = np.concatenate([ds["reject_deploy"], rej_ft], axis=0)
        traj_ft = np.concatenate([ds["traj_id"], traj_ft + offset], axis=0)
    elif len(ds["obs"]):
        obs_ft, act_ft, rej_ft, traj_ft = ds["obs"], ds["actions"], ds["reject_deploy"], ds["traj_id"]

    ft_policy = copy.deepcopy(policy)
    ft_stats = {"ft_train_mse": float("nan"), "ft_n": 0.0}
    if len(obs_ft):
        ft_policy, ft_stats = finetune_bc(
            ft_policy,
            obs=obs_ft,
            actions=act_ft,
            reject=rej_ft,
            traj_id=traj_ft,
            use_history=use_history,
            epochs=ft_epochs,
            lr=5e-4,
            device="cpu",
            seed=ps,
        )
    ft_path = out_dir / f"{tag}_pseed{ps}_a1b_m14.pt"
    save_policy(ft_policy, ft_path, meta={"tag": tag, "policy_seed": ps, "n_oracle": n_ora_b, **ft_stats})

    # 2) A1c collect (freeze + V3b at matched oracle_margin, matching run_s1_gated_recovery.py)
    collect_a1c = evaluate_flexible(
        policy,
        seed=21 + ps * 100,
        n_episodes=collect_episodes,
        deploy_margin=deploy_margin,
        oracle_margin=oracle_margin,
        stuck_horizon=40,
        device="cpu",
        max_steps=500,
        shield="freeze",
        escape_mode=False,
        intervention_variant="V3b",
        assist_budget=40,
        max_interventions_per_episode=5,
        v3_disagree_tol=0.45,
        v3_max_steps=40,
        collect_oracle_buffer=True,
    )
    buf_c = collect_a1c["oracle_transitions"]
    n_ora_c = int(collect_a1c["n_oracle_transitions"])
    residual, rstats = train_residual(
        policy,
        obs=buf_c["obs"],
        oracle_actions=buf_c["actions"],
        reject=buf_c.get("reject_deploy"),
        use_history=use_history,
        traj_id=buf_c.get("traj_id"),
        a_base=buf_c.get("a_base"),
        epochs=res_epochs,
        lr=1e-3,
        hidden=64,
        device="cpu",
        seed=ps,
    )
    res_path = out_dir / f"{tag}_pseed{ps}_a1c_m14.pt"
    save_residual(residual, res_path, meta={"tag": tag, "policy_seed": ps, "n_oracle": n_ora_c, **rstats})

    return {
        "tag": tag,
        "policy_seed": ps,
        "ft_path": str(ft_path),
        "ft_stats": ft_stats,
        "n_oracle_a1b": n_ora_b,
        "n_ft_transitions": int(len(obs_ft)),
        "res_path": str(res_path),
        "res_stats": rstats,
        "n_oracle_a1c": n_ora_c,
    }


def _run_pool(fn, jobs: List[Dict[str, Any]], workers: int, label: str, eps_fn=None) -> List[Dict[str, Any]]:
    t_start = time.time()
    out: List[Dict[str, Any]] = []
    total_eps = sum(eps_fn(j) for j in jobs) if eps_fn else len(jobs)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, j): j for j in jobs}
        done = 0
        done_eps = 0
        step = max(1, len(jobs) // 12)
        for fut in as_completed(futs):
            j = futs[fut]
            out.append(fut.result())
            done += 1
            done_eps += eps_fn(j) if eps_fn else 1
            if done % step == 0 or done == len(jobs):
                el = time.time() - t_start
                rate = done_eps / max(el, 1e-3)
                rem = (total_eps - done_eps) / max(rate, 1e-3)
                print(
                    f"[{label}] {done}/{len(jobs)} jobs ({done_eps}/{total_eps}) elapsed={el:.0f}s rate={rate:.2f}/s ETA={rem:.0f}s",
                    flush=True,
                )
    return out


def _merge_memoized(
    base_records: List[Dict[str, Any]],
    subset_records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge re-simulated subset episodes into base episodes (bit-for-bit exact)."""
    sub_map = {(r["policy_seed"], r["eval_seed"], r["ep"]): r for r in subset_records}
    merged: List[Dict[str, Any]] = []
    for rb in base_records:
        k = (rb["policy_seed"], rb["eval_seed"], rb["ep"])
        merged.append(sub_map[k] if k in sub_map else copy.deepcopy(rb))
    return merged


def run_part_checkpoints(args) -> Dict[str, Any]:
    t0 = time.time()
    ckpt_dir = resolve_path("results/checkpoints")
    demo_dir = resolve_path("data/demos")
    policy_seeds = [0] if args.smoke else DEFAULT_POLICY_SEEDS
    epochs = 10 if args.smoke else 60

    all_specs = list(CORE_POLICIES) + list(MATRIX_MID_EXTRA)
    for lvl in ("low", "high"):
        for mode in ("A", "B", "C"):
            for hist in (False, True):
                all_specs.append(
                    {
                        "tag": f"{lvl}_{mode}_{'hist' if hist else 'nohist'}",
                        "illegal_level": lvl,
                        "mode": mode,
                        "use_history": hist,
                    }
                )

    # First ensure seed=0 demo banks exist for low, mid, high
    for lvl in ("mid", "low", "high"):
        _load_or_gen_demo_seed0(demo_dir, illegal=lvl, deploy_margin=0.14)

    rows = []
    for spec in all_specs:
        for ps in policy_seeds:
            r = ensure_multiseed_checkpoint(spec, ps, ckpt_dir, demo_dir, epochs=epochs, deploy_margin=0.14)
            print(
                f"  ckpt {spec['tag']:16s} pseed={ps} cached={r['cached']} "
                f"train_mse={r['meta'].get('train_mse', float('nan')):.4f} val_mse={r['meta'].get('val_mse', float('nan')):.4f}"
            )
            rows.append(r)

    payload = {
        "meta": {"experiment": "exp4_checkpoints", "git_sha": _git_sha(), "wall_clock_s": round(time.time() - t0, 2)},
        "checkpoints": rows,
    }
    out = dump_result(resolve_path("results/exp4_checkpoints.json"), payload)
    print(f"[exp4/checkpoints] wrote {out} in {time.time() - t0:.1f}s")
    return payload


def run_part_bakeoff(args) -> Dict[str, Any]:
    t0 = time.time()
    ckpt_dir = resolve_path("results/checkpoints")
    demo_dir = resolve_path("data/demos")
    art_dir = resolve_path("results/exp4_artifacts")
    policy_seeds = [0] if args.smoke else DEFAULT_POLICY_SEEDS
    eval_seeds = [7] if args.smoke else DEFAULT_EVAL_SEEDS
    n_eval = 4 if args.smoke else int(args.n_eval)
    collect_eps = 8 if args.smoke else 40
    ft_epochs = 8 if args.smoke else 25
    res_epochs = 15 if args.smoke else 40
    deploy_margin = 0.14

    # Ensure core checkpoints
    ckpt_map: Dict[Tuple[str, int], str] = {}
    for spec in CORE_POLICIES:
        for ps in policy_seeds:
            r = ensure_multiseed_checkpoint(spec, ps, ckpt_dir, demo_dir, epochs=60, deploy_margin=deploy_margin)
            ckpt_map[(spec["tag"], ps)] = r["ckpt"]

    # Step 1: Collect & train A1b + A1c once per (tag, policy_seed) in parallel
    train_jobs = [
        {
            "spec": spec,
            "policy_seed": ps,
            "ckpt_path": ckpt_map[(spec["tag"], ps)],
            "demo_dir": str(demo_dir),
            "artifact_dir": str(art_dir),
            "deploy_margin": deploy_margin,
            "oracle_margin": deploy_margin,
            "collect_episodes": collect_eps,
            "ft_epochs": ft_epochs,
            "residual_epochs": res_epochs,
        }
        for spec in CORE_POLICIES
        for ps in policy_seeds
    ]
    print(f"[exp4/bakeoff] collecting + training A1b & A1c for {len(train_jobs)} checkpoints on {args.workers} workers...")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        trained_list = list(ex.map(_train_a1b_a1c_worker, train_jobs))
    trained = {(r["tag"], r["policy_seed"]): r for r in trained_list}

    # Step 2: Launch all eval jobs in parallel
    eval_jobs: List[Dict[str, Any]] = []
    for spec in CORE_POLICIES:
        tag = spec["tag"]
        for ps in policy_seeds:
            ckpt = ckpt_map[(tag, ps)]
            tr = trained[(tag, ps)]
            method_defs = [
                ("freeze", dict(ckpt_path=ckpt, shield="freeze", escape_mode=False, variant=None, oracle_margin=deploy_margin)),
                ("A1a_m14", dict(ckpt_path=ckpt, shield="escape", escape_mode=True, variant="V3b", assist_budget=40, oracle_margin=deploy_margin)),
                ("A1b_postft", dict(ckpt_path=tr["ft_path"], shield="freeze", escape_mode=False, variant=None, oracle_margin=deploy_margin)),
                ("A1c_gated_residual", dict(ckpt_path=ckpt, residual_path=tr["res_path"], shield="freeze", escape_mode=False, variant=None, oracle_margin=deploy_margin)),
                ("A2_escape", dict(ckpt_path=ckpt, shield="escape", escape_mode=True, variant=None, oracle_margin=deploy_margin)),
                ("A3_mpc", dict(ckpt_path=ckpt, shield="mpc", escape_mode=None, variant=None, oracle_margin=deploy_margin, mpc_horizon=3, mpc_samples=20)),
            ]
            if tag in ("C_hist", "A_nohist"):
                method_defs.append(
                    ("A1a_m04", dict(ckpt_path=ckpt, shield="escape", escape_mode=True, variant="V3b", assist_budget=40, oracle_margin=0.04))
                )
            for mname, mkw in method_defs:
                for es in eval_seeds:
                    eval_jobs.append(
                        {
                            "key": (tag, mname),
                            "policy_seed": ps,
                            "eval_seed": es,
                            "n_eval": n_eval,
                            "deploy_margin": deploy_margin,
                            **mkw,
                        }
                    )

    print(f"[exp4/bakeoff] running {len(eval_jobs)} eval units ({len(eval_jobs) * n_eval} episodes) on {args.workers} workers...", flush=True)
    results = _run_pool(_eval_worker, eval_jobs, args.workers, "exp4/bakeoff", eps_fn=lambda j: int(j["n_eval"]))

    # Organize
    grouped: Dict[str, Dict[str, Dict[int, List[Dict[str, Any]]]]] = {}
    for res in results:
        tag, mname = res["key"]
        grouped.setdefault(tag, {}).setdefault(mname, {}).setdefault(res["policy_seed"], []).extend(res["episodes"])

    agg: Dict[str, Dict[str, Any]] = {}
    for tag, mdict in grouped.items():
        agg[tag] = {mname: _aggregate_multiseed_episodes(ps_map) for mname, ps_map in mdict.items()}

    # Paired tests within each policy
    paired_within: Dict[str, Any] = {}
    for tag, mdict in agg.items():
        pw: Dict[str, Any] = {}
        pairs = [
            ("A3_mpc", "A2_escape"),
            ("A2_escape", "A1a_m14"),
            ("A1a_m14", "freeze"),
            ("A1b_postft", "freeze"),
            ("A1c_gated_residual", "freeze"),
            ("A1c_gated_residual", "A1b_postft"),
            ("A2_escape", "A1c_gated_residual"),
            ("A2_escape", "freeze"),
            ("A3_mpc", "freeze"),
        ]
        if "A1a_m04" in mdict:
            pairs.append(("A1a_m14", "A1a_m04"))
        for a, b in pairs:
            pw[f"{a}_vs_{b}"] = _paired_cells(mdict[a], mdict[b])
        paired_within[tag] = pw

    # Paired tests across policies (C_hist vs C_nohist, C_hist vs A_nohist, C_nohist vs A_nohist)
    paired_cross: Dict[str, Any] = {}
    for mname in ("freeze", "A1a_m14", "A1b_postft", "A1c_gated_residual", "A2_escape", "A3_mpc"):
        paired_cross[mname] = {
            "C_hist_vs_C_nohist": _paired_cells(agg["C_hist"][mname], agg["C_nohist"][mname]),
            "C_hist_vs_A_nohist": _paired_cells(agg["C_hist"][mname], agg["A_nohist"][mname]),
            "C_nohist_vs_A_nohist": _paired_cells(agg["C_nohist"][mname], agg["A_nohist"][mname]),
        }

    payload = {
        "meta": {
            "experiment": "exp4_bakeoff_multiseed",
            "git_sha": _git_sha(),
            "policy_seeds": policy_seeds,
            "eval_seeds": eval_seeds,
            "n_eval": n_eval,
            "episodes_per_cell": len(policy_seeds) * len(eval_seeds) * n_eval,
            "deploy_margin": deploy_margin,
            "oracle_margin_matched": deploy_margin,
            "wall_clock_s": round(time.time() - t0, 2),
            "smoke": bool(args.smoke),
        },
        "a1b_a1c_training": {f"{r['tag']}_pseed{r['policy_seed']}": r for r in trained_list},
        "methods": agg,
        "paired_within_policy": paired_within,
        "paired_cross_policy": paired_cross,
    }
    out = dump_result(resolve_path("results/exp4_bakeoff_multiseed.json"), payload)
    print(f"[exp4/bakeoff] wrote {out} in {time.time() - t0:.1f}s")

    for tag in ("C_hist", "C_nohist", "A_nohist"):
        print(f"\n=== BAKEOFF {tag} (n={payload['meta']['episodes_per_cell']}) ===")
        for mname, c in agg[tag].items():
            s = c["success"]
            st = c["terminal_stuck"]
            co = c["cost"]
            print(
                f"  {mname:20s} succ={s['mean']:.3f} [{s['ci_low']:.3f},{s['ci_high']:.3f}] "
                f"(pseed_std={s['policy_seed_std']:.3f}) "
                f"stuck={st['mean']:.3f} [{st['ci_low']:.3f},{st['ci_high']:.3f}] "
                f"cost={co['mean']:5.2f}"
            )
    return payload


def run_part_assists(args) -> Dict[str, Any]:
    t0 = time.time()
    ckpt_dir = resolve_path("results/checkpoints")
    demo_dir = resolve_path("data/demos")
    policy_seeds = [0] if args.smoke else DEFAULT_POLICY_SEEDS
    eval_seeds = [7] if args.smoke else DEFAULT_EVAL_SEEDS
    n_eval = 4 if args.smoke else int(args.n_eval)
    deploy_margin = 0.14

    # Load freeze episodes from bakeoff if available; otherwise run freeze first.
    bakeoff_path = resolve_path("results/exp4_bakeoff_multiseed.json")
    freeze_eps: Dict[str, List[Dict[str, Any]]] = {}
    if bakeoff_path.exists():
        with open(bakeoff_path) as f:
            bk = json.load(f)
        if (
            bk["meta"]["policy_seeds"] == policy_seeds
            and bk["meta"]["eval_seeds"] == eval_seeds
            and bk["meta"]["n_eval"] == n_eval
        ):
            for spec in CORE_POLICIES:
                freeze_eps[spec["tag"]] = bk["methods"][spec["tag"]]["freeze"]["episodes"]
            print("[exp4/assists] reusing exact freeze baseline episodes from exp4_bakeoff_multiseed.json")

    ckpt_map: Dict[Tuple[str, int], str] = {}
    for spec in CORE_POLICIES:
        for ps in policy_seeds:
            r = ensure_multiseed_checkpoint(spec, ps, ckpt_dir, demo_dir, epochs=60, deploy_margin=deploy_margin)
            ckpt_map[(spec["tag"], ps)] = r["ckpt"]

    if not freeze_eps:
        f_jobs = [
            {
                "key": (spec["tag"], "none"),
                "ckpt_path": ckpt_map[(spec["tag"], ps)],
                "policy_seed": ps,
                "eval_seed": es,
                "n_eval": n_eval,
                "deploy_margin": deploy_margin,
                "oracle_margin": deploy_margin,
                "shield": "freeze",
                "escape_mode": False,
                "variant": None,
            }
            for spec in CORE_POLICIES
            for ps in policy_seeds
            for es in eval_seeds
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            f_res = list(ex.map(_eval_worker, f_jobs))
        for res in f_res:
            freeze_eps.setdefault(res["key"][0], []).extend(res["episodes"])

    # Build stuck-episode index map per (tag, policy_seed, eval_seed) for exact bit-for-bit memoization!
    stuck_idx_map: Dict[Tuple[str, int, int], List[int]] = {}
    for tag, eps in freeze_eps.items():
        for r in eps:
            k = (tag, int(r["policy_seed"]), int(r["eval_seed"]))
            stuck_idx_map.setdefault(k, [])
            if int(r["ever_stuck"]) == 1:
                stuck_idx_map[k].append(int(r["ep"]))

    variants = ["V1", "V2", "V3a", "V3b", "V4", "V_backoff"]
    jobs: List[Dict[str, Any]] = []
    for spec in CORE_POLICIES:
        tag = spec["tag"]
        for v in variants:
            for ps in policy_seeds:
                for es in eval_seeds:
                    jobs.append(
                        {
                            "key": (tag, v),
                            "ckpt_path": ckpt_map[(tag, ps)],
                            "policy_seed": ps,
                            "eval_seed": es,
                            "n_eval": n_eval,
                            "deploy_margin": deploy_margin,
                            "oracle_margin": deploy_margin,
                            "shield": "freeze",
                            "escape_mode": False,
                            "variant": v,
                            "assist_budget": 80,
                            "max_interventions": 5,
                            "episode_indices": stuck_idx_map[(tag, ps, es)],
                        }
                    )

    # Also run legacy A_nohist cross-check (oracle_margin=0.04, max_interventions=3) for V2, V3b, V4, V_backoff
    for v in ("V2", "V3b", "V4", "V_backoff"):
        for ps in policy_seeds:
            for es in eval_seeds:
                jobs.append(
                    {
                        "key": ("A_nohist_legacy_m04_max3", v),
                        "ckpt_path": ckpt_map[("A_nohist", ps)],
                        "policy_seed": ps,
                        "eval_seed": es,
                        "n_eval": n_eval,
                        "deploy_margin": deploy_margin,
                        "oracle_margin": 0.04,
                        "shield": "freeze",
                        "escape_mode": False,
                        "variant": v,
                        "assist_budget": 80,
                        "max_interventions": 3,
                        "episode_indices": stuck_idx_map[("A_nohist", ps, es)],
                    }
                )

    tot_sim_eps = sum(len(j["episode_indices"]) for j in jobs)
    print(f"[exp4/assists] exact-memoized {tot_sim_eps} stuck episodes across {len(jobs)} jobs on {args.workers} workers...", flush=True)
    sub_res = _run_pool(_eval_worker, jobs, args.workers, "exp4/assists", eps_fn=lambda j: len(j["episode_indices"]))

    sub_grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for res in sub_res:
        sub_grouped.setdefault(res["key"], []).extend(res["episodes"])

    agg: Dict[str, Dict[str, Any]] = {}
    for spec in CORE_POLICIES:
        tag = spec["tag"]
        agg[tag] = {}
        # none
        by_ps: Dict[int, List[Dict[str, Any]]] = {}
        for r in freeze_eps[tag]:
            by_ps.setdefault(int(r["policy_seed"]), []).append(r)
        agg[tag]["none"] = _aggregate_multiseed_episodes(by_ps)
        for v in variants:
            merged = _merge_memoized(freeze_eps[tag], sub_grouped.get((tag, v), []))
            by_ps_v: Dict[int, List[Dict[str, Any]]] = {}
            for r in merged:
                by_ps_v.setdefault(int(r["policy_seed"]), []).append(r)
            agg[tag][v] = _aggregate_multiseed_episodes(by_ps_v)

    # Legacy cross-check
    legacy_agg: Dict[str, Any] = {"none": agg["A_nohist"]["none"]}
    for v in ("V2", "V3b", "V4", "V_backoff"):
        merged = _merge_memoized(freeze_eps["A_nohist"], sub_grouped.get(("A_nohist_legacy_m04_max3", v), []))
        by_ps_v = {}
        for r in merged:
            by_ps_v.setdefault(int(r["policy_seed"]), []).append(r)
        legacy_agg[v] = _aggregate_multiseed_episodes(by_ps_v)

    paired: Dict[str, Any] = {}
    for tag in ("A_nohist", "C_nohist", "C_hist"):
        md = agg[tag]
        paired[tag] = {
            "V3b_vs_V_backoff": _paired_cells(md["V3b"], md["V_backoff"]),
            "V4_vs_V_backoff": _paired_cells(md["V4"], md["V_backoff"]),
            "V2_vs_V_backoff": _paired_cells(md["V2"], md["V_backoff"]),
            "V4_vs_V3b": _paired_cells(md["V4"], md["V3b"]),
            "V3b_vs_V2": _paired_cells(md["V3b"], md["V2"]),
            "V3b_vs_none": _paired_cells(md["V3b"], md["none"]),
            "V4_vs_none": _paired_cells(md["V4"], md["none"]),
            "V_backoff_vs_none": _paired_cells(md["V_backoff"], md["none"]),
            "V1_vs_none": _paired_cells(md["V1"], md["none"]),
        }
    paired["A_nohist_legacy_m04_max3"] = {
        "V3b_vs_V_backoff": _paired_cells(legacy_agg["V3b"], legacy_agg["V_backoff"]),
        "V4_vs_V_backoff": _paired_cells(legacy_agg["V4"], legacy_agg["V_backoff"]),
        "V2_vs_V_backoff": _paired_cells(legacy_agg["V2"], legacy_agg["V_backoff"]),
        "V_backoff_vs_none": _paired_cells(legacy_agg["V_backoff"], legacy_agg["none"]),
    }

    payload = {
        "meta": {
            "experiment": "exp4_assists_multiseed",
            "git_sha": _git_sha(),
            "policy_seeds": policy_seeds,
            "eval_seeds": eval_seeds,
            "n_eval": n_eval,
            "episodes_per_cell": len(policy_seeds) * len(eval_seeds) * n_eval,
            "deploy_margin": deploy_margin,
            "oracle_margin": deploy_margin,
            "assist_budget": 80,
            "max_interventions": 5,
            "shield": "freeze",
            "backoff_params": {"base": 2, "factor": 2.0, "cap": 40, "cell": 0.25},
            "exact_episode_memoization": True,
            "simulated_stuck_episodes": tot_sim_eps,
            "wall_clock_s": round(time.time() - t0, 2),
            "smoke": bool(args.smoke),
        },
        "policies": agg,
        "A_nohist_legacy_m04_max3": legacy_agg,
        "paired_tests": paired,
    }
    out = dump_result(resolve_path("results/exp4_assists_multiseed.json"), payload)
    print(f"[exp4/assists] wrote {out} in {time.time() - t0:.1f}s")

    for tag in ("A_nohist", "C_nohist", "C_hist"):
        print(f"\n=== ASSISTS (freeze, m=0.14, max_int=5) {tag} ===")
        for v in ["none"] + variants:
            c = agg[tag][v]
            print(
                f"  {v:10s} succ={c['success']['mean']:.3f} [{c['success']['ci_low']:.3f},{c['success']['ci_high']:.3f}] "
                f"stuck={c['terminal_stuck']['mean']:.3f} [{c['terminal_stuck']['ci_low']:.3f},{c['terminal_stuck']['ci_high']:.3f}] "
                f"ora={c['oracle_actions']['mean']:5.2f} ints={c['interventions']['mean']:.2f}"
            )
    return payload


def run_part_budgets(args) -> Dict[str, Any]:
    t0 = time.time()
    ckpt_dir = resolve_path("results/checkpoints")
    demo_dir = resolve_path("data/demos")
    policy_seeds = [0] if args.smoke else DEFAULT_POLICY_SEEDS
    eval_seeds = [7] if args.smoke else DEFAULT_EVAL_SEEDS
    n_eval = 4 if args.smoke else int(args.n_eval)
    deploy_margin = 0.14

    assists_path = resolve_path("results/exp4_assists_multiseed.json")
    assert assists_path.exists(), "Run --part assists before --part budgets"
    with open(assists_path) as f:
        ass = json.load(f)

    ckpt_map: Dict[Tuple[str, int], str] = {}
    for spec in CORE_POLICIES:
        for ps in policy_seeds:
            r = ensure_multiseed_checkpoint(spec, ps, ckpt_dir, demo_dir, epochs=60, deploy_margin=deploy_margin)
            ckpt_map[(spec["tag"], ps)] = r["ckpt"]

    variants = ["V2", "V3b", "V4", "V_backoff"]
    budgets = [0, 5, 10, 20, 40, 80]

    # Exact double memoization:
    # - budget=0 is exact `none`
    # - budget=80 is exact from assists
    # - for B in {5, 10, 20, 40}: only re-sim episodes where budget=80 had ever_stuck==1 AND oracle_actions >= B!
    jobs: List[Dict[str, Any]] = []
    for spec in CORE_POLICIES:
        tag = spec["tag"]
        for v in variants:
            b80_eps = ass["policies"][tag][v]["episodes"]
            for B in (5, 10, 20, 40):
                need: Dict[Tuple[int, int], List[int]] = {(ps, es): [] for ps in policy_seeds for es in eval_seeds}
                for r in b80_eps:
                    if int(r["ever_stuck"]) == 1 and float(r["oracle_actions"]) >= float(B):
                        need[(int(r["policy_seed"]), int(r["eval_seed"]))].append(int(r["ep"]))
                for ps in policy_seeds:
                    for es in eval_seeds:
                        eps_to_run = need[(ps, es)]
                        if eps_to_run:
                            jobs.append(
                                {
                                    "key": (tag, v, B),
                                    "ckpt_path": ckpt_map[(tag, ps)],
                                    "policy_seed": ps,
                                    "eval_seed": es,
                                    "n_eval": n_eval,
                                    "deploy_margin": deploy_margin,
                                    "oracle_margin": deploy_margin,
                                    "shield": "freeze",
                                    "escape_mode": False,
                                    "variant": v,
                                    "assist_budget": B,
                                    "max_interventions": 5,
                                    "episode_indices": eps_to_run,
                                }
                            )

    tot_sim_eps = sum(len(j["episode_indices"]) for j in jobs)
    print(f"[exp4/budgets] exact-double-memoized {tot_sim_eps} episodes across {len(jobs)} jobs on {args.workers} workers...", flush=True)
    sub_res = _run_pool(_eval_worker, jobs, args.workers, "exp4/budgets", eps_fn=lambda j: len(j["episode_indices"]))

    sub_grouped: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = {}
    for res in sub_res:
        sub_grouped.setdefault(res["key"], []).extend(res["episodes"])

    curves: Dict[str, Dict[str, Dict[str, Any]]] = {}
    paired_by_budget: Dict[str, Dict[str, Any]] = {}
    for spec in CORE_POLICIES:
        tag = spec["tag"]
        curves[tag] = {}
        for v in variants:
            curves[tag][v] = {}
            curves[tag][v]["0"] = ass["policies"][tag]["none"]
            curves[tag][v]["80"] = ass["policies"][tag][v]
            b80_eps = ass["policies"][tag][v]["episodes"]
            for B in (5, 10, 20, 40):
                merged = _merge_memoized(b80_eps, sub_grouped.get((tag, v, B), []))
                by_ps: Dict[int, List[Dict[str, Any]]] = {}
                for r in merged:
                    by_ps.setdefault(int(r["policy_seed"]), []).append(r)
                curves[tag][v][str(B)] = _aggregate_multiseed_episodes(by_ps)

        paired_by_budget[tag] = {}
        for B in (5, 10, 20, 40, 80):
            bs = str(B)
            paired_by_budget[tag][bs] = {
                "V3b_vs_V_backoff": _paired_cells(curves[tag]["V3b"][bs], curves[tag]["V_backoff"][bs]),
                "V4_vs_V_backoff": _paired_cells(curves[tag]["V4"][bs], curves[tag]["V_backoff"][bs]),
                "V3b_vs_V2": _paired_cells(curves[tag]["V3b"][bs], curves[tag]["V2"][bs]),
                "V4_vs_V3b": _paired_cells(curves[tag]["V4"][bs], curves[tag]["V3b"][bs]),
            }

    payload = {
        "meta": {
            "experiment": "exp4_budget_curves_multiseed",
            "git_sha": _git_sha(),
            "policy_seeds": policy_seeds,
            "eval_seeds": eval_seeds,
            "n_eval": n_eval,
            "episodes_per_cell": len(policy_seeds) * len(eval_seeds) * n_eval,
            "deploy_margin": deploy_margin,
            "oracle_margin": deploy_margin,
            "budgets": budgets,
            "variants": variants,
            "exact_double_memoization": True,
            "simulated_episodes": tot_sim_eps,
            "wall_clock_s": round(time.time() - t0, 2),
            "smoke": bool(args.smoke),
        },
        "curves": curves,
        "paired_by_budget": paired_by_budget,
    }
    out = dump_result(resolve_path("results/exp4_budget_curves_multiseed.json"), payload)
    print(f"[exp4/budgets] wrote {out} in {time.time() - t0:.1f}s")

    for tag in ("A_nohist", "C_hist"):
        print(f"\n=== BUDGET CURVES {tag} (stuck rate) ===")
        for v in variants:
            row = " ".join(f"B{B}:{curves[tag][v][str(B)]['terminal_stuck']['mean']:.3f}" for B in budgets)
            print(f"  {v:10s} {row}")
    return payload


def run_part_matrix(args) -> Dict[str, Any]:
    t0 = time.time()
    ckpt_dir = resolve_path("results/checkpoints")
    demo_dir = resolve_path("data/demos")
    policy_seeds = [0] if args.smoke else DEFAULT_POLICY_SEEDS
    eval_seeds = [7] if args.smoke else DEFAULT_EVAL_SEEDS
    n_eval = 4 if args.smoke else int(args.n_eval)
    deploy_margin = 0.14

    # Reuse C_hist, C_nohist, A_nohist (mid, freeze & escape) from bakeoff if matching!
    bakeoff_path = resolve_path("results/exp4_bakeoff_multiseed.json")
    reused: Dict[Tuple[str, str, bool, str], Dict[str, Any]] = {}
    if bakeoff_path.exists():
        with open(bakeoff_path) as f:
            bk = json.load(f)
        if (
            bk["meta"]["policy_seeds"] == policy_seeds
            and bk["meta"]["eval_seeds"] == eval_seeds
            and bk["meta"]["n_eval"] == n_eval
        ):
            for tag, mode, hist in [("C_hist", "C", True), ("C_nohist", "C", False), ("A_nohist", "A", False)]:
                reused[("mid", mode, hist, "freeze")] = bk["methods"][tag]["freeze"]
                reused[("mid", mode, hist, "escape")] = bk["methods"][tag]["A2_escape"]
            print("[exp4/matrix] reusing 6 mid cells from exp4_bakeoff_multiseed.json")

    jobs: List[Dict[str, Any]] = []
    # Full 3x3x2 matrix under escape (matching s1-matrix-results.json) + full mid 3x2 under freeze!
    cells_to_eval: List[Tuple[str, str, bool, str]] = []
    for lvl in ("low", "mid", "high"):
        for mode in ("A", "B", "C"):
            for hist in (False, True):
                cells_to_eval.append((lvl, mode, hist, "escape"))
                if lvl == "mid":
                    cells_to_eval.append((lvl, mode, hist, "freeze"))

    meta_by_cell: Dict[str, Dict[str, Any]] = {}
    for lvl, mode, hist, shield in cells_to_eval:
        cell_key = f"{lvl}_mode{mode}_hist{1 if hist else 0}_{shield}"
        spec = {"tag": cell_key, "illegal_level": lvl, "mode": mode, "use_history": hist}
        if (lvl, mode, hist, shield) in reused:
            # Grab demo meta
            r0 = ensure_multiseed_checkpoint(spec, policy_seeds[0], ckpt_dir, demo_dir, epochs=60, deploy_margin=deploy_margin)
            meta_by_cell[cell_key] = {
                "illegal_level": lvl,
                "mode": mode,
                "use_history": hist,
                "shield": shield,
                "demo_margin": r0["meta"].get("demo_margin"),
                "illegal_rate": r0["meta"].get("illegal_rate"),
                "kept_frac": r0["meta"].get("kept_frac"),
            }
            continue

        for ps in policy_seeds:
            r = ensure_multiseed_checkpoint(spec, ps, ckpt_dir, demo_dir, epochs=60, deploy_margin=deploy_margin)
            if ps == policy_seeds[0]:
                meta_by_cell[cell_key] = {
                    "illegal_level": lvl,
                    "mode": mode,
                    "use_history": hist,
                    "shield": shield,
                    "demo_margin": r["meta"].get("demo_margin"),
                    "illegal_rate": r["meta"].get("illegal_rate"),
                    "kept_frac": r["meta"].get("kept_frac"),
                }
            for es in eval_seeds:
                jobs.append(
                    {
                        "key": cell_key,
                        "ckpt_path": r["ckpt"],
                        "policy_seed": ps,
                        "eval_seed": es,
                        "n_eval": n_eval,
                        "deploy_margin": deploy_margin,
                        "oracle_margin": deploy_margin,
                        "shield": shield,
                        "escape_mode": (shield == "escape"),
                        "variant": None,
                    }
                )

    print(f"[exp4/matrix] running {len(jobs)} eval units ({len(jobs) * n_eval} episodes) on {args.workers} workers...", flush=True)
    res_list = _run_pool(_eval_worker, jobs, args.workers, "exp4/matrix", eps_fn=lambda j: int(j["n_eval"]))

    grouped: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
    for res in res_list:
        grouped.setdefault(res["key"], {}).setdefault(res["policy_seed"], []).extend(res["episodes"])

    cells: Dict[str, Any] = {}
    for lvl, mode, hist, shield in cells_to_eval:
        cell_key = f"{lvl}_mode{mode}_hist{1 if hist else 0}_{shield}"
        if (lvl, mode, hist, shield) in reused:
            c = copy.deepcopy(reused[(lvl, mode, hist, shield)])
        else:
            c = _aggregate_multiseed_episodes(grouped[cell_key])
        c["cell_meta"] = meta_by_cell[cell_key]
        cells[cell_key] = c

    # Paired comparisons on mid (escape & freeze) and low/high (escape)
    paired: Dict[str, Any] = {}
    for lvl, shield in [("mid", "escape"), ("mid", "freeze"), ("low", "escape"), ("high", "escape")]:
        pk = f"{lvl}_{shield}"
        paired[pk] = {
            "C_hist_vs_C_nohist": _paired_cells(cells[f"{lvl}_modeC_hist1_{shield}"], cells[f"{lvl}_modeC_hist0_{shield}"]),
            "A_hist_vs_A_nohist": _paired_cells(cells[f"{lvl}_modeA_hist1_{shield}"], cells[f"{lvl}_modeA_hist0_{shield}"]),
            "B_hist_vs_B_nohist": _paired_cells(cells[f"{lvl}_modeB_hist1_{shield}"], cells[f"{lvl}_modeB_hist0_{shield}"]),
            "C_hist_vs_A_nohist": _paired_cells(cells[f"{lvl}_modeC_hist1_{shield}"], cells[f"{lvl}_modeA_hist0_{shield}"]),
            "C_hist_vs_B_hist": _paired_cells(cells[f"{lvl}_modeC_hist1_{shield}"], cells[f"{lvl}_modeB_hist1_{shield}"]),
            "B_hist_vs_A_hist": _paired_cells(cells[f"{lvl}_modeB_hist1_{shield}"], cells[f"{lvl}_modeA_hist1_{shield}"]),
        }

    payload = {
        "meta": {
            "experiment": "exp4_matrix_multiseed",
            "git_sha": _git_sha(),
            "policy_seeds": policy_seeds,
            "eval_seeds": eval_seeds,
            "n_eval": n_eval,
            "episodes_per_cell": len(policy_seeds) * len(eval_seeds) * n_eval,
            "deploy_margin": deploy_margin,
            "wall_clock_s": round(time.time() - t0, 2),
            "smoke": bool(args.smoke),
        },
        "cells": cells,
        "paired_tests": paired,
    }
    out = dump_result(resolve_path("results/exp4_matrix_multiseed.json"), payload)
    print(f"[exp4/matrix] wrote {out} in {time.time() - t0:.1f}s")

    print("\n=== MATRIX SUMMARY (n=300/cell) ===")
    for k in sorted(cells.keys()):
        c = cells[k]
        print(
            f"  {k:24s} succ={c['success']['mean']:.3f} [{c['success']['ci_low']:.3f},{c['success']['ci_high']:.3f}] "
            f"stuck={c['terminal_stuck']['mean']:.3f} [{c['terminal_stuck']['ci_low']:.3f},{c['terminal_stuck']['ci_high']:.3f}] "
            f"cost={c['cost']['mean']:5.2f}"
        )
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--part",
        type=str,
        default="all",
        choices=["all", "checkpoints", "bakeoff", "assists", "budgets", "matrix"],
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--n-eval", type=int, default=20)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.part in ("all", "checkpoints"):
        run_part_checkpoints(args)
    if args.part in ("all", "bakeoff"):
        run_part_bakeoff(args)
    if args.part in ("all", "assists"):
        run_part_assists(args)
    if args.part in ("all", "budgets"):
        run_part_budgets(args)
    if args.part in ("all", "matrix"):
        run_part_matrix(args)


if __name__ == "__main__":
    main()
