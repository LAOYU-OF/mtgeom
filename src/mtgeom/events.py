"""Time-Autocorrelation-Aware Event Statistics & Multiple Testing Module (v6.1 Revision 5).

Implements:
1. Reference window stationarity / drift check (warns if reference window is not equilibrated).
2. Autocorrelation Function (ACF) & integrated correlation time tau_corr (initial positive sequence).
3. Block averaging using block size derived from tau_corr (eliminating inflated effective sample size).
4. Explicit Multiple Testing Family definition (single trajectory x metric class x all interfaces x candidate windows).
5. Benjamini-Hochberg FDR (q < 0.05) + conservative Benjamini-Yekutieli (BY) q_BY validation.
6. Joint physical threshold + statistical significance + physical persistence gate max(1.0 ns, 3*tau_corr).
7. Onset time uncertainty [t_onset_ci_low, t_onset_ci_high], duration, peak deviation, rebound & neighbor propagation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal, Optional, Sequence
import numpy as np
from scipy import stats


@dataclass
class ReferenceWindowDiagnostics:
    ref_start_idx: int
    ref_end_idx: int
    ref_start_ns: float
    ref_end_ns: float
    n_ref_frames: int
    dt_ns: float
    is_stationary: bool
    drift_z_score: float
    tau_corr_ns: float
    block_size_frames: int
    block_duration_ns: float
    persistence_gate_ns: float
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DetectedEvent:
    event_id: str
    family: Literal["lateral_interface", "longitudinal_inter_dimer"]
    entity_id: str  # interface_id or PF_id:mon_a-mon_b
    lattice_kind: str
    t_onset_ns: float
    t_onset_ci_low_ns: float
    t_onset_ci_high_ns: float
    t_end_ns: float
    duration_ns: float
    peak_delta_nm: float
    min_Q: float
    max_continuous_separated_pairs: int
    p_value: float
    q_bh: float
    q_by: float
    statistically_significant_bh: Optional[bool]
    statistically_significant_by: Optional[bool]
    rebound_detected: bool
    propagated_to_neighbor: bool
    testing_family_size: int

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_autocorrelation_time(series: np.ndarray, dt_ns: float) -> float:
    """Estimate integrated autocorrelation time tau_corr (ns) using Geyer's initial positive sequence."""
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 6 or dt_ns <= 0:
        return max(0.0, dt_ns)
    xc = x - np.mean(x)
    var = float(np.dot(xc, xc) / n)
    if var <= 1e-14:
        return dt_ns

    max_lag = min(n // 2, 200)
    acf = np.empty(max_lag, dtype=np.float64)
    acf[0] = 1.0
    for lag in range(1, max_lag):
        acf[lag] = float(np.dot(xc[:-lag], xc[lag:]) / ((n - lag) * var))

    # Integrated autocorrelation time: tau_int = dt * (1 + 2 * sum_{k=1}^{K} acf[k]) up to first non-positive pair
    tau_sum = 0.0
    for k in range(1, max_lag - 1, 2):
        pair_sum = acf[k] + acf[k + 1]
        if pair_sum <= 0.0:
            break
        tau_sum += pair_sum
    tau_int = dt_ns * max(1.0, 1.0 + 2.0 * tau_sum)
    return float(tau_int)


def check_reference_window_stationarity(
    series_matrix: np.ndarray,
    times_ns: np.ndarray,
    ref_start_idx: int,
    ref_end_idx: int,
    *,
    min_persistence_ns: float = 1.0,
) -> ReferenceWindowDiagnostics:
    """Assess stationarity and autocorrelation across the user-specified reference window."""
    warnings_list: list[str] = []
    n_ref = max(0, ref_end_idx - ref_start_idx)
    dt_global = float(np.median(np.diff(times_ns))) if len(times_ns) >= 2 else 0.1
    if dt_global <= 0:
        dt_global = 0.1
    ref_times = times_ns[ref_start_idx:ref_end_idx]
    dt_ref = float(np.median(np.diff(ref_times))) if len(ref_times) >= 2 else dt_global
    if dt_ref <= 0:
        dt_ref = dt_global
    dt_ns = dt_global

    if n_ref < 6 or series_matrix.shape[0] == 0:
        warnings_list.append(
            "No interfaces to test." if series_matrix.shape[0] == 0 else
            f"Reference window has only {n_ref} frames (< 6); statistical variance and tau_corr estimates have low power."
        )
        return ReferenceWindowDiagnostics(
            ref_start_idx=ref_start_idx,
            ref_end_idx=ref_end_idx,
            ref_start_ns=float(times_ns[ref_start_idx]) if len(times_ns) > ref_start_idx else 0.0,
            ref_end_ns=float(times_ns[max(ref_start_idx, ref_end_idx - 1)]) if len(times_ns) > 0 else 0.0,
            n_ref_frames=n_ref,
            dt_ns=dt_ns,
            is_stationary=False,
            drift_z_score=float("nan"),
            tau_corr_ns=dt_ref,
            block_size_frames=1,
            block_duration_ns=dt_ref,
            persistence_gate_ns=max(min_persistence_ns, 3.0 * dt_ref),
            warnings=warnings_list,
        )

    sub = series_matrix[:, ref_start_idx:ref_end_idx]
    # Pool per-entity tau_corr using the reference window's own physical dt_ref
    taus = [estimate_autocorrelation_time(sub[r], dt_ref) for r in range(sub.shape[0])]
    tau_corr = float(np.median(taus)) if taus else dt_ref

    # Stationarity check: compare first half vs second half of the reference window on mean trace
    mean_trace = np.nanmean(sub, axis=0)
    half = n_ref // 2
    h1, h2 = mean_trace[:half], mean_trace[half:]
    n_eff = max(2.0, n_ref * dt_ref / max(tau_corr, dt_ref))
    pooled_sd = float(np.nanstd(mean_trace)) + 1e-12
    se_diff = pooled_sd * np.sqrt(4.0 / n_eff)
    drift_z = float(abs(np.nanmean(h2) - np.nanmean(h1)) / (se_diff + 1e-12))
    # Also detect single-entity large pre-rupture drift inside the reference window
    per_ent_drift = np.nanmax(np.abs(np.nanmean(sub[:, half:], axis=1) - np.nanmean(sub[:, :half], axis=1)))
    is_stat = (drift_z < 2.5) and (float(per_ent_drift) < 0.50)
    if not is_stat:
        warnings_list.append(
            f"Reference window [{times_ns[ref_start_idx]:.2f}, {times_ns[ref_end_idx - 1]:.2f}] ns "
            f"shows non-stationary drift (|z|={drift_z:.2f}, max_entity_drift={float(per_ent_drift):.2f} nm); "
            f"verify equilibration before trusting p-values."
        )

    block_frames = max(1, int(np.ceil(2.0 * tau_corr / dt_ref)))
    # Ensure at least 3 reference blocks if window allows
    block_frames = min(block_frames, max(1, n_ref // 3))
    block_dur = block_frames * dt_ref
    pers_gate = max(min_persistence_ns, 3.0 * tau_corr)

    return ReferenceWindowDiagnostics(
        ref_start_idx=ref_start_idx,
        ref_end_idx=ref_end_idx,
        ref_start_ns=float(times_ns[ref_start_idx]),
        ref_end_ns=float(times_ns[ref_end_idx - 1]),
        n_ref_frames=n_ref,
        dt_ns=dt_ns,
        is_stationary=is_stat,
        drift_z_score=round(drift_z, 3),
        tau_corr_ns=round(tau_corr, 4),
        block_size_frames=block_frames,
        block_duration_ns=round(block_dur, 4),
        persistence_gate_ns=round(pers_gate, 4),
        warnings=warnings_list,
    )


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    """Standard Benjamini-Hochberg FDR q-values."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = q
    return out


def benjamini_yekutieli(p_values: Sequence[float]) -> np.ndarray:
    """Conservative Benjamini-Yekutieli FDR q-values valid under arbitrary dependence."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)
    c_m = float(np.sum(1.0 / np.arange(1, m + 1, dtype=np.float64)))
    q_bh = benjamini_hochberg(p)
    return np.clip(q_bh * c_m, 0.0, 1.0)


def _block_means(arr: np.ndarray, block_size: int) -> np.ndarray:
    n_blocks = len(arr) // block_size
    if n_blocks <= 0:
        return np.array([float(np.nanmean(arr))], dtype=np.float64)
    trimmed = arr[: n_blocks * block_size].reshape(n_blocks, block_size)
    return np.nanmean(trimmed, axis=1)


def detect_separation_events(
    *,
    family: Literal["lateral_interface", "longitudinal_inter_dimer"],
    entity_ids: Sequence[str],
    lattice_kinds: Sequence[str],
    neighbor_map: dict[str, list[str]],
    delta_d_matrix: np.ndarray,  # shape (N_entities, N_frames), nm
    q_matrix: Optional[np.ndarray],  # shape (N_entities, N_frames), [0,1] or None
    sep_pairs_matrix: Optional[np.ndarray],  # shape (N_entities, N_frames), int counts
    times_ns: np.ndarray,
    ref_start_idx: Optional[int] = None,
    ref_end_idx: Optional[int] = None,
    delta_warn_nm: float = 0.50,
    delta_sep_nm: float = 1.00,
    q_sep: float = 0.10,
    fdr_alpha: float = 0.05,
    min_persistence_ns: float = 1.0,
) -> tuple[list[DetectedEvent], Optional[ReferenceWindowDiagnostics], dict]:
    """Detect separation events via either:
    - Pure physical dual-threshold + persistence gating (when `ref_start_idx`/`ref_end_idx` are None), OR
    - Autocorrelation-aware block-averaged BH-FDR & BY-FDR testing against an explicit reference window.
    """
    n_ent, n_frames = delta_d_matrix.shape

    # --- Branch A: Pure physical persistence mode (no reference window supplied) ---
    if ref_start_idx is None or ref_end_idx is None:
        if n_ent == 0 or n_frames == 0:
            return [], None, {
                "family": family,
                "detection_mode": "physical_persistence",
                "n_entities": n_ent,
                "n_tests": 0,
                "n_total_tests": 0,
                "fdr_method": None,
                "persistence_gate_ns": float(min_persistence_ns),
                "physical_thresholds": {
                    "delta_warn_nm": delta_warn_nm,
                    "delta_sep_nm": delta_sep_nm,
                    "q_sep": q_sep,
                },
            }

        dt_ns = float(np.median(np.diff(times_ns))) if len(times_ns) > 1 else 0.1
        pers_frames = max(1, int(np.ceil(min_persistence_ns / max(dt_ns, 1e-6))))
        raw_cands: list[dict] = []
        active_entities: set[str] = set()

        for ei in range(n_ent):
            dd = delta_d_matrix[ei]
            qv = q_matrix[ei] if q_matrix is not None else None
            if qv is not None and np.any(np.isfinite(qv)):
                phys_sep = (dd >= delta_sep_nm) & (qv < q_sep)
            else:
                phys_sep = dd >= delta_sep_nm

            i = 0
            while i < n_frames:
                if not phys_sep[i]:
                    i += 1
                    continue
                j = i
                while j < n_frames and phys_sep[j]:
                    j += 1
                run_len = j - i
                run_dur_ns = float(times_ns[j - 1] - times_ns[i] + dt_ns)
                if run_len >= pers_frames or run_dur_ns >= min_persistence_ns:
                    rebound = bool(j < n_frames and np.any(~phys_sep[j:]))
                    peak_dd = float(np.nanmax(dd[i:j]))
                    min_q = float(np.nanmin(qv[i:j])) if (qv is not None and np.any(np.isfinite(qv[i:j]))) else float("nan")
                    max_sep_pairs = int(np.max(sep_pairs_matrix[ei, i:j])) if sep_pairs_matrix is not None else 1
                    raw_cands.append(
                        {
                            "entity_id": entity_ids[ei],
                            "lattice_kind": lattice_kinds[ei],
                            "t_onset_ns": float(times_ns[i]),
                            "t_end_ns": float(times_ns[j - 1]),
                            "duration_ns": run_dur_ns,
                            "peak_delta_nm": peak_dd,
                            "min_Q": min_q,
                            "max_sep_pairs": max_sep_pairs,
                            "rebound": rebound,
                        }
                    )
                    active_entities.add(entity_ids[ei])
                i = j

        phys_events: list[DetectedEvent] = []
        for idx_ev, cand in enumerate(raw_cands):
            eid = cand["entity_id"]
            prop = any(nb in active_entities for nb in neighbor_map.get(eid, []))
            phys_events.append(
                DetectedEvent(
                    event_id=f"{family[:3].upper()}_{idx_ev + 1:03d}",
                    family=family,
                    entity_id=eid,
                    lattice_kind=cand["lattice_kind"],
                    t_onset_ns=round(cand["t_onset_ns"], 4),
                    t_onset_ci_low_ns=float("nan"),
                    t_onset_ci_high_ns=float("nan"),
                    t_end_ns=round(cand["t_end_ns"], 4),
                    duration_ns=round(cand["duration_ns"], 4),
                    peak_delta_nm=round(cand["peak_delta_nm"], 4),
                    min_Q=round(cand["min_Q"], 4) if np.isfinite(cand["min_Q"]) else float("nan"),
                    max_continuous_separated_pairs=cand["max_sep_pairs"],
                    p_value=float("nan"),
                    q_bh=float("nan"),
                    q_by=float("nan"),
                    statistically_significant_bh=None,
                    statistically_significant_by=None,
                    rebound_detected=cand["rebound"],
                    propagated_to_neighbor=prop,
                    testing_family_size=0,
                )
            )

        phys_prov = {
            "family": family,
            "detection_mode": "physical_persistence",
            "n_entities": n_ent,
            "n_tests": 0,
            "n_total_tests": 0,
            "fdr_method": None,
            "persistence_gate_ns": float(min_persistence_ns),
            "physical_thresholds": {
                "delta_warn_nm": delta_warn_nm,
                "delta_sep_nm": delta_sep_nm,
                "q_sep": q_sep,
            },
        }
        return phys_events, None, phys_prov

    # --- Branch B: Reference-window autocorrelation-aware block-averaged BH-FDR & BY-FDR mode ---
    diag = check_reference_window_stationarity(
        delta_d_matrix,
        times_ns,
        ref_start_idx,
        ref_end_idx,
        min_persistence_ns=min_persistence_ns,
    )
    if n_ent == 0 or n_frames == 0:
        return [], diag, {
            "family": family,
            "detection_mode": "ref_window_fdr",
            "n_tests": 0,
            "fdr_alpha": fdr_alpha,
        }

    bsize = diag.block_size_frames
    dt_ns = diag.dt_ns
    pers_frames = max(1, int(np.ceil(diag.persistence_gate_ns / max(dt_ns, 1e-6))))

    # Step 1: Identify candidate physical separation runs per entity & compute block-averaged p-values
    raw_candidates: list[dict] = []
    # Also track total candidate block windows across all entities for an explicit family size
    n_post_blocks = max(1, (n_frames - ref_end_idx) // bsize) if n_frames > ref_end_idx else 1
    explicit_family_tests = n_ent * n_post_blocks

    # Compute reference block distribution per entity
    ref_blocks_per_ent: list[np.ndarray] = []
    for ei in range(n_ent):
        rb = _block_means(delta_d_matrix[ei, ref_start_idx:ref_end_idx], bsize)
        ref_blocks_per_ent.append(rb)

    # First collect all block-level p-values across the ENTIRE explicit family (entity x post-ref block)
    family_pvals: list[float] = []
    block_p_lookup: dict[tuple[int, int], float] = {}
    for ei in range(n_ent):
        rb = ref_blocks_per_ent[ei]
        mu_ref = float(np.nanmean(rb))
        sd_ref = float(np.nanstd(rb, ddof=1)) if len(rb) >= 2 else float(np.nanstd(delta_d_matrix[ei, ref_start_idx:ref_end_idx]))
        sd_ref = max(sd_ref, 1e-4)
        df = max(1, len(rb) - 1)
        for bi in range(n_post_blocks):
            s0 = ref_end_idx + bi * bsize
            s1 = min(n_frames, s0 + bsize)
            if s1 <= s0:
                continue
            val = float(np.nanmean(delta_d_matrix[ei, s0:s1]))
            t_stat = (val - mu_ref) / (sd_ref * np.sqrt(1.0 + 1.0 / max(1, len(rb))))
            pval = float(stats.t.sf(t_stat, df=df)) if np.isfinite(t_stat) else 1.0
            block_p_lookup[(ei, bi)] = pval
            family_pvals.append(pval)

    q_bh_all = benjamini_hochberg(family_pvals)
    q_by_all = benjamini_yekutieli(family_pvals)
    block_q_bh: dict[tuple[int, int], float] = {}
    block_q_by: dict[tuple[int, int], float] = {}
    for idx_key, (k_pair, _) in enumerate(block_p_lookup.items()):
        block_q_bh[k_pair] = float(q_bh_all[idx_key])
        block_q_by[k_pair] = float(q_by_all[idx_key])

    # Step 2: Detect contiguous physical separation runs meeting persistence gate
    entity_has_event: set[str] = set()
    for ei in range(n_ent):
        dd = delta_d_matrix[ei]
        qv = q_matrix[ei] if q_matrix is not None else None
        if qv is not None and np.any(np.isfinite(qv)):
            phys_sep = (dd >= delta_sep_nm) & (qv < q_sep)
        else:
            phys_sep = dd >= delta_sep_nm

        # Walk contiguous runs of phys_sep starting at/after ref_end_idx (or full trace if ref_end_idx==0)
        start_scan = ref_end_idx if ref_end_idx < n_frames else 0
        i = start_scan
        while i < n_frames:
            if not phys_sep[i]:
                i += 1
                continue
            j = i
            while j < n_frames and phys_sep[j]:
                j += 1
            run_len = j - i
            run_dur_ns = float(times_ns[j - 1] - times_ns[i] + dt_ns)
            if run_len >= pers_frames or run_dur_ns >= diag.persistence_gate_ns:
                # Aggregate minimum p / q across blocks overlapping [i, j)
                overlapping_blocks = [
                    bi for bi in range(n_post_blocks)
                    if (ref_end_idx + bi * bsize) < j and (ref_end_idx + (bi + 1) * bsize) > i
                    and (ei, bi) in block_p_lookup
                ]
                if overlapping_blocks:
                    p_best = min(block_p_lookup[(ei, bi)] for bi in overlapping_blocks)
                    q_bh_best = min(block_q_bh[(ei, bi)] for bi in overlapping_blocks)
                    q_by_best = min(block_q_by[(ei, bi)] for bi in overlapping_blocks)
                else:
                    p_best = q_bh_best = q_by_best = 1.0

                # Onset confidence interval: [warning crossing before i, first block end after i]
                warn_idx = i
                while warn_idx > start_scan and dd[warn_idx - 1] >= delta_warn_nm:
                    warn_idx -= 1
                ci_low = float(times_ns[warn_idx])
                ci_high = float(times_ns[min(n_frames - 1, i + bsize)])
                rebound = bool(j < n_frames and np.any(~phys_sep[j:]))
                peak_dd = float(np.nanmax(dd[i:j]))
                min_q = float(np.nanmin(qv[i:j])) if (qv is not None and np.any(np.isfinite(qv[i:j]))) else float("nan")
                max_sep_pairs = int(np.max(sep_pairs_matrix[ei, i:j])) if sep_pairs_matrix is not None else 1

                raw_candidates.append(
                    {
                        "ei": ei,
                        "entity_id": entity_ids[ei],
                        "lattice_kind": lattice_kinds[ei],
                        "t_onset_ns": float(times_ns[i]),
                        "t_onset_ci_low_ns": ci_low,
                        "t_onset_ci_high_ns": ci_high,
                        "t_end_ns": float(times_ns[j - 1]),
                        "duration_ns": run_dur_ns,
                        "peak_delta_nm": peak_dd,
                        "min_Q": min_q,
                        "max_sep_pairs": max_sep_pairs,
                        "p_value": p_best,
                        "q_bh": q_bh_best,
                        "q_by": q_by_best,
                        "sig_bh": bool(q_bh_best < fdr_alpha),
                        "sig_by": bool(q_by_best < fdr_alpha),
                        "rebound": rebound,
                    }
                )
                if q_bh_best < fdr_alpha:
                    entity_has_event.add(entity_ids[ei])
            i = j

    # Check neighbor propagation
    events: list[DetectedEvent] = []
    for idx_ev, cand in enumerate(raw_candidates):
        if not cand["sig_bh"]:
            continue
        eid = cand["entity_id"]
        nbs = neighbor_map.get(eid, [])
        prop = any(nb in entity_has_event for nb in nbs)
        events.append(
            DetectedEvent(
                event_id=f"{family[:3].upper()}_{idx_ev + 1:03d}",
                family=family,
                entity_id=eid,
                lattice_kind=cand["lattice_kind"],
                t_onset_ns=round(cand["t_onset_ns"], 4),
                t_onset_ci_low_ns=round(cand["t_onset_ci_low_ns"], 4),
                t_onset_ci_high_ns=round(cand["t_onset_ci_high_ns"], 4),
                t_end_ns=round(cand["t_end_ns"], 4),
                duration_ns=round(cand["duration_ns"], 4),
                peak_delta_nm=round(cand["peak_delta_nm"], 4),
                min_Q=round(cand["min_Q"], 4) if np.isfinite(cand["min_Q"]) else float("nan"),
                max_continuous_separated_pairs=cand["max_sep_pairs"],
                p_value=cand["p_value"],
                q_bh=cand["q_bh"],
                q_by=cand["q_by"],
                statistically_significant_bh=cand["sig_bh"],
                statistically_significant_by=cand["sig_by"],
                rebound_detected=cand["rebound"],
                propagated_to_neighbor=prop,
                testing_family_size=explicit_family_tests,
            )
        )

    provenance = {
        "family": family,
        "detection_mode": "ref_window_fdr",
        "testing_family_definition": f"single_trajectory x {family} x {n_ent}_entities x {n_post_blocks}_post_ref_blocks",
        "n_entities": n_ent,
        "n_post_ref_blocks": n_post_blocks,
        "n_total_tests": explicit_family_tests,
        "fdr_method": "Benjamini-Hochberg (primary) + Benjamini-Yekutieli (conservative check)",
        "fdr_alpha": fdr_alpha,
        "block_size_frames": bsize,
        "tau_corr_ns": diag.tau_corr_ns,
        "persistence_gate_ns": diag.persistence_gate_ns,
        "physical_thresholds": {
            "delta_warn_nm": delta_warn_nm,
            "delta_sep_nm": delta_sep_nm,
            "q_sep": q_sep,
        },
    }
    return events, diag, provenance
