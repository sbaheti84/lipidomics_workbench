import io
import tempfile
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy.signal import savgol_filter, find_peaks

import pyopenms as oms

# ============================================================
# Core helpers
# ============================================================

def ppm_window(target_mz: float, ppm: float) -> tuple[float, float]:
    delta = target_mz * ppm / 1_000_000.0
    return target_mz - delta, target_mz + delta


def smooth_signal(y: np.ndarray, window: int = 5, polyorder: int = 3) -> np.ndarray:
    if len(y) < 5:
        return y
    window = max(3, min(window, len(y)))
    if window % 2 == 0:
        window -= 1
    if polyorder >= window:
        polyorder = window - 1
    return savgol_filter(y, window_length=window, polyorder=polyorder)


def monotonic_interp_with_linear_extrapolation(x_new: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x_new = np.asarray(x_new, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    uniq = pd.DataFrame({"x": x, "y": y}).groupby("x", as_index=False)["y"].mean()
    x = uniq["x"].to_numpy()
    y = uniq["y"].to_numpy()

    out = np.interp(x_new, x, y)

    if len(x) >= 2:
        left_slope = (y[1] - y[0]) / (x[1] - x[0]) if x[1] != x[0] else 0.0
        right_slope = (y[-1] - y[-2]) / (x[-1] - x[-2]) if x[-1] != x[-2] else 0.0

        left_mask = x_new < x[0]
        right_mask = x_new > x[-1]

        out[left_mask] = y[0] + (x_new[left_mask] - x[0]) * left_slope
        out[right_mask] = y[-1] + (x_new[right_mask] - x[-1]) * right_slope

    return out


def detect_reference_columns(ref_df: pd.DataFrame) -> pd.DataFrame:
    cols = {c.lower().strip(): c for c in ref_df.columns}

    mz_col = None
    rt_col = None
    id_col = None
    charge_col = None
    type_col = None

    for c in ["calcmz", "mz", "mass", "precursormz", "targetmz"]:
        if c in cols: mz_col = cols[c]; break

    for c in ["basert", "rt", "retentiontime", "reference_rt", "refrt"]:
        if c in cols: rt_col = cols[c]; break

    for c in ["lipidid", "name", "analyte", "lipid", "species"]:
        if c in cols: id_col = cols[c]; break
        
    for c in ["charge", "z", "polarity"]:
        if c in cols: charge_col = cols[c]; break
        
    for c in ["compound", "type", "class", "is_or_lipid"]:
        if c in cols: type_col = cols[c]; break

    if mz_col is None or rt_col is None:
        raise ValueError("Could not detect the required reference columns.")

    out = ref_df.copy()
    if id_col is None:
        out["FeatureID"] = [f"feature_{i+1}" for i in range(len(out))]
        id_col = "FeatureID"
        
    if type_col is None:
        out["Type"] = "Unknown"
        type_col = "Type"

    if charge_col is None:
        out["ChargeSign"] = 1
    else:
        out["ChargeSign"] = out[charge_col].astype(str).apply(lambda x: -1 if "-" in x else 1)

    out = out[[id_col, mz_col, rt_col, "ChargeSign", type_col]].copy()
    out.columns = ["FeatureID", "TargetMz", "ReferenceRT", "ChargeSign", "Type"]
    
    out["TargetMz"] = pd.to_numeric(out["TargetMz"], errors="coerce")
    out["ReferenceRT"] = pd.to_numeric(out["ReferenceRT"], errors="coerce")
    out = out.dropna(subset=["TargetMz", "ReferenceRT"]).reset_index(drop=True)
    out = out.sort_values("ReferenceRT").reset_index(drop=True)
    
    return out


def load_mzml_experiment(mzml_bytes: bytes, suffix: str = ".mzML"):
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(mzml_bytes)
        tmp_path = tmp.name

    exp = oms.MSExperiment()
    oms.MzMLFile().load(tmp_path, exp)
    return exp, tmp_path


def experiment_to_ms1_dataframe(exp: oms.MSExperiment) -> pd.DataFrame:
    rows = []
    for i, spec in enumerate(exp.getSpectra()):
        if spec.getMSLevel() != 1:
            continue
        mz_arr, int_arr = spec.get_peaks()
        base_peak_int = float(np.max(int_arr)) if len(int_arr) else 0.0
        tic = float(np.sum(int_arr)) if len(int_arr) else 0.0
        rows.append({
            "scan_index": i,
            "rt_sec": float(spec.getRT()),
            "rt_min": float(spec.getRT()) / 60.0,
            "n_peaks": int(len(mz_arr)),
            "tic": tic,
            "base_peak_intensity": base_peak_int,
        })
    return pd.DataFrame(rows)


def extract_eic_from_experiment(exp: oms.MSExperiment, target_mz: float, ppm: float, expected_charge_sign: int) -> pd.DataFrame:
    mz_lo, mz_hi = ppm_window(target_mz, ppm)
    expected_pol = oms.IonSource.Polarity.NEGATIVE if expected_charge_sign == -1 else oms.IonSource.Polarity.POSITIVE
    
    rts = []
    ints = []

    for spec in exp.getSpectra():
        if spec.getMSLevel() != 1:
            continue
        pol = spec.getInstrumentSettings().getPolarity()
        if pol != expected_pol and pol != oms.IonSource.Polarity.POLNULL:
            continue
        mz_arr, int_arr = spec.get_peaks()
        mask = (mz_arr >= mz_lo) & (mz_arr <= mz_hi)
        intensity = float(np.sum(int_arr[mask])) if np.any(mask) else 0.0
        rt = float(spec.getRT()) / 60.0
        rts.append(rt)
        ints.append(intensity)

    best_eic = pd.DataFrame({"rt_min": rts, "intensity": ints})
    if best_eic.empty:
        best_eic["intensity_smooth"] = []
        return best_eic

    best_eic = best_eic.sort_values("rt_min").reset_index(drop=True)
    best_eic["intensity_smooth"] = smooth_signal(best_eic["intensity"].to_numpy(), window=3, polyorder=2)
    return best_eic


def parse_pattern_list(pattern_text: str) -> list[str]:
    """Parse comma/semicolon/newline separated text patterns for feature matching."""
    if pattern_text is None:
        return []
    text = str(pattern_text).replace(";", ",").replace("\n", ",")
    return [x.strip().upper() for x in text.split(",") if x.strip()]


def feature_matches_any_pattern(feature_id: str, patterns: list[str]) -> bool:
    """Case-insensitive substring matching for feature/class-specific peak-picking rules."""
    if not patterns:
        return False
    fid = str(feature_id).upper()
    return any(p in fid for p in patterns)


def find_peak_near_reference(
    eic: pd.DataFrame,
    ref_rt: float,
    rt_window: float,
    min_intensity: float,
    force_negative_delta: bool = False,
    hard_min_rt: float | None = None,
    hard_max_rt: float | None = None,
    enable_dominant_nearby_peak: bool = False,
    dominant_peak_ratio: float = 5.0,
    dominant_peak_max_distance: float = 1.0,
) -> dict:
    """Pick a real chromatographic apex near the expected RT.

    Default behavior remains the original logic:
    - detect local maxima
    - score by log-intensity and RT proximity

    Optional behavior for selected classes/features only:
    - if enable_dominant_nearby_peak=True, a much stronger nearby apex can override
      a tiny closest apex. This is useful for known edge-case classes such as TG IS,
      but should not be applied as a blanket rule to all lipids.
    """
    lo = ref_rt - rt_window
    hi = ref_rt + (0.05 if force_negative_delta else rt_window)

    if hard_min_rt is not None:
        lo = max(lo, hard_min_rt)
    if hard_max_rt is not None:
        hi = min(hi, hard_max_rt)

    local = eic[(eic["rt_min"] >= lo) & (eic["rt_min"] <= hi)].copy()

    if local.empty:
        return {
            "observed_rt": np.nan,
            "peak_intensity": 0.0,
            "status": "no_points_in_window",
            "peak_pick_reason": "no_points_in_window",
            "dominant_override_enabled": bool(enable_dominant_nearby_peak),
            "candidate_peak_count": 0,
        }

    y = local["intensity_smooth"].to_numpy(dtype=float)
    if len(y) >= 3 and np.nanmax(y) > 0:
        # Candidate true apices only. This avoids selecting shoulders/tails.
        min_height = max(float(min_intensity), float(np.nanmax(y)) * 0.01)
        peak_pos, props = find_peaks(y, height=min_height, distance=2)
    else:
        peak_pos = np.array([], dtype=int)

    if len(peak_pos) == 0:
        # Fallback for very narrow peaks represented by one/two scans.
        candidate = local.copy()
    else:
        candidate = local.iloc[peak_pos].copy()

    candidate["AbsDeltaToExpectedRT"] = (candidate["rt_min"] - ref_rt).abs()
    candidate["CandidateIntensity"] = candidate["intensity_smooth"].clip(lower=0)
    candidate_peak_count = int(len(candidate))

    # Keep the original low-intensity behavior.
    if candidate.empty:
        return {
            "observed_rt": np.nan,
            "peak_intensity": 0.0,
            "status": "no_candidate_peaks",
            "peak_pick_reason": "no_candidate_peaks",
            "dominant_override_enabled": bool(enable_dominant_nearby_peak),
            "candidate_peak_count": 0,
        }

    # Optional class/feature-specific dominant nearby peak override.
    # This is intentionally OFF unless requested by the caller.
    if enable_dominant_nearby_peak and len(candidate) >= 2:
        closest_idx = candidate["AbsDeltaToExpectedRT"].idxmin()
        strongest_idx = candidate["CandidateIntensity"].idxmax()
        closest_peak = candidate.loc[closest_idx]
        strongest_peak = candidate.loc[strongest_idx]

        closest_intensity = float(max(closest_peak["CandidateIntensity"], 1.0))
        strongest_intensity = float(strongest_peak["CandidateIntensity"])
        strongest_distance = float(strongest_peak["AbsDeltaToExpectedRT"])

        if (
            strongest_idx != closest_idx
            and strongest_distance <= float(dominant_peak_max_distance)
            and strongest_intensity >= closest_intensity * float(dominant_peak_ratio)
            and strongest_intensity >= float(min_intensity)
        ):
            return {
                "observed_rt": float(strongest_peak["rt_min"]),
                "peak_intensity": float(strongest_peak["intensity"]),
                "status": "matched",
                "peak_pick_reason": "class_specific_dominant_nearby_peak_override",
                "dominant_override_enabled": True,
                "candidate_peak_count": candidate_peak_count,
                "closest_candidate_rt": float(closest_peak["rt_min"]),
                "closest_candidate_intensity": float(closest_peak["intensity"]),
                "strongest_candidate_rt": float(strongest_peak["rt_min"]),
                "strongest_candidate_intensity": float(strongest_peak["intensity"]),
                "dominant_peak_ratio_observed": strongest_intensity / closest_intensity,
            }

    sigma = max(rt_window / 3.0, 0.03)
    dt = candidate["rt_min"] - ref_rt
    rt_weight = np.exp(-0.5 * (dt / sigma) ** 2)

    # Original scoring retained for normal/default peak picking.
    candidate["weighted_score"] = np.log1p(candidate["intensity_smooth"].clip(lower=0)) * rt_weight

    idx = candidate["weighted_score"].idxmax()
    peak = candidate.loc[idx]

    if float(peak["intensity_smooth"]) < min_intensity:
        return {
            "observed_rt": np.nan,
            "peak_intensity": float(peak["intensity"]),
            "status": "below_intensity_threshold",
            "peak_pick_reason": "below_intensity_threshold",
            "dominant_override_enabled": bool(enable_dominant_nearby_peak),
            "candidate_peak_count": candidate_peak_count,
        }

    return {
        "observed_rt": float(peak["rt_min"]),
        "peak_intensity": float(peak["intensity"]),
        "status": "matched",
        "peak_pick_reason": "original_weighted_rt_proximity_score",
        "dominant_override_enabled": bool(enable_dominant_nearby_peak),
        "candidate_peak_count": candidate_peak_count,
    }

def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Return weighted median. Falls back to ordinary median if weights are invalid."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values = values[mask]
    weights = weights[mask]
    if len(values) == 0:
        return np.nan
    if len(values) == 1:
        return float(values[0])
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cumsum = np.cumsum(weights)
    cutoff = 0.5 * np.sum(weights)
    return float(values[np.searchsorted(cumsum, cutoff)])


def classify_drift(delta_observed_minus_reference: float, threshold: float = 0.05) -> str:
    if not np.isfinite(delta_observed_minus_reference):
        return "unknown"
    if delta_observed_minus_reference < -threshold:
        return "earlier"
    if delta_observed_minus_reference > threshold:
        return "later"
    return "minimal"


def build_sliding_is_drift_windows(
    is_final_df: pd.DataFrame,
    drift_window_size: float,
    drift_window_step: float,
    min_local_is: int,
    start_rt: float = 0.0,
    end_rt: float | None = None,
) -> pd.DataFrame:
    """Build fixed/sliding RT drift windows from matched IS landmarks.

    This is different from the older anchor-IS audit table.

    Old behavior:
        one row per anchor IS, with window centered on that IS.

    New behavior:
        fixed/sliding windows such as 0-3, 1-4, 2-5...
        all IS whose ReferenceRT falls inside a window contribute to that
        regional drift estimate.

    The window table is used later to select the regional drift for each lipid.
    """
    rows = []
    if is_final_df is None or is_final_df.empty:
        return pd.DataFrame(rows)

    valid = is_final_df[
        (is_final_df["FinalStatus"] == "matched") &
        (is_final_df["UsedForDriftModel"] == True) &
        pd.notna(is_final_df["FinalDelta_ObservedMinusReference"])
    ].copy()

    all_is = is_final_df.copy()

    drift_window_size = max(float(drift_window_size), 0.05)
    drift_window_step = max(float(drift_window_step), 0.05)

    if end_rt is None:
        max_ref = float(np.nanmax(all_is["ReferenceRT"])) if not all_is.empty else 0.0
        end_rt = max_ref + drift_window_size

    starts = np.arange(float(start_rt), float(end_rt) + 1e-9, drift_window_step)

    for idx, lo in enumerate(starts, start=1):
        hi = lo + drift_window_size
        members_all = all_is[(all_is["ReferenceRT"] >= lo) & (all_is["ReferenceRT"] < hi)].copy()
        members_valid = valid[(valid["ReferenceRT"] >= lo) & (valid["ReferenceRT"] < hi)].copy()

        deltas = members_valid["FinalDelta_ObservedMinusReference"].to_numpy(dtype=float)
        median_delta = float(np.median(deltas)) if len(deltas) else np.nan
        mean_delta = float(np.mean(deltas)) if len(deltas) else np.nan

        rows.append({
            "WindowID": f"W{idx:03d}_{lo:.2f}_{hi:.2f}",
            "WindowStart": float(lo),
            "WindowEnd": float(hi),
            "WindowCenter": float((lo + hi) / 2.0),
            "DriftWindowSizeMin": drift_window_size,
            "DriftWindowStepMin": drift_window_step,
            "MinISRequired": int(min_local_is),
            "N_IS_InWindow_All": int(len(members_all)),
            "N_IS_InWindow_Used": int(len(members_valid)),
            "WindowHasEnoughIS": bool(len(members_valid) >= int(min_local_is)),
            "MedianDelta_ObservedMinusReference": median_delta,
            "MeanDelta_ObservedMinusReference": mean_delta,
            "IS_InWindow_All": "; ".join(members_all["FeatureID"].astype(str).tolist()),
            "IS_UsedForDrift": "; ".join(members_valid["FeatureID"].astype(str).tolist()),
            "IS_Deltas_UsedForDrift": "; ".join([
                f"{r.FeatureID}:{r.FinalDelta_ObservedMinusReference:.4f}"
                for r in members_valid.itertuples()
                if pd.notna(r.FinalDelta_ObservedMinusReference)
            ]),
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out[out["N_IS_InWindow_All"] > 0].reset_index(drop=True)
    return out


def get_sliding_window_is_drift(
    ref_rt: float,
    is_final_df: pd.DataFrame,
    sliding_window_df: pd.DataFrame,
    min_local_is: int,
    local_is_sigma: float,
    global_delta: float,
    max_local_delta_abs: float,
) -> tuple[float, str, pd.DataFrame, str, dict]:
    """Estimate local RT drift using fixed/sliding RT windows.

    For a lipid at ReferenceRT = ref_rt:
      1. Find sliding windows that contain ref_rt.
      2. Prefer windows with enough matched IS.
      3. Select the containing window whose center is closest to the lipid RT.
      4. Calculate a distance-weighted median from IS inside that selected window.
      5. Fall back to nearest IS/global median if the selected RT region lacks IS.
    """
    selected_info = {
        "SelectedWindowID": "",
        "SelectedWindowStart": np.nan,
        "SelectedWindowEnd": np.nan,
        "SelectedWindowCenter": np.nan,
        "CandidateWindowsContainingFeature": "",
    }

    if is_final_df is None or is_final_df.empty:
        return float(global_delta) if np.isfinite(global_delta) else 0.0, "no_is_fallback", pd.DataFrame(), "No matched IS available.", selected_info

    valid = is_final_df[
        (is_final_df["FinalStatus"] == "matched") &
        (is_final_df["UsedForDriftModel"] == True) &
        pd.notna(is_final_df["FinalDelta_ObservedMinusReference"])
    ].copy()

    if valid.empty:
        return float(global_delta) if np.isfinite(global_delta) else 0.0, "no_is_fallback", pd.DataFrame(), "No final matched IS available.", selected_info

    if sliding_window_df is None or sliding_window_df.empty:
        valid["DistanceToFeatureRT"] = (valid["ReferenceRT"] - ref_rt).abs()
        nearby = valid.sort_values("DistanceToFeatureRT").head(max(1, int(min_local_is))).copy()
        nearby["LocalWeight"] = 0.0
        delta = float(global_delta) if np.isfinite(global_delta) else 0.0
        return delta, "global_fallback_no_window_table", nearby, "No sliding window table available; used global median drift.", selected_info

    containing = sliding_window_df[
        (sliding_window_df["WindowStart"] <= ref_rt) &
        (ref_rt < sliding_window_df["WindowEnd"])
    ].copy()

    if containing.empty:
        valid["DistanceToFeatureRT"] = (valid["ReferenceRT"] - ref_rt).abs()
        nearby = valid.sort_values("DistanceToFeatureRT").head(max(1, int(min_local_is))).copy()
        nearby["LocalWeight"] = 0.0
        delta = float(global_delta) if np.isfinite(global_delta) else 0.0
        return delta, "global_fallback_no_containing_window", nearby, "No sliding RT window contained this lipid; used global median drift.", selected_info

    containing["DistanceWindowCenterToFeatureRT"] = (containing["WindowCenter"] - ref_rt).abs()
    containing["EnoughISRank"] = np.where(containing["N_IS_InWindow_Used"] >= int(min_local_is), 0, 1)

    selected_info["CandidateWindowsContainingFeature"] = "; ".join(containing["WindowID"].astype(str).tolist())

    containing = containing.sort_values(
        ["EnoughISRank", "DistanceWindowCenterToFeatureRT", "N_IS_InWindow_Used"],
        ascending=[True, True, False]
    )
    selected = containing.iloc[0]

    selected_info.update({
        "SelectedWindowID": selected["WindowID"],
        "SelectedWindowStart": float(selected["WindowStart"]),
        "SelectedWindowEnd": float(selected["WindowEnd"]),
        "SelectedWindowCenter": float(selected["WindowCenter"]),
    })

    lo = float(selected["WindowStart"])
    hi = float(selected["WindowEnd"])
    nearby = valid[(valid["ReferenceRT"] >= lo) & (valid["ReferenceRT"] < hi)].copy()
    nearby["DistanceToFeatureRT"] = (nearby["ReferenceRT"] - ref_rt).abs()

    if len(nearby) >= int(min_local_is):
        sigma = max(float(local_is_sigma), 0.05)
        nearby["LocalWeight"] = np.exp(-0.5 * (nearby["DistanceToFeatureRT"] / sigma) ** 2)
        delta = weighted_median(
            nearby["FinalDelta_ObservedMinusReference"].to_numpy(),
            nearby["LocalWeight"].to_numpy(),
        )
        mode = "sliding_window_weighted_median"
        notes = (
            f"Used sliding RT window {selected['WindowID']} "
            f"({lo:.2f}-{hi:.2f} min) with {len(nearby)} matched IS."
        )
    else:
        # FIX:
        # In this branch, a sliding window was selected, but it did not contain
        # enough matched IS landmarks. We fall back to the nearest matched IS
        # across the whole run. The original v7 code tried to sort `valid` by
        # DistanceToFeatureRT before creating that column, which caused:
        # KeyError: 'DistanceToFeatureRT'
        valid = valid.copy()
        valid["DistanceToFeatureRT"] = (valid["ReferenceRT"] - ref_rt).abs()
        nearest = valid.sort_values("DistanceToFeatureRT").head(max(1, int(min_local_is))).copy()
        nearest["LocalWeight"] = 0.0
        nearby = nearest
        delta = float(global_delta) if np.isfinite(global_delta) else 0.0
        mode = "global_fallback_insufficient_window_is"
        notes = (
            f"Sliding RT window {selected['WindowID']} ({lo:.2f}-{hi:.2f} min) "
            f"had only {len(valid[(valid['ReferenceRT'] >= lo) & (valid['ReferenceRT'] < hi)])} matched IS; "
            "used global median drift."
        )

    if np.isfinite(delta) and abs(delta) > max_local_delta_abs:
        capped = float(np.sign(delta) * max_local_delta_abs)
        notes += f" Local drift capped from {delta:.4f} to {capped:.4f} min."
        delta = capped
        mode = "capped_" + mode

    return float(delta), mode, nearby, notes, selected_info


def build_landmark_table(
    exp: oms.MSExperiment,
    reference_tbl: pd.DataFrame,
    ppm: float,
    is_rt_window: float,
    endo_rt_window: float,
    min_intensity: float,
    use_local_is_drift: bool = True,
    drift_window_size: float = 3.0,
    drift_window_step: float = 1.0,
    min_local_is: int = 2,
    local_is_sigma: float = 1.0,
    wrong_side_tolerance: float = 0.05,
    max_local_delta_abs: float = 2.0,
    use_class_specific_dominant_override: bool = True,
    dominant_override_feature_patterns: str = "TG",
    dominant_peak_ratio: float = 5.0,
    dominant_peak_max_distance: float = 1.0,
):
    rows = []
    all_eics = {}
    lipid_local_rows = []

    is_mask = reference_tbl["Type"].str.strip().str.upper() == "IS"
    is_refs = reference_tbl[is_mask].copy().sort_values("ReferenceRT").reset_index(drop=True)
    endo_refs = reference_tbl[~is_mask].copy().sort_values("ReferenceRT").reset_index(drop=True)

    dominant_patterns = parse_pattern_list(dominant_override_feature_patterns)

    # --- STEP 1: First-pass IS peak detection ---
    is_xs = []  # Observed RTs
    is_ys = []  # Reference RTs
    is_interim_results = []

    for _, row in is_refs.iterrows():
        feature_id = str(row["FeatureID"])
        target_mz = float(row["TargetMz"])
        ref_rt = float(row["ReferenceRT"])
        charge_sign = int(row.get("ChargeSign", 1))

        eic = extract_eic_from_experiment(exp, target_mz, ppm, charge_sign)
        all_eics[feature_id] = {"eic": eic, "target_mz": target_mz, "ref_rt": ref_rt}

        use_dominant_override = bool(use_class_specific_dominant_override) and feature_matches_any_pattern(feature_id, dominant_patterns)

        peak = find_peak_near_reference(
            eic, ref_rt, is_rt_window, min_intensity,
            force_negative_delta=False,
            enable_dominant_nearby_peak=use_dominant_override,
            dominant_peak_ratio=dominant_peak_ratio,
            dominant_peak_max_distance=dominant_peak_max_distance,
        )

        if peak["status"] == "matched":
            is_xs.append(peak["observed_rt"])
            is_ys.append(ref_rt)

        is_interim_results.append({
            "FeatureID": feature_id,
            "TargetMz": target_mz,
            "ReferenceRT": ref_rt,
            "FirstPassObservedRT": peak["observed_rt"],
            "FirstPassDelta_ObservedMinusReference": peak["observed_rt"] - ref_rt if pd.notna(peak["observed_rt"]) else np.nan,
            "FirstPassPeakIntensity": peak["peak_intensity"],
            "FirstPassStatus": peak["status"],
            "FirstPassPeakPickReason": peak.get("peak_pick_reason", ""),
            "DominantOverrideEnabled": peak.get("dominant_override_enabled", False),
            "CandidatePeakCount": peak.get("candidate_peak_count", np.nan),
            "ClosestCandidateRT": peak.get("closest_candidate_rt", np.nan),
            "StrongestCandidateRT": peak.get("strongest_candidate_rt", np.nan),
            "DominantPeakRatioObserved": peak.get("dominant_peak_ratio_observed", np.nan),
            "FinalObservedRT": peak["observed_rt"],
            "FinalDelta_ObservedMinusReference": peak["observed_rt"] - ref_rt if pd.notna(peak["observed_rt"]) else np.nan,
            "FinalPeakIntensity": peak["peak_intensity"],
            "FinalStatus": peak["status"],
            "FinalPeakPickReason": peak.get("peak_pick_reason", ""),
            "UsedForDriftModel": peak["status"] == "matched",
            "IS_SearchWindowMin": is_rt_window,
            "RepickApplied": False,
            "HardMinRT": np.nan,
            "HardMaxRT": np.nan,
        })

    median_firstpass_delta = float(np.median(np.array(is_xs) - np.array(is_ys))) if len(is_xs) else 0.0
    firstpass_direction = classify_drift(median_firstpass_delta, wrong_side_tolerance)

    # --- STEP 2: Re-pick IS with run-level side guard if global first-pass drift is directional ---
    if abs(median_firstpass_delta) > wrong_side_tolerance:
        repicked_results = []
        repick_xs = []
        repick_ys = []
        for r in is_interim_results:
            feature_id = r["FeatureID"]
            eic = all_eics[feature_id]["eic"]
            ref_rt = float(r["ReferenceRT"])
            hard_max_rt = ref_rt + wrong_side_tolerance if median_firstpass_delta < -wrong_side_tolerance else None
            hard_min_rt = ref_rt - wrong_side_tolerance if median_firstpass_delta > wrong_side_tolerance else None
            peak = find_peak_near_reference(
                eic, ref_rt, is_rt_window, min_intensity,
                force_negative_delta=False,
                hard_min_rt=hard_min_rt,
                hard_max_rt=hard_max_rt,
                enable_dominant_nearby_peak=bool(use_class_specific_dominant_override) and feature_matches_any_pattern(feature_id, dominant_patterns),
                dominant_peak_ratio=dominant_peak_ratio,
                dominant_peak_max_distance=dominant_peak_max_distance,
            )
            rr = dict(r)
            rr["FinalObservedRT"] = peak["observed_rt"]
            rr["FinalDelta_ObservedMinusReference"] = peak["observed_rt"] - ref_rt if pd.notna(peak["observed_rt"]) else np.nan
            rr["FinalPeakIntensity"] = peak["peak_intensity"]
            rr["FinalStatus"] = peak["status"]
            rr["FinalPeakPickReason"] = peak.get("peak_pick_reason", "")
            rr["DominantOverrideEnabled"] = peak.get("dominant_override_enabled", rr.get("DominantOverrideEnabled", False))
            rr["CandidatePeakCount"] = peak.get("candidate_peak_count", rr.get("CandidatePeakCount", np.nan))
            rr["ClosestCandidateRT"] = peak.get("closest_candidate_rt", rr.get("ClosestCandidateRT", np.nan))
            rr["StrongestCandidateRT"] = peak.get("strongest_candidate_rt", rr.get("StrongestCandidateRT", np.nan))
            rr["DominantPeakRatioObserved"] = peak.get("dominant_peak_ratio_observed", rr.get("DominantPeakRatioObserved", np.nan))
            rr["UsedForDriftModel"] = peak["status"] == "matched"
            rr["RepickApplied"] = True
            rr["HardMinRT"] = hard_min_rt if hard_min_rt is not None else np.nan
            rr["HardMaxRT"] = hard_max_rt if hard_max_rt is not None else np.nan
            repicked_results.append(rr)
            if peak["status"] == "matched":
                repick_xs.append(peak["observed_rt"])
                repick_ys.append(ref_rt)
        is_interim_results = repicked_results
        if len(repick_xs) >= 1:
            is_xs, is_ys = repick_xs, repick_ys

    median_final_delta = float(np.median(np.array(is_xs) - np.array(is_ys))) if len(is_xs) else 0.0
    final_direction = classify_drift(median_final_delta, wrong_side_tolerance)

    is_drift_df = pd.DataFrame(is_interim_results)
    if not is_drift_df.empty:
        is_drift_df["MedianFirstPassDelta_ObservedMinusReference"] = median_firstpass_delta
        is_drift_df["FirstPassDriftDirection"] = firstpass_direction
        is_drift_df["MedianFinalDelta_ObservedMinusReference"] = median_final_delta
        is_drift_df["FinalDriftDirection"] = final_direction
        is_drift_df["WrongSideToleranceMin"] = wrong_side_tolerance

    is_window_membership_df = build_sliding_is_drift_windows(
        is_drift_df,
        drift_window_size=drift_window_size,
        drift_window_step=drift_window_step,
        min_local_is=min_local_is,
        start_rt=0.0,
        end_rt=float(reference_tbl["ReferenceRT"].max()) + drift_window_size if not reference_tbl.empty else None,
    )

    # --- STEP 3: Global interpolation curve after IS re-picking ---
    if len(is_xs) >= 2:
        def predict_observed_rt(ref_rt_val):
            return monotonic_interp_with_linear_extrapolation(
                np.array([ref_rt_val]),
                np.array(is_ys, dtype=float),
                np.array(is_xs, dtype=float)
            )[0]
    elif len(is_xs) == 1:
        constant_delta = is_xs[0] - is_ys[0]
        def predict_observed_rt(ref_rt_val):
            return ref_rt_val + constant_delta
    else:
        def predict_observed_rt(ref_rt_val):
            return ref_rt_val

    # --- STEP 4: Finalize IS rows ---
    for r in is_interim_results:
        expected_rt = predict_observed_rt(r["ReferenceRT"])
        rows.append({
            "FeatureID": r["FeatureID"],
            "Type": "IS",
            "TargetMz": r["TargetMz"],
            "ReferenceRT": r["ReferenceRT"],
            "ObservedRT": r["FinalObservedRT"],
            "PeakIntensity": r["FinalPeakIntensity"],
            "Status": r["FinalStatus"],
            "ExpectedRT": expected_rt,
            "ExpectedRTMode": "IS_final_pick",
            "GlobalISDelta_ObservedMinusReference": median_final_delta,
            "LocalISDelta_ObservedMinusReference": r["FinalDelta_ObservedMinusReference"],
            "LocalISCount": 1 if r["FinalStatus"] == "matched" else 0,
            "LocalISUsed": r["FeatureID"] if r["FinalStatus"] == "matched" else "",
            "PeakDirectionGuard": final_direction,
            "PeakPickReason": r.get("FinalPeakPickReason", ""),
            "DominantOverrideEnabled": r.get("DominantOverrideEnabled", False),
        })

    # --- STEP 5: Endogenous lipids using sliding-window local IS drift when possible ---
    for _, row in endo_refs.iterrows():
        feature_id = str(row["FeatureID"])
        target_mz = float(row["TargetMz"])
        ref_rt = float(row["ReferenceRT"])
        charge_sign = int(row.get("ChargeSign", 1))

        global_expected_rt = float(predict_observed_rt(ref_rt))
        global_delta = global_expected_rt - ref_rt

        if use_local_is_drift:
            local_delta, expected_mode, nearby_is, notes, selected_window_info = get_sliding_window_is_drift(
                ref_rt=ref_rt,
                is_final_df=is_drift_df,
                sliding_window_df=is_window_membership_df,
                min_local_is=min_local_is,
                local_is_sigma=local_is_sigma,
                global_delta=median_final_delta if np.isfinite(median_final_delta) else global_delta,
                max_local_delta_abs=max_local_delta_abs,
            )
            expected_rt = ref_rt + local_delta
        else:
            nearby_is = pd.DataFrame()
            selected_window_info = {
                "SelectedWindowID": "",
                "SelectedWindowStart": np.nan,
                "SelectedWindowEnd": np.nan,
                "SelectedWindowCenter": np.nan,
                "CandidateWindowsContainingFeature": "",
            }
            local_delta = np.nan
            expected_mode = "global_interpolation_only"
            notes = "Sliding-window local IS drift disabled."
            expected_rt = global_expected_rt

        # Local drift direction wins for this lipid if available; otherwise use global direction.
        direction_delta = local_delta if pd.notna(local_delta) else median_final_delta
        local_direction = classify_drift(direction_delta, wrong_side_tolerance)
        if local_direction == "earlier":
            hard_max_rt = ref_rt + wrong_side_tolerance
            hard_min_rt = None
        elif local_direction == "later":
            hard_min_rt = ref_rt - wrong_side_tolerance
            hard_max_rt = None
        else:
            hard_min_rt = None
            hard_max_rt = None

        eic = extract_eic_from_experiment(exp, target_mz, ppm, charge_sign)
        all_eics[feature_id] = {"eic": eic, "target_mz": target_mz, "ref_rt": ref_rt}

        peak = find_peak_near_reference(
            eic, expected_rt, endo_rt_window, min_intensity,
            force_negative_delta=False,
            hard_min_rt=hard_min_rt,
            hard_max_rt=hard_max_rt,
        )

        nearby_names = ""
        nearby_deltas = ""
        nearby_count = 0
        if nearby_is is not None and not nearby_is.empty:
            nearby_count = int(len(nearby_is))
            nearby_names = "; ".join(nearby_is["FeatureID"].astype(str).tolist())
            nearby_deltas = "; ".join([
                f"{r.FeatureID}:{r.FinalDelta_ObservedMinusReference:.4f}"
                for r in nearby_is.itertuples()
                if pd.notna(r.FinalDelta_ObservedMinusReference)
            ])

        lipid_local_rows.append({
            "FeatureID": feature_id,
            "Type": "Lipid",
            "TargetMz": target_mz,
            "ReferenceRT": ref_rt,
            "GlobalExpectedRT": global_expected_rt,
            "GlobalDelta_ObservedMinusReference": global_delta,
            "GlobalMedianISDelta_ObservedMinusReference": median_final_delta,
            "LocalExpectedRT": expected_rt,
            "LocalDelta_ObservedMinusReference": local_delta,
            "LocalDriftDirection": local_direction,
            "ExpectedRTMode": expected_mode,
            "DriftWindowSizeMin": drift_window_size,
            "DriftWindowStepMin": drift_window_step,
            "SelectedWindowID": selected_window_info.get("SelectedWindowID", ""),
            "SelectedWindowStart": selected_window_info.get("SelectedWindowStart", np.nan),
            "SelectedWindowEnd": selected_window_info.get("SelectedWindowEnd", np.nan),
            "SelectedWindowCenter": selected_window_info.get("SelectedWindowCenter", np.nan),
            "CandidateWindowsContainingFeature": selected_window_info.get("CandidateWindowsContainingFeature", ""),
            "MinLocalISRequired": min_local_is,
            "LocalISSigmaMin": local_is_sigma,
            "NearbyISCount": nearby_count,
            "NearbyISUsed": nearby_names,
            "NearbyISDeltas": nearby_deltas,
            "HardMinRT": hard_min_rt if hard_min_rt is not None else np.nan,
            "HardMaxRT": hard_max_rt if hard_max_rt is not None else np.nan,
            "PickedObservedRT": peak["observed_rt"],
            "PickedDelta_ObservedMinusReference": peak["observed_rt"] - ref_rt if pd.notna(peak["observed_rt"]) else np.nan,
            "PickedPeakIntensity": peak["peak_intensity"],
            "PeakStatus": peak["status"],
            "Notes": notes,
        })

        rows.append({
            "FeatureID": feature_id,
            "Type": "Lipid",
            "TargetMz": target_mz,
            "ReferenceRT": ref_rt,
            "ObservedRT": peak["observed_rt"],
            "PeakIntensity": peak["peak_intensity"],
            "Status": peak["status"],
            "ExpectedRT": expected_rt,
            "ExpectedRTMode": expected_mode,
            "GlobalISDelta_ObservedMinusReference": median_final_delta,
            "LocalISDelta_ObservedMinusReference": local_delta,
            "LocalISCount": nearby_count,
            "LocalISUsed": nearby_names,
            "PeakDirectionGuard": local_direction,
        })

    df = pd.DataFrame(rows)
    lipid_local_window_df = pd.DataFrame(lipid_local_rows)

    valid_deltas = df["ReferenceRT"] - df["ObservedRT"]
    avg_global_shift = float(valid_deltas.median()) if not valid_deltas.dropna().empty else 0.0

    return df, all_eics, avg_global_shift, is_drift_df, is_window_membership_df, lipid_local_window_df

def fit_alignment_function(landmarks_df: pd.DataFrame):
    valid = landmarks_df.dropna(subset=["ObservedRT", "ReferenceRT"]).copy()
    if len(valid) < 2:
        return None, "Not enough matched landmarks to build RT alignment."

    x = valid["ObservedRT"].to_numpy(dtype=float)
    y = valid["ReferenceRT"].to_numpy(dtype=float)

    uniq = pd.DataFrame({"x": x, "y": y}).groupby("x", as_index=False)["y"].mean()
    x = uniq["x"].to_numpy()
    y = uniq["y"].to_numpy()

    if len(x) < 2:
        return None, "Not enough unique matched landmarks to build RT alignment."

    def mapper(observed_rt_min_values: np.ndarray) -> np.ndarray:
        return monotonic_interp_with_linear_extrapolation(observed_rt_min_values, x, y)

    valid["AlignedRT"] = mapper(valid["ObservedRT"].to_numpy())
    valid["RawShiftMin"] = valid["ReferenceRT"] - valid["ObservedRT"]
    valid["ResidualAfterAlignmentMin"] = valid["ReferenceRT"] - valid["AlignedRT"]

    return {"mapper": mapper, "landmarks_eval": valid, "obs_x": x, "ref_y": y}, None


def apply_alignment_to_experiment(exp: oms.MSExperiment, mapper) -> oms.MSExperiment:
    out = oms.MSExperiment(exp)
    new_spectra = []
    for spec in out.getSpectra():
        old_rt_min = float(spec.getRT()) / 60.0
        new_rt_min = float(mapper(np.array([old_rt_min]))[0])
        spec.setRT(new_rt_min * 60.0)
        new_spectra.append(spec)
    out.setSpectra(new_spectra)

    new_chroms = []
    for chrom in out.getChromatograms():
        peaks = chrom.get_peaks()
        if len(peaks) == 2:
            rt_arr, int_arr = peaks
            rt_arr = np.asarray(rt_arr, dtype=float) / 60.0
            new_rt_arr = mapper(rt_arr) * 60.0
            chrom.set_peaks((new_rt_arr, np.asarray(int_arr, dtype=float)))
        new_chroms.append(chrom)
    out.setChromatograms(new_chroms)
    return out


def save_experiment_to_bytes(exp: oms.MSExperiment) -> bytes:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mzML") as tmp:
        tmp_path = tmp.name
    try:
        oms.MzMLFile().store(tmp_path, exp)
        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def make_qc_summary(ms1_df_before: pd.DataFrame, ms1_df_after: pd.DataFrame, landmarks_eval: pd.DataFrame | None) -> pd.DataFrame:
    rows = [
        {"Metric": "MS1 scans", "Value": len(ms1_df_before)},
        {"Metric": "Min RT before (min)", "Value": ms1_df_before["rt_min"].min() if not ms1_df_before.empty else np.nan},
        {"Metric": "Max RT before (min)", "Value": ms1_df_before["rt_min"].max() if not ms1_df_before.empty else np.nan},
        {"Metric": "Min RT after (min)", "Value": ms1_df_after["rt_min"].min() if not ms1_df_after.empty else np.nan},
        {"Metric": "Max RT after (min)", "Value": ms1_df_after["rt_min"].max() if not ms1_df_after.empty else np.nan},
    ]
    if landmarks_eval is not None and not landmarks_eval.empty:
        rows.extend([
            {"Metric": "Matched landmarks", "Value": len(landmarks_eval)},
            {"Metric": "Median absolute raw shift (min)", "Value": float(np.median(np.abs(landmarks_eval["RawShiftMin"])))},
            {"Metric": "RMSE after alignment (min)", "Value": float(np.sqrt(np.mean(landmarks_eval["ResidualAfterAlignmentMin"] ** 2)))},
        ])
    return pd.DataFrame(rows)

# ============================================================
# Advanced QC Diagnostics Plotting blocks (Grids Disabled)
# ============================================================

def plot_interactive_bubble_qc(landmarks_df: pd.DataFrame, sample_name: str):
    valid = landmarks_df.dropna(subset=["ObservedRT", "ReferenceRT"]).copy()
    if valid.empty:
        return None
    valid["Shift"] = valid["ReferenceRT"] - valid["ObservedRT"]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=valid["TargetMz"], y=valid["Shift"], mode='markers',
        marker=dict(
            size=np.log1p(valid["PeakIntensity"]) * 1.5,
            color=valid["ReferenceRT"], colorscale='Viridis', showscale=True,
            colorbar=dict(title="Reference RT")
        ),
        text=valid["FeatureID"],
        hovertemplate="<b>%{text}</b><br>m/z: %{x:.4f}<br>Shift: %{y:.3f} min<br><extra></extra>"
    ))
    fig.update_layout(
        title=f"{sample_name}: Landmark Drift Profile (Size = Intensity)",
        xaxis_title="Target m/z", yaxis_title="Shift (Reference - Observed, min)",
        template="plotly_white"
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig


import plotly.express as px  # Needed to pull the qualitative color palettes

def plot_lipid_class_drift(landmarks_df: pd.DataFrame, sample_name: str):
    """Groups features by simplified lipid families and generates a clean, multi-color boxplot."""
    valid = landmarks_df.dropna(subset=["ObservedRT", "ReferenceRT"]).copy()
    if valid.empty:
        return None
    
    valid["Shift"] = valid["ReferenceRT"] - valid["ObservedRT"]
    
    # Clean up and normalize structural labels to broad families
    def generalize_class(feature_id):
        fid = str(feature_id).strip()
        if "Ceramide" in fid:
            return "Ceramide"
        return fid.split("(")[0] if "(" in fid else "Other"
        
    valid["Class"] = valid["FeatureID"].apply(generalize_class)
    
    # Sort classes by their absolute median shift
    class_order = valid.groupby("Class")["Shift"].median().abs().sort_values().index
    
    # Pull a robust, distinct multi-color palette (24 unique crisp colors)
    color_palette = px.colors.qualitative.Dark24
    
    fig = go.Figure()
    
    # Inject standard, clean boxplots with unique rotating colors
    for idx, lipid_class in enumerate(class_order):
        class_df = valid[valid["Class"] == lipid_class]
        
        # Cycle through colors safely if you have more than 24 classes
        assigned_color = color_palette[idx % len(color_palette)]
        
        # Create a matching transparent fill color for the box interior
        # Converts hex/rgb string to a subtle transparent rgba fill
        if assigned_color.startswith("#"):
            # Hex to RGBA conversion
            h = assigned_color.lstrip('#')
            rgb = tuple(int(h[i:i+2], 16) for i in (0, 2, 4))
            fill_color = f"rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, 0.18)"
        else:
            fill_color = "rgba(100, 100, 100, 0.18)"

        fig.add_trace(go.Box(
            y=class_df["Shift"],
            name=lipid_class,
            boxpoints="outliers",  # Keeps point clutter out
            marker=dict(
                size=4, 
                color="#E74C3C"   # Keeps outlier points distinct red
            ), 
            fillcolor=fill_color,
            line=dict(
                width=1.6,
                color=assigned_color  # Each family gets its own clean line color
            )
        ))
        
    # Baseline benchmark line
    fig.add_hline(y=0.0, line_dash="dash", line_color="#BDC3C7", line_width=1.5)
    
    fig.update_layout(
        title=f"<b>{sample_name}</b><br><span style='font-size:13px; color:gray;'>Retention Time Drift Profile Distributed by Structural Family</span>",
        xaxis_title="Methanol / Lipid Family",
        yaxis_title="Shift (Reference - Observed, min)",
        template="plotly_white",
        showlegend=False,
        height=450,
        margin=dict(l=50, r=30, t=70, b=80)
    )
    
    fig.update_xaxes(showgrid=False, tickangle=35, tickfont=dict(size=11))
    fig.update_yaxes(showgrid=False, zeroline=False)
    
    return fig


def plot_cohort_alignment_heatmap(merged_intensity_df: pd.DataFrame):
    if merged_intensity_df is None or merged_intensity_df.empty:
        return None
    delta_cols = [c for c in merged_intensity_df.columns if c.startswith("ΔRT ")]
    if not delta_cols:
        return None
        
    heatmap_data = merged_intensity_df.set_index("FeatureID")[delta_cols].abs()
    clean_sample_names = [c.replace("ΔRT ", "") for c in delta_cols]
    
    fig = go.Figure(data=go.Heatmap(
        z=heatmap_data.to_numpy(), x=clean_sample_names, y=heatmap_data.index,
        colorscale='Hot', reversescale=True, colorbar=dict(title="Abs Deviation (min)")
    ))
    fig.update_layout(
        title="Cohort Run Monitor: Absolute Realignment Error Matrix",
        xaxis_title="Injection / Sample", yaxis_title="Feature Identifier",
        template="plotly_white", height=max(400, len(heatmap_data) * 15)
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig


def plot_reference_distribution(reference_tbl: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(reference_tbl["ReferenceRT"], reference_tbl["TargetMz"], s=20)
    ax.set_xlabel("Reference RT (min)")
    ax.set_ylabel("Target m/z")
    ax.set_title("Reference landmarks across RT and m/z")
    ax.grid(False)
    fig.tight_layout()
    return fig


def plot_tic_bpc(ms1_df: pd.DataFrame, title_prefix: str):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(ms1_df["rt_min"], ms1_df["tic"], label="TIC")
    ax.plot(ms1_df["rt_min"], ms1_df["base_peak_intensity"], label="Base Peak")
    ax.set_xlabel("RT (min)")
    ax.set_ylabel("Intensity")
    ax.set_title(f"{title_prefix}: TIC and Base Peak")
    ax.grid(False)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_ms1_peak_density(ms1_df: pd.DataFrame, title_prefix: str):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(ms1_df["rt_min"], ms1_df["n_peaks"])
    ax.set_xlabel("RT (min)")
    ax.set_ylabel("Number of peaks per MS1 scan")
    ax.set_title(f"{title_prefix}: MS1 Peak Density")
    ax.grid(False)
    fig.tight_layout()
    return fig


def plot_landmark_match_status(landmarks_df: pd.DataFrame, sample_name: str):
    counts = landmarks_df["Status"].value_counts().reset_index()
    counts.columns = ["Status", "Count"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(counts["Status"], counts["Count"])
    ax.set_xlabel("Status")
    ax.set_ylabel("Count")
    ax.set_title(f"{sample_name}: Landmark Match Status")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(False)
    fig.tight_layout()
    return fig


def plot_alignment_curve(landmarks_eval: pd.DataFrame, obs_x: np.ndarray, ref_y: np.ndarray, sample_name: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(landmarks_eval["ObservedRT"], landmarks_eval["ReferenceRT"], s=25)
    xs = np.linspace(min(obs_x), max(obs_x), 300)
    ys = monotonic_interp_with_linear_extrapolation(xs, obs_x, ref_y)
    ax.plot(xs, ys, linewidth=2)
    ax.set_xlabel("Observed RT (min)")
    ax.set_ylabel("Reference RT (min)")
    ax.set_title(f"{sample_name}: Alignment Curve")
    ax.grid(False)
    fig.tight_layout()
    return fig


def plot_shift_vs_rt(landmarks_eval: pd.DataFrame, sample_name: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(landmarks_eval["ReferenceRT"], landmarks_eval["RawShiftMin"], s=25)
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_xlabel("Reference RT (min)")
    ax.set_ylabel("Reference - Observed (min)")
    ax.set_title(f"{sample_name}: Raw RT Shift")
    ax.grid(False)
    fig.tight_layout()
    return fig


def plot_residuals(landmarks_eval: pd.DataFrame, sample_name: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(landmarks_eval["ReferenceRT"], landmarks_eval["ResidualAfterAlignmentMin"], s=25)
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_xlabel("Reference RT (min)")
    ax.set_ylabel("Residual after alignment (min)")
    ax.set_title(f"{sample_name}: Residual Error After Alignment")
    ax.grid(False)
    fig.tight_layout()
    return fig


def plot_rt_before_after(ms1_df_before: pd.DataFrame, ms1_df_after: pd.DataFrame, sample_name: str):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(ms1_df_before["rt_min"], ms1_df_before["tic"], label="Before")
    ax.plot(ms1_df_after["rt_min"], ms1_df_after["tic"], label="After")
    ax.set_xlabel("RT (min)")
    ax.set_ylabel("TIC")
    ax.set_title(f"{sample_name}: TIC Before vs After RT Realignment")
    ax.legend()
    ax.grid(False)
    fig.tight_layout()
    return fig


def plot_interactive_eic(payload: dict, feature_id: str, sample_name: str, landmarks_df: pd.DataFrame = None):
    eic = payload["eic"]
    target_mz = payload["target_mz"]
    ref_rt = payload["ref_rt"]
    feature_type = "Unknown"
    expected_rt = np.nan
    expected_mode = ""

    if landmarks_df is not None:
        feat_match_for_title = landmarks_df[landmarks_df["FeatureID"] == feature_id]
        if not feat_match_for_title.empty:
            if "Type" in feat_match_for_title.columns:
                feature_type = str(feat_match_for_title["Type"].iloc[0])
            if "ExpectedRT" in feat_match_for_title.columns:
                expected_rt = feat_match_for_title["ExpectedRT"].iloc[0]
            if "ExpectedRTMode" in feat_match_for_title.columns:
                expected_mode = str(feat_match_for_title["ExpectedRTMode"].iloc[0])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=eic["rt_min"], y=eic["intensity"], mode='lines', name='Raw EIC', 
        line=dict(color='gray', width=1), opacity=0.6
    ))
    fig.add_trace(go.Scatter(
        x=eic["rt_min"], y=eic["intensity_smooth"], mode='lines', name='Smoothed EIC', 
        line=dict(color='blue', width=2)
    ))
    
    fig.add_vline(x=ref_rt, line_dash="dash", line_color="red", annotation_text="Reference RT", annotation_position="top right")
    if pd.notna(expected_rt) and np.isfinite(float(expected_rt)):
        fig.add_vline(x=float(expected_rt), line_dash="dot", line_color="purple", annotation_text="Expected RT", annotation_position="top left")

    if landmarks_df is not None:
        feat_match = landmarks_df[landmarks_df["FeatureID"] == feature_id]
        if not feat_match.empty:
            obs_rt = feat_match["ObservedRT"].values[0]
            peak_int = feat_match["PeakIntensity"].values[0]
            status = feat_match["Status"].values[0]
            
            # CRITICAL FIX: Ensure obs_rt is valid and not NaN before passing to Plotly
            if pd.notna(obs_rt) and not np.isnan(obs_rt) and peak_int > 0:
                fig.add_annotation(
                    x=float(obs_rt),
                    y=float(peak_int),
                    xref="x",
                    yref="y",
                    text=f"Picked Peak ({obs_rt:.2f} min)",
                    showarrow=True,
                    arrowhead=2,
                    arrowsize=1,
                    arrowwidth=2,
                    arrowcolor="#2ca02c",
                    ax=0,
                    ay=-40,
                    bordercolor="#2ca02c",
                    borderwidth=1,
                    borderpad=4,
                    bgcolor="white",
                    opacity=0.9,
                    font=dict(color="#2ca02c", size=11)
                )
            else:
                # Safely fallback to a clean text label inside the plot window if no peak was picked
                fig.add_annotation(
                    xref="paper", yref="paper",
                    x=0.05, y=0.95,
                    text=f"Feature Status: {status} (No Peak Found)",
                    showarrow=False,
                    align="left",
                    bgcolor="#ffcccc",
                    bordercolor="red",
                    borderwidth=1,
                    font=dict(color="red", size=12)
                )

    title_extra = f" | Expected mode: {expected_mode}" if expected_mode else ""
    fig.update_layout(
        title=f"{sample_name}: [{feature_type}] {feature_id} | m/z {target_mz:.4f}{title_extra}",
        xaxis_title="RT (min)", yaxis_title="Intensity",
        template="plotly_white", hovermode="x unified",
        margin=dict(l=40, r=40, t=40, b=40), height=400
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig

# ============================================================
# Main dashboard orchestrator
# ============================================================

def main():
    st.write(
        "Upload a reference Excel file and one or more mzML files. The app detects landmark lipids from MS1, builds a sample-specific RT mapping, "
        "shows QC plots and tables at each stage, writes realigned mzML files, and exports text tables for review."
    )

    if "run_complete" not in st.session_state:
        st.session_state.run_complete = False
    if "sample_data" not in st.session_state:
        st.session_state.sample_data = {}
    if "summary_df" not in st.session_state:
        st.session_state.summary_df = None
    if "merged_intensity_df" not in st.session_state:
        st.session_state.merged_intensity_df = None
    if "combined_is_drift_df" not in st.session_state:
        st.session_state.combined_is_drift_df = None
    if "combined_is_window_df" not in st.session_state:
        st.session_state.combined_is_window_df = None
    if "combined_lipid_local_window_df" not in st.session_state:
        st.session_state.combined_lipid_local_window_df = None
    if "zip_bytes" not in st.session_state:
        st.session_state.zip_bytes = None
    if "excel_bytes" not in st.session_state:
        st.session_state.excel_bytes = None
    if "tsv_bytes" not in st.session_state:
        st.session_state.tsv_bytes = None

    ref_file = st.file_uploader("Upload reference Excel file", type=["xlsx", "xls"])
    mzml_files = st.file_uploader("Upload one or more mzML files", type=["mzML", "mzml"], accept_multiple_files=True)

    st.subheader("Settings")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        ppm = st.number_input("m/z tolerance (ppm)", min_value=1.0, max_value=100.0, value=5.0, step=1.0)
    with col2:
        is_rt_window = st.number_input("IS broad search window (± min)", min_value=1.0, max_value=10.0, value=3.0, step=0.5)
    with col3:
        endo_rt_window = st.number_input("Lipid peak search window (± min)", min_value=0.05, max_value=5.0, value=1.0, step=0.05)
    with col4:
        min_intensity = st.number_input("Minimum smoothed peak intensity", min_value=0.0, value=1000.0, step=100.0)

    st.markdown("#### Sliding-window local IS drift settings")
    st.caption(
        "IS peak search still uses the broad IS search window above. "
        "These settings define fixed/sliding RT regions for local drift calculation, "
        "for example 0-3, 1-4, 2-5 min."
    )
    use_local_is_drift = st.checkbox("Use sliding-window IS drift for lipid expected RT", value=True)
    col5, col6, col7, col8 = st.columns(4)
    with col5:
        drift_window_size = st.number_input("RT drift window size (min)", min_value=0.25, max_value=10.0, value=3.0, step=0.25)
    with col6:
        drift_window_step = st.number_input("Sliding window step (min)", min_value=0.10, max_value=10.0, value=1.0, step=0.10)
    with col7:
        min_local_is = st.number_input("Minimum IS per RT window", min_value=1, max_value=20, value=2, step=1)
    with col8:
        local_is_sigma = st.number_input("Within-window IS weighting sigma (min)", min_value=0.10, max_value=5.0, value=1.0, step=0.10)

    col9, col10 = st.columns(2)
    with col9:
        wrong_side_tolerance = st.number_input("Wrong-side RT tolerance (min)", min_value=0.0, max_value=0.50, value=0.05, step=0.01)
    with col10:
        max_local_delta_abs = st.number_input("Maximum allowed local IS drift magnitude (min)", min_value=0.25, max_value=10.0, value=2.0, step=0.25)

    st.markdown("#### Class-specific IS peak-picking override")
    st.caption(
        "Default peak picking is unchanged. This optional rule is applied only to IS features whose names contain the selected text, "
        "for example TG internal standards. It helps avoid picking a small close shoulder when a much larger nearby TG IS peak is present."
    )
    use_class_specific_dominant_override = st.checkbox(
        "Enable dominant nearby peak override only for selected IS features",
        value=True,
    )
    col11, col12, col13 = st.columns(3)
    with col11:
        dominant_override_feature_patterns = st.text_input(
            "Apply only when IS name contains",
            value="TG",
            help="Comma-separated patterns. Examples: TG, TG-d5, 18:1-17:1-18:1 TG-d5",
        )
    with col12:
        dominant_peak_ratio = st.number_input(
            "Dominant peak must be this many times higher",
            min_value=1.0,
            max_value=50.0,
            value=5.0,
            step=1.0,
        )
    with col13:
        dominant_peak_max_distance = st.number_input(
            "Dominant IS peak max RT distance (min)",
            min_value=0.05,
            max_value=3.0,
            value=1.0,
            step=0.05,
        )

    show_tables = st.checkbox("Show detailed QC tables", value=True)

    reference_tbl = None
    if ref_file is not None:
        try:
            reference_raw = pd.read_excel(ref_file)
            reference_tbl = detect_reference_columns(reference_raw)
            st.info(f"Loaded reference file with {len(reference_tbl)} usable landmarks.")
            st.dataframe(reference_tbl.head(25), use_container_width=True)

            fig = plot_reference_distribution(reference_tbl)
            st.pyplot(fig)
            plt.close(fig)
        except Exception as e:
            st.error(f"Failed to parse reference file: {e}")
            st.stop()

    run_button = st.button("Run RT realignment and QC", type="primary", use_container_width=True)

    if run_button:
        if reference_tbl is None:
            st.error("Please upload the reference Excel file.")
            st.stop()
        if not mzml_files:
            st.error("Please upload at least one mzML file.")
            st.stop()

        st.session_state.run_complete = False
        st.session_state.sample_data = {}
        
        all_summary = []
        combined_landmarks = []
        combined_is_drift = []
        combined_is_windows = []
        combined_lipid_local_windows = []
        excel_outputs = {}
        zip_buffer = io.BytesIO()

        progress = st.progress(0)
        status_box = st.empty()

        with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for i, mzml_up in enumerate(mzml_files, start=1):
                sample_name = Path(mzml_up.name).stem
                status_box.info(f"Processing {sample_name} ({i}/{len(mzml_files)})")

                sdata = {
                    "ms1_before": None, "landmarks_df": None, "all_eics": None,
                    "is_drift_df": None, "is_window_df": None, "lipid_local_window_df": None,
                    "landmarks_eval": None, "obs_x": None, "ref_y": None, 
                    "ms1_after": None, "qc_summary": None, "fit_err": None, "error": None
                }

                try:
                    exp, tmp_path = load_mzml_experiment(mzml_up.getvalue())
                    ms1_before = experiment_to_ms1_dataframe(exp)
                    sdata["ms1_before"] = ms1_before
                    
                    if ms1_before.empty:
                        raise ValueError("No MS1 spectra detected in the input mzML.")

                    landmarks_df, all_eics, avg_is_shift, is_drift_df, is_window_df, lipid_local_window_df = build_landmark_table(
                        exp, reference_tbl, ppm, is_rt_window, endo_rt_window, min_intensity,
                        use_local_is_drift=use_local_is_drift,
                        drift_window_size=drift_window_size,
                        drift_window_step=drift_window_step,
                        min_local_is=int(min_local_is),
                        local_is_sigma=local_is_sigma,
                        wrong_side_tolerance=wrong_side_tolerance,
                        max_local_delta_abs=max_local_delta_abs,
                        use_class_specific_dominant_override=use_class_specific_dominant_override,
                        dominant_override_feature_patterns=dominant_override_feature_patterns,
                        dominant_peak_ratio=dominant_peak_ratio,
                        dominant_peak_max_distance=dominant_peak_max_distance,
                    )
                    landmarks_df.insert(0, "Sample", sample_name)
                    if is_drift_df is not None and not is_drift_df.empty:
                        is_drift_df.insert(0, "Sample", sample_name)
                    if is_window_df is not None and not is_window_df.empty:
                        is_window_df.insert(0, "Sample", sample_name)
                    if lipid_local_window_df is not None and not lipid_local_window_df.empty:
                        lipid_local_window_df.insert(0, "Sample", sample_name)

                    sdata["landmarks_df"] = landmarks_df
                    sdata["all_eics"] = all_eics
                    sdata["is_drift_df"] = is_drift_df
                    sdata["is_window_df"] = is_window_df
                    sdata["lipid_local_window_df"] = lipid_local_window_df
                    
                    combined_landmarks.append(landmarks_df.copy())
                    if is_drift_df is not None and not is_drift_df.empty:
                        combined_is_drift.append(is_drift_df.copy())
                        excel_outputs[f"{sample_name}_IS_drift"] = is_drift_df
                    if is_window_df is not None and not is_window_df.empty:
                        combined_is_windows.append(is_window_df.copy())
                        excel_outputs[f"{sample_name}_IS_sliding_windows"] = is_window_df
                    if lipid_local_window_df is not None and not lipid_local_window_df.empty:
                        combined_lipid_local_windows.append(lipid_local_window_df.copy())
                        excel_outputs[f"{sample_name}_local_IS"] = lipid_local_window_df
                    excel_outputs[f"{sample_name}_landmarks"] = landmarks_df

                    fit_obj, fit_err = fit_alignment_function(landmarks_df)
                    if fit_obj is None:
                        sdata["fit_err"] = fit_err
                        summary_row = {
                            "Sample": sample_name, "MatchedLandmarks": int(landmarks_df["ObservedRT"].notna().sum()),
                            "MedianAbsRawShiftMin": np.nan, "RMSEAfterAlignmentMin": np.nan, 
                            "IS_AvgShiftMin": avg_is_shift, "Status": fit_err,
                        }
                        all_summary.append(summary_row)
                    else:
                        sdata["landmarks_eval"] = fit_obj["landmarks_eval"]
                        sdata["obs_x"] = fit_obj["obs_x"]
                        sdata["ref_y"] = fit_obj["ref_y"]
                        mapper = fit_obj["mapper"]

                        realigned_exp = apply_alignment_to_experiment(exp, mapper)
                        ms1_after = experiment_to_ms1_dataframe(realigned_exp)
                        sdata["ms1_after"] = ms1_after
                        
                        qc_summary = make_qc_summary(ms1_before, ms1_after, sdata["landmarks_eval"])
                        sdata["qc_summary"] = qc_summary

                        rmse = float(np.sqrt(np.mean(sdata["landmarks_eval"]["ResidualAfterAlignmentMin"] ** 2)))
                        med_shift = float(np.median(np.abs(sdata["landmarks_eval"]["RawShiftMin"])))
                        summary_row = {
                            "Sample": sample_name, "MatchedLandmarks": int(len(sdata["landmarks_eval"])),
                            "MedianAbsRawShiftMin": med_shift, "RMSEAfterAlignmentMin": rmse, 
                            "IS_AvgShiftMin": avg_is_shift, "Status": "ok",
                        }
                        all_summary.append(summary_row)

                        excel_outputs[f"{sample_name}_ms1_before"] = ms1_before
                        excel_outputs[f"{sample_name}_landmarks_eval"] = sdata["landmarks_eval"]
                        excel_outputs[f"{sample_name}_ms1_after"] = ms1_after
                        excel_outputs[f"{sample_name}_qc_summary"] = qc_summary

                        realigned_bytes = save_experiment_to_bytes(realigned_exp)
                        zf.writestr(f"{sample_name}/{sample_name}.realigned.mzML", realigned_bytes)

                except Exception as e:
                    sdata["error"] = str(e)
                    all_summary.append({
                        "Sample": sample_name, "MatchedLandmarks": 0, "MedianAbsRawShiftMin": np.nan,
                        "RMSEAfterAlignmentMin": np.nan, "IS_AvgShiftMin": 0.0, "Status": f"failed: {e}",
                    })
                finally:
                    if 'tmp_path' in locals() and tmp_path is not None:
                        Path(tmp_path).unlink(missing_ok=True)

                st.session_state.sample_data[sample_name] = sdata
                progress.progress(i / len(mzml_files))

            st.session_state.summary_df = pd.DataFrame(all_summary)
            excel_outputs["summary"] = st.session_state.summary_df

            if combined_is_drift:
                st.session_state.combined_is_drift_df = pd.concat(combined_is_drift, ignore_index=True)
                excel_outputs["combined_IS_drift"] = st.session_state.combined_is_drift_df
            else:
                st.session_state.combined_is_drift_df = None

            if combined_is_windows:
                st.session_state.combined_is_window_df = pd.concat(combined_is_windows, ignore_index=True)
                excel_outputs["combined_IS_sliding_windows"] = st.session_state.combined_is_window_df
            else:
                st.session_state.combined_is_window_df = None

            if combined_lipid_local_windows:
                st.session_state.combined_lipid_local_window_df = pd.concat(combined_lipid_local_windows, ignore_index=True)
                excel_outputs["combined_lipid_sliding_window_IS"] = st.session_state.combined_lipid_local_window_df
            else:
                st.session_state.combined_lipid_local_window_df = None
            
            if combined_landmarks:
                combined_df = pd.concat(combined_landmarks, ignore_index=True)
                excel_outputs["combined_landmarks"] = combined_df

                base_features = combined_df[["FeatureID", "Type", "TargetMz", "ReferenceRT"]].drop_duplicates().reset_index(drop=True)
                
                intensity_cols, obs_rt_cols, expected_rt_cols, delta_rt_cols, status_cols = [], [], [], [], []
                merged_df = base_features.copy()

                for sample_name, sd in st.session_state.sample_data.items():
                    if sd["landmarks_df"] is not None:
                        sdf = sd["landmarks_df"].copy()
                        sdf[f"ΔRT {sample_name}"] = sdf["ReferenceRT"] - sdf["ObservedRT"]
                        
                        int_col = sample_name
                        rt_col = f"Observed RT {sample_name}"
                        exp_col = f"Expected RT {sample_name}"
                        delta_col = f"ΔRT {sample_name}"
                        stat_col = f"Status {sample_name}"
                        
                        intensity_cols.append(int_col)
                        obs_rt_cols.append(rt_col)
                        expected_rt_cols.append(exp_col)
                        delta_rt_cols.append(delta_col)
                        status_cols.append(stat_col)
                        
                        sdf = sdf.rename(columns={
                            "PeakIntensity": int_col,
                            "ObservedRT": rt_col,
                            "ExpectedRT": exp_col,
                            "Status": stat_col
                        })
                        
                        cols_to_merge = ["FeatureID", int_col, rt_col, exp_col, delta_col, stat_col]
                        merged_df = pd.merge(merged_df, sdf[cols_to_merge], on="FeatureID", how="outer")
                
                final_columns = ["FeatureID", "Type"] + intensity_cols + ["TargetMz", "ReferenceRT"] + obs_rt_cols + expected_rt_cols + delta_rt_cols + status_cols
                merged_df = merged_df[final_columns]
                merged_df[intensity_cols] = merged_df[intensity_cols].fillna(0) 
                
                if not merged_df.empty:
                    st.session_state.merged_intensity_df = merged_df
                    excel_outputs["merged_intensities"] = merged_df

            zf.writestr("summary.tsv", st.session_state.summary_df.to_csv(sep="\t", index=False))
            
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine="xlsxwriter") as writer:
            for sheet_name, df in excel_outputs.items():
                df.to_excel(writer, sheet_name=sheet_name[:31], index=False)
        
        st.session_state.zip_bytes = zip_buffer.getvalue()
        st.session_state.excel_bytes = excel_buffer.getvalue()
        st.session_state.tsv_bytes = st.session_state.summary_df.to_csv(sep="\t", index=False).encode("utf-8")
        st.session_state.run_complete = True

    if st.session_state.run_complete:
        col_dl1, col_dl2, col_dl3 = st.columns(3)
        with col_dl1:
            st.download_button("Download Zip Archive", data=st.session_state.zip_bytes, file_name="lipidomics_rt_realign_outputs.zip", use_container_width=True)
        with col_dl2:
            st.download_button("Download Excel Tables", data=st.session_state.excel_bytes, file_name="lipidomics_rt_realign_tables.xlsx", use_container_width=True)
        with col_dl3:
            st.download_button("Download Summary TSV", data=st.session_state.tsv_bytes, file_name="lipidomics_rt_realign_summary.tsv", use_container_width=True)

        st.subheader("Combined Summary")
        st.dataframe(st.session_state.summary_df, use_container_width=True)

        if st.session_state.combined_is_drift_df is not None:
            st.subheader("Combined IS drift audit")
            st.caption("Shows which IS were used to calculate global drift direction and final IS alignment.")
            st.dataframe(st.session_state.combined_is_drift_df, use_container_width=True)

        if st.session_state.combined_is_window_df is not None:
            st.subheader("Combined sliding RT drift windows")
            st.caption("Shows fixed/sliding RT windows and the IS landmarks used to calculate regional drift.")
            st.dataframe(st.session_state.combined_is_window_df, use_container_width=True)

        if st.session_state.combined_lipid_local_window_df is not None:
            st.subheader("Combined lipid sliding-window IS drift audit")
            st.caption("For each lipid, shows the selected fixed/sliding RT window and IS used for local expected RT prediction.")
            st.dataframe(st.session_state.combined_lipid_local_window_df, use_container_width=True)

        if st.session_state.merged_intensity_df is not None:
            st.subheader("Cross-Sample Feature Matrix")
            st.dataframe(st.session_state.merged_intensity_df, use_container_width=True)

        sample_names = list(st.session_state.sample_data.keys())
        selected_sample = st.selectbox("Select a sample to view its detailed QC plots:", options=sample_names)
        sdata = st.session_state.sample_data[selected_sample]

        if not sdata["error"]:
            if sdata["ms1_before"] is not None:
                st.markdown("### Step 1: Raw file QC")
                fig1 = plot_tic_bpc(sdata["ms1_before"], f"{selected_sample} before alignment")
                st.pyplot(fig1)
                plt.close(fig1)

                fig2 = plot_ms1_peak_density(sdata["ms1_before"], f"{selected_sample} before alignment")
                st.pyplot(fig2)
                plt.close(fig2)

            if sdata["landmarks_df"] is not None:
                st.markdown("### Step 2: Landmark detection and EIC review")
                fig3 = plot_landmark_match_status(sdata["landmarks_df"], selected_sample)
                st.pyplot(fig3)
                plt.close(fig3)

                if show_tables:
                    st.dataframe(sdata["landmarks_df"], use_container_width=True)

                    if sdata.get("is_drift_df") is not None and not sdata["is_drift_df"].empty:
                        st.markdown("#### IS drift audit for this sample")
                        drift_df = sdata["is_drift_df"]
                        used_n = int(drift_df["UsedForDriftModel"].sum()) if "UsedForDriftModel" in drift_df.columns else 0
                        total_n = len(drift_df)
                        direction = drift_df["FinalDriftDirection"].dropna().iloc[0] if "FinalDriftDirection" in drift_df.columns and not drift_df["FinalDriftDirection"].dropna().empty else "unknown"
                        median_delta = drift_df["MedianFinalDelta_ObservedMinusReference"].dropna().iloc[0] if "MedianFinalDelta_ObservedMinusReference" in drift_df.columns and not drift_df["MedianFinalDelta_ObservedMinusReference"].dropna().empty else np.nan
                        st.info(f"Global IS drift direction: {direction}; median observed-reference delta: {median_delta:.4f} min; IS used: {used_n}/{total_n}")
                        st.dataframe(drift_df, use_container_width=True)

                    if sdata.get("is_window_df") is not None and not sdata["is_window_df"].empty:
                        st.markdown("#### Sliding RT drift windows")
                        st.caption("These fixed/sliding RT windows are used for local drift. Example with size=3 and step=1: 0-3, 1-4, 2-5 min.")
                        st.dataframe(sdata["is_window_df"], use_container_width=True)

                    if sdata.get("lipid_local_window_df") is not None and not sdata["lipid_local_window_df"].empty:
                        st.markdown("#### Lipid sliding-window IS drift audit")
                        st.caption("Shows which RT window and IS landmarks were used for each lipid expected RT prediction.")
                        st.dataframe(sdata["lipid_local_window_df"], use_container_width=True)

                # Separate IS and lipid chromatogram review controls.
                if sdata["all_eics"]:
                    st.markdown("#### Interactive Chromatograms")
                    st.caption("Internal standards and endogenous lipids are separated so users can review drift anchors and lipid peaks independently.")

                    lm_df = sdata["landmarks_df"].copy()
                    lm_df["TypeClean"] = lm_df["Type"].astype(str).str.strip().str.upper()

                    is_feature_ids = lm_df[lm_df["TypeClean"] == "IS"]["FeatureID"].astype(str).tolist()
                    lipid_feature_ids = lm_df[lm_df["TypeClean"] != "IS"]["FeatureID"].astype(str).tolist()

                    col_is, col_lipid = st.columns(2)
                    with col_is:
                        selected_is_features = st.multiselect(
                            "Choose internal standards (IS):",
                            options=is_feature_ids,
                            default=is_feature_ids[:1],
                            key=f"selected_is_chroms_{selected_sample}",
                        )
                    with col_lipid:
                        selected_lipid_features = st.multiselect(
                            "Choose endogenous lipids:",
                            options=lipid_feature_ids,
                            default=lipid_feature_ids[:1],
                            key=f"selected_lipid_chroms_{selected_sample}",
                        )

                    if selected_is_features:
                        st.markdown("##### Internal standard chromatograms")
                        for feat in selected_is_features:
                            if feat in sdata["all_eics"]:
                                fig = plot_interactive_eic(sdata["all_eics"][feat], feat, selected_sample, landmarks_df=sdata["landmarks_df"])
                                st.plotly_chart(fig, use_container_width=True)
                            else:
                                st.warning(f"No EIC found for selected IS: {feat}")

                    if selected_lipid_features:
                        st.markdown("##### Endogenous lipid chromatograms")
                        for feat in selected_lipid_features:
                            if feat in sdata["all_eics"]:
                                fig = plot_interactive_eic(sdata["all_eics"][feat], feat, selected_sample, landmarks_df=sdata["landmarks_df"])
                                st.plotly_chart(fig, use_container_width=True)
                            else:
                                st.warning(f"No EIC found for selected lipid: {feat}")

            if sdata["landmarks_eval"] is not None:
                st.markdown("### Step 3: Fit alignment model")
                fig4 = plot_alignment_curve(sdata["landmarks_eval"], sdata["obs_x"], sdata["ref_y"], selected_sample)
                st.pyplot(fig4)
                plt.close(fig4)

                fig5 = plot_shift_vs_rt(sdata["landmarks_eval"], selected_sample)
                st.pyplot(fig5)
                plt.close(fig5)

                fig6 = plot_residuals(sdata["landmarks_eval"], selected_sample)
                st.pyplot(fig6)
                plt.close(fig6)

            if sdata["ms1_after"] is not None:
                st.markdown("### Step 4: Post-alignment verification")
                fig7 = plot_tic_bpc(sdata["ms1_after"], f"{selected_sample} after alignment")
                st.pyplot(fig7)
                plt.close(fig7)

                fig8 = plot_rt_before_after(sdata["ms1_before"], sdata["ms1_after"], selected_sample)
                st.pyplot(fig8)
                plt.close(fig8)

            st.markdown("### Step 5: Advanced Cohort & Class Diagnostics")
            fig_bubble = plot_interactive_bubble_qc(sdata["landmarks_df"], selected_sample)
            if fig_bubble:
                st.plotly_chart(fig_bubble, use_container_width=True)

            fig_box = plot_lipid_class_drift(sdata["landmarks_df"], selected_sample)
            if fig_box:
                st.plotly_chart(fig_box, use_container_width=True)

            if st.session_state.merged_intensity_df is not None:
                st.markdown("---")
                st.markdown("### Step 6: Global Batch Performance Monitor")
                fig_heat = plot_cohort_alignment_heatmap(st.session_state.merged_intensity_df)
                if fig_heat:
                    st.plotly_chart(fig_heat, use_container_width=True)

if __name__ == "__main__":
    main()