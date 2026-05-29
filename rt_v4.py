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


def find_peak_near_reference(
    eic: pd.DataFrame,
    ref_rt: float,
    rt_window: float,
    min_intensity: float,
    force_negative_delta: bool = False,
    hard_min_rt: float | None = None,
    hard_max_rt: float | None = None,
) -> dict:
    """Pick a real chromatographic apex near the expected RT.

    Important change from v3:
    - Do NOT simply take the highest weighted time-point. That can select the wrong
      peak when a very large neighboring peak occurs just after the reference RT.
    - First detect local maxima, then score candidate apices by intensity and RT
      distance. Optional hard_min_rt/hard_max_rt prevents picking peaks on the
      wrong side of the reference when the whole run is shifted earlier/later.
    """
    lo = ref_rt - rt_window
    hi = ref_rt + (0.05 if force_negative_delta else rt_window)

    if hard_min_rt is not None:
        lo = max(lo, hard_min_rt)
    if hard_max_rt is not None:
        hi = min(hi, hard_max_rt)

    local = eic[(eic["rt_min"] >= lo) & (eic["rt_min"] <= hi)].copy()

    if local.empty:
        return {"observed_rt": np.nan, "peak_intensity": 0.0, "status": "no_points_in_window"}

    y = local["intensity_smooth"].to_numpy(dtype=float)
    if len(y) >= 3 and np.nanmax(y) > 0:
        # Candidate true apices only.  This avoids selecting shoulders/tails.
        min_height = max(float(min_intensity), float(np.nanmax(y)) * 0.01)
        peak_pos, props = find_peaks(y, height=min_height, distance=2)
    else:
        peak_pos = np.array([], dtype=int)

    if len(peak_pos) == 0:
        # Fallback for very narrow peaks represented by one/two scans.
        candidate = local.copy()
    else:
        candidate = local.iloc[peak_pos].copy()

    sigma = max(rt_window / 3.0, 0.03)
    dt = candidate["rt_min"] - ref_rt
    rt_weight = np.exp(-0.5 * (dt / sigma) ** 2)

    # Intensity remains important, but RT proximity now matters strongly.
    # log1p prevents a huge wrong-side peak from overwhelming the score.
    candidate["weighted_score"] = np.log1p(candidate["intensity_smooth"].clip(lower=0)) * rt_weight

    idx = candidate["weighted_score"].idxmax()
    peak = candidate.loc[idx]

    if float(peak["intensity_smooth"]) < min_intensity:
        return {"observed_rt": np.nan, "peak_intensity": float(peak["intensity"]), "status": "below_intensity_threshold"}

    return {"observed_rt": float(peak["rt_min"]), "peak_intensity": float(peak["intensity"]), "status": "matched"}


def build_landmark_table(
    exp: oms.MSExperiment, 
    reference_tbl: pd.DataFrame, 
    ppm: float, 
    is_rt_window: float, 
    endo_rt_window: float, 
    min_intensity: float
):
    rows = []
    all_eics = {}
    
    is_mask = reference_tbl["Type"].str.strip().str.upper() == "IS"
    is_refs = reference_tbl[is_mask].copy().sort_values("ReferenceRT").reset_index(drop=True)
    endo_refs = reference_tbl[~is_mask].copy().sort_values("ReferenceRT").reset_index(drop=True)
    
    # --- STEP 1: Unbiased Broad Search for IS to capture the true drift curve ---
    is_xs = [] # Observed RTs
    is_ys = [] # Reference RTs
    is_interim_results = []

    for _, row in is_refs.iterrows():
        feature_id = str(row["FeatureID"])
        target_mz = float(row["TargetMz"])
        ref_rt = float(row["ReferenceRT"])
        charge_sign = int(row.get("ChargeSign", 1))
        
        eic = extract_eic_from_experiment(exp, target_mz, ppm, charge_sign)
        all_eics[feature_id] = {"eic": eic, "target_mz": target_mz, "ref_rt": ref_rt}
        
        # Wide search window, completely untruncated to catch massive late shifts
        peak = find_peak_near_reference(eic, ref_rt, is_rt_window, min_intensity, force_negative_delta=False)
        
        if peak["status"] == "matched":
            is_xs.append(peak["observed_rt"])
            is_ys.append(ref_rt)
            
        is_interim_results.append({
            "FeatureID": feature_id,
            "TargetMz": target_mz,
            "ReferenceRT": ref_rt,
            "FirstPassObservedRT": peak["observed_rt"],
            "FirstPassPeakIntensity": peak["peak_intensity"],
            "FirstPassStatus": peak["status"],
            "ObservedRT": peak["observed_rt"],
            "PeakIntensity": peak["peak_intensity"],
            "Status": peak["status"],
            "IS_SearchWindowMin": is_rt_window,
            "RepickApplied": False,
            "HardMinRT": np.nan,
            "HardMaxRT": np.nan,
        })

    # --- STEP 2: Estimate run-level drift direction from the first-pass IS picks ---
    # Some deuterated IS can have a very large neighboring/isobaric peak just after the
    # reference RT. In that case a first-pass broad search can still pick the wrong
    # later peak. We use the median IS trend, then re-pick IS landmarks with the same
    # side-of-reference guard used for endogenous lipids. This specifically protects
    # cases like Lyso PG-d5 where the correct peak is the earlier apex.
    median_observed_minus_reference = float(np.median(np.array(is_xs) - np.array(is_ys))) if len(is_xs) else 0.0

    if abs(median_observed_minus_reference) > 0.05:
        repicked_results = []
        repick_xs = []
        repick_ys = []
        for r in is_interim_results:
            feature_id = r["FeatureID"]
            eic = all_eics[feature_id]["eic"]
            ref_rt = float(r["ReferenceRT"])
            hard_max_rt = ref_rt + 0.05 if median_observed_minus_reference < -0.05 else None
            hard_min_rt = ref_rt - 0.05 if median_observed_minus_reference > 0.05 else None
            peak = find_peak_near_reference(
                eic, ref_rt, is_rt_window, min_intensity,
                force_negative_delta=False,
                hard_min_rt=hard_min_rt,
                hard_max_rt=hard_max_rt,
            )
            rr = dict(r)
            rr["ObservedRT"] = peak["observed_rt"]
            rr["PeakIntensity"] = peak["peak_intensity"]
            rr["Status"] = peak["status"]
            rr["RepickApplied"] = True
            rr["HardMinRT"] = np.nan if hard_min_rt is None else hard_min_rt
            rr["HardMaxRT"] = np.nan if hard_max_rt is None else hard_max_rt
            repicked_results.append(rr)
            if peak["status"] == "matched":
                repick_xs.append(peak["observed_rt"])
                repick_ys.append(ref_rt)
        is_interim_results = repicked_results
        if len(repick_xs) >= 1:
            is_xs, is_ys = repick_xs, repick_ys
            median_observed_minus_reference = float(np.median(np.array(is_xs) - np.array(is_ys)))

    # --- STEP 3: Build an explicit IS drift audit table ---
    first_pass_deltas = [r["FirstPassObservedRT"] - r["ReferenceRT"] for r in is_interim_results if pd.notna(r["FirstPassObservedRT"])]
    final_deltas = [r["ObservedRT"] - r["ReferenceRT"] for r in is_interim_results if pd.notna(r["ObservedRT"])]
    median_first_pass_delta = float(np.median(first_pass_deltas)) if first_pass_deltas else 0.0
    median_final_delta = float(np.median(final_deltas)) if final_deltas else 0.0

    if median_final_delta < -0.05:
        drift_direction = "earlier"
    elif median_final_delta > 0.05:
        drift_direction = "later"
    else:
        drift_direction = "minimal"

    is_drift_rows = []
    for r in is_interim_results:
        first_obs = r["FirstPassObservedRT"]
        final_obs = r["ObservedRT"]
        is_drift_rows.append({
            "FeatureID": r["FeatureID"],
            "TargetMz": r["TargetMz"],
            "ReferenceRT": r["ReferenceRT"],
            "FirstPassObservedRT": first_obs,
            "FirstPassDelta_ObservedMinusReference": first_obs - r["ReferenceRT"] if pd.notna(first_obs) else np.nan,
            "FirstPassPeakIntensity": r["FirstPassPeakIntensity"],
            "FirstPassStatus": r["FirstPassStatus"],
            "FinalObservedRT": final_obs,
            "FinalDelta_ObservedMinusReference": final_obs - r["ReferenceRT"] if pd.notna(final_obs) else np.nan,
            "FinalPeakIntensity": r["PeakIntensity"],
            "FinalStatus": r["Status"],
            "UsedForDriftModel": bool(r["Status"] == "matched" and pd.notna(final_obs)),
            "IS_SearchWindowMin": r["IS_SearchWindowMin"],
            "RepickApplied": r["RepickApplied"],
            "HardMinRT": r["HardMinRT"],
            "HardMaxRT": r["HardMaxRT"],
            "MedianFirstPassDelta_ObservedMinusReference": median_first_pass_delta,
            "MedianFinalDelta_ObservedMinusReference": median_final_delta,
            "FinalDriftDirection": drift_direction,
        })
    is_drift_df = pd.DataFrame(is_drift_rows)

    # --- STEP 4: Fit the drift predictor curve after IS re-picking ---
    # We map: Expected_Observed_RT = f(Reference_RT)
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

    # --- STEP 5: Finalize IS Records with Predicted Trajectories ---
    for r in is_interim_results:
        expected_rt = predict_observed_rt(r["ReferenceRT"])
        rows.append({
            "FeatureID": r["FeatureID"], "Type": "IS", "TargetMz": r["TargetMz"],
            "ReferenceRT": r["ReferenceRT"], "ObservedRT": r["ObservedRT"],
            "PeakIntensity": r["PeakIntensity"], "Status": r["Status"], "ExpectedRT": expected_rt
        })

    # --- STEP 6: Process Endogenous Lipids using the Predictive Curve ---
    for _, row in endo_refs.iterrows():
        feature_id = str(row["FeatureID"])
        target_mz = float(row["TargetMz"])
        ref_rt = float(row["ReferenceRT"])
        charge_sign = int(row.get("ChargeSign", 1))
        
        # Dynamically predict exactly where this specific peak should be based on the IS trend
        expected_rt = predict_observed_rt(ref_rt)
        
        eic = extract_eic_from_experiment(exp, target_mz, ppm, charge_sign)
        all_eics[feature_id] = {"eic": eic, "target_mz": target_mz, "ref_rt": ref_rt}
        
        # Center the search directly on the predicted RT. 
        # Even if the shift is massive, expected_rt will be right on target.
        # Constrain the candidate peak to the expected side of the original reference RT.
        # The 0.05 min allowance accounts for scan spacing / tiny RT jitter.
        hard_max_rt = ref_rt + 0.05 if median_observed_minus_reference < -0.05 else None
        hard_min_rt = ref_rt - 0.05 if median_observed_minus_reference > 0.05 else None
        peak = find_peak_near_reference(
            eic, expected_rt, endo_rt_window, min_intensity,
            force_negative_delta=False,
            hard_min_rt=hard_min_rt,
            hard_max_rt=hard_max_rt,
        )
        
        rows.append({
            "FeatureID": feature_id, "Type": "Lipid", "TargetMz": target_mz,
            "ReferenceRT": ref_rt, "ObservedRT": peak["observed_rt"], "PeakIntensity": peak["peak_intensity"],
            "Status": peak["status"], "ExpectedRT": expected_rt
        })
        
    df = pd.DataFrame(rows)
    
    # Safe global summary metric calculation
    valid_deltas = df["ReferenceRT"] - df["ObservedRT"]
    avg_global_shift = float(valid_deltas.median()) if not valid_deltas.dropna().empty else 0.0
    
    return df, all_eics, avg_global_shift, is_drift_df   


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

    fig.update_layout(
        title=f"{sample_name}: {feature_id} | m/z {target_mz:.4f}",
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
        is_rt_window = st.number_input("IS search window (min)", min_value=1.0, max_value=10.0, value=3.0, step=0.5)
    with col3:
        endo_rt_window = st.number_input("Endogenous search window (min)", min_value=0.05, max_value=5.0, value=1.0, step=0.05)
    with col4:
        min_intensity = st.number_input("Minimum smoothed peak intensity", min_value=0.0, value=1000.0, step=100.0)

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
                    "is_drift_df": None,
                    "landmarks_eval": None, "obs_x": None, "ref_y": None, 
                    "ms1_after": None, "qc_summary": None, "fit_err": None, "error": None
                }

                try:
                    exp, tmp_path = load_mzml_experiment(mzml_up.getvalue())
                    ms1_before = experiment_to_ms1_dataframe(exp)
                    sdata["ms1_before"] = ms1_before
                    
                    if ms1_before.empty:
                        raise ValueError("No MS1 spectra detected in the input mzML.")

                    landmarks_df, all_eics, avg_is_shift, is_drift_df = build_landmark_table(
                        exp, reference_tbl, ppm, is_rt_window, endo_rt_window, min_intensity
                    )
                    landmarks_df.insert(0, "Sample", sample_name)
                    is_drift_df.insert(0, "Sample", sample_name)
                    sdata["landmarks_df"] = landmarks_df
                    sdata["is_drift_df"] = is_drift_df
                    sdata["all_eics"] = all_eics
                    
                    combined_landmarks.append(landmarks_df.copy())
                    combined_is_drift.append(is_drift_df.copy())
                    excel_outputs[f"{sample_name}_landmarks"] = landmarks_df
                    excel_outputs[f"{sample_name}_IS_drift"] = is_drift_df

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

            if combined_is_drift:
                excel_outputs["combined_IS_drift"] = pd.concat(combined_is_drift, ignore_index=True)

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
                    st.markdown("#### IS drift calculation used for direction-aware peak picking")
                    drift_direction = sdata["is_drift_df"]["FinalDriftDirection"].iloc[0]
                    median_delta = sdata["is_drift_df"]["MedianFinalDelta_ObservedMinusReference"].iloc[0]
                    n_used = int(sdata["is_drift_df"]["UsedForDriftModel"].sum())
                    st.info(
                        f"IS drift direction: {drift_direction}; "
                        f"median observed-reference delta: {median_delta:.3f} min; "
                        f"IS used for drift model: {n_used}/{len(sdata['is_drift_df'])}."
                    )
                    if show_tables:
                        st.dataframe(sdata["is_drift_df"], use_container_width=True)

                # Locate this block inside main() around line 621:
                if sdata["all_eics"]:
                    st.markdown("#### Interactive Chromatograms")
                    all_feature_ids = sdata["landmarks_df"]["FeatureID"].tolist()
                    selected_features = st.multiselect("Choose lipids:", options=all_feature_ids, default=all_feature_ids[:1])
                    for feat in selected_features:
                        # Pass sdata["landmarks_df"] right here to enable the arrow tracing
                        fig = plot_interactive_eic(sdata["all_eics"][feat], feat, selected_sample, landmarks_df=sdata["landmarks_df"])
                        st.plotly_chart(fig, use_container_width=True)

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