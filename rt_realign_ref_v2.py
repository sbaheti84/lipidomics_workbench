import io
import tempfile
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy.signal import savgol_filter

import pyopenms as oms

# ============================================================
# Core helpers
# ============================================================

def ppm_window(target_mz: float, ppm: float) -> tuple[float, float]:
    delta = target_mz * ppm / 1_000_000.0
    return target_mz - delta, target_mz + delta


def smooth_signal(y: np.ndarray, window: int = 5, polyorder: int = 3) -> np.ndarray:
    # If there are very few points, don't smooth at all to preserve the true max
    if len(y) < 5:
        return y
    
    # Optional: Force the window to be smaller if the array is short
    # window = min(window, len(y) // 3) 
    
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
    type_col = None # NEW: Detect the Compound column

    for c in ["calcmz", "mz", "mass", "precursormz", "targetmz"]:
        if c in cols: mz_col = cols[c]; break

    for c in ["basert", "rt", "retentiontime", "reference_rt", "refrt"]:
        if c in cols: rt_col = cols[c]; break

    # Removed "compound" from this list so it doesn't accidentally get used as the ID
    for c in ["lipidid", "name", "analyte", "lipid", "species"]:
        if c in cols: id_col = cols[c]; break
        
    for c in ["charge", "z", "polarity"]:
        if c in cols: charge_col = cols[c]; break
        
    # NEW: Find the Compound column
    for c in ["compound", "type", "class", "is_or_lipid"]:
        if c in cols: type_col = cols[c]; break

    if mz_col is None or rt_col is None:
        raise ValueError(
            "Could not detect the required reference columns. Need one m/z column (for example CalcMz) and one RT column (for example BaseRt)."
        )

    out = ref_df.copy()
    if id_col is None:
        out["FeatureID"] = [f"feature_{i+1}" for i in range(len(out))]
        id_col = "FeatureID"
        
    if type_col is None:
        out["Type"] = "Unknown"
        type_col = "Type"

    # Evaluate the charge column for a minus sign
    if charge_col is None:
        out["ChargeSign"] = 1 # Default to positive if no column is found
    else:
        out["ChargeSign"] = out[charge_col].astype(str).apply(lambda x: -1 if "-" in x else 1)

    # NEW: Bring the type_col into our clean dataframe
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
        rows.append(
            {
                "scan_index": i,
                "rt_sec": float(spec.getRT()),
                "rt_min": float(spec.getRT()) / 60.0,
                "n_peaks": int(len(mz_arr)),
                "tic": tic,
                "base_peak_intensity": base_peak_int,
            }
        )
    return pd.DataFrame(rows)


def extract_eic_from_experiment(exp: oms.MSExperiment, target_mz: float, ppm: float, expected_charge_sign: int) -> pd.DataFrame:
    mz_lo, mz_hi = ppm_window(target_mz, ppm)
    
    # Map our +/- 1 to pyopenms Polarity Enums
    expected_pol = oms.IonSource.Polarity.NEGATIVE if expected_charge_sign == -1 else oms.IonSource.Polarity.POSITIVE
    
    rts = []
    ints = []

    for spec in exp.getSpectra():
        if spec.getMSLevel() != 1:
            continue
            
        # Strictly enforce polarity matching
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


def find_peak_near_reference(eic: pd.DataFrame, ref_rt: float, rt_window: float, min_intensity: float) -> dict:
    local = eic[(eic["rt_min"] >= ref_rt - rt_window) & (eic["rt_min"] <= ref_rt + rt_window)].copy()
    if local.empty:
        return {
            "observed_rt": np.nan,
            "peak_intensity": 0.0,
            "status": "no_points_in_window",
        }

    # 1. Use the smoothed line to find the correct RT index
    idx = local["intensity_smooth"].idxmax()
    peak = local.loc[idx]
    
    # 2. Check threshold against the smoothed line to avoid noise
    if float(peak["intensity_smooth"]) < min_intensity:
        return {
            "observed_rt": np.nan,
            "peak_intensity": float(peak["intensity"]), # Still report raw if possible
            "status": "below_intensity_threshold",
        }

    return {
        "observed_rt": float(peak["rt_min"]),
        # 3. CRITICAL FIX: Report the RAW intensity for your final data matrix
        "peak_intensity": float(peak["intensity"]), 
        "status": "matched",
    }


def classify_lipid_type(feature_id: str) -> str:
    # Convert to lowercase and remove any leading/trailing whitespace
    fid = feature_id.strip().lower()
    
    # Accept 'IS', 'is', 'Is', etc.
    if fid == "is":
        return "IS"
        
    # Accept 'LIPID', 'lipid', 'Lipids', etc.
    elif fid in ["lipid", "lipids"]:
        return "Lipid"
        
    # Fallback for anything that isn't strictly 'lipid' or 'IS'
    else:
        return "Unknown"


def build_landmark_table(exp: oms.MSExperiment, reference_tbl: pd.DataFrame, ppm: float, rt_window: float, min_intensity: float):
    rows = []
    all_eics = {}

    for _, row in reference_tbl.iterrows():
        feature_id = str(row["FeatureID"])
        target_mz = float(row["TargetMz"])
        ref_rt = float(row["ReferenceRT"])
        charge_sign = int(row.get("ChargeSign", 1))
        lipid_type = str(row.get("Type", "Unknown")) # NEW: Grab the type directly from the file
        
        eic = extract_eic_from_experiment(exp, target_mz, ppm, charge_sign)
        peak = find_peak_near_reference(eic, ref_rt, rt_window, min_intensity)

        all_eics[feature_id] = {"eic": eic, "target_mz": target_mz, "ref_rt": ref_rt}

        rows.append(
            {
                "FeatureID": feature_id,
                "Type": lipid_type, # NEW: Use the extracted type
                "TargetMz": target_mz,
                "ReferenceRT": ref_rt,
                "ObservedRT": peak["observed_rt"],
                "PeakIntensity": peak["peak_intensity"],
                "Status": peak["status"],
            }
        )

    df = pd.DataFrame(rows)
    return df, all_eics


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

    return {
        "mapper": mapper,
        "landmarks_eval": valid,
        "obs_x": x,
        "ref_y": y,
    }, None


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
        rows.extend(
            [
                {"Metric": "Matched landmarks", "Value": len(landmarks_eval)},
                {"Metric": "Median absolute raw shift (min)", "Value": float(np.median(np.abs(landmarks_eval["RawShiftMin"])))},
                {"Metric": "RMSE after alignment (min)", "Value": float(np.sqrt(np.mean(landmarks_eval["ResidualAfterAlignmentMin"] ** 2)))},
            ]
        )

    return pd.DataFrame(rows)


# ============================================================
# Plotting helpers
# ============================================================

def plot_reference_distribution(reference_tbl: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(reference_tbl["ReferenceRT"], reference_tbl["TargetMz"], s=20)
    ax.set_xlabel("Reference RT (min)")
    ax.set_ylabel("Target m/z")
    ax.set_title("Reference landmarks across RT and m/z")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_tic_bpc(ms1_df: pd.DataFrame, title_prefix: str):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(ms1_df["rt_min"], ms1_df["tic"], label="TIC")
    ax.plot(ms1_df["rt_min"], ms1_df["base_peak_intensity"], label="Base Peak")
    ax.set_xlabel("RT (min)")
    ax.set_ylabel("Intensity")
    ax.set_title(f"{title_prefix}: TIC and Base Peak")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_ms1_peak_density(ms1_df: pd.DataFrame, title_prefix: str):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(ms1_df["rt_min"], ms1_df["n_peaks"])
    ax.set_xlabel("RT (min)")
    ax.set_ylabel("Number of peaks per MS1 scan")
    ax.set_title(f"{title_prefix}: MS1 Peak Density")
    ax.grid(True, alpha=0.3)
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
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_shift_vs_rt(landmarks_eval: pd.DataFrame, sample_name: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(landmarks_eval["ReferenceRT"], landmarks_eval["RawShiftMin"], s=25)
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_xlabel("Reference RT (min)")
    ax.set_ylabel("Reference - Observed (min)")
    ax.set_title(f"{sample_name}: Raw RT Shift")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_residuals(landmarks_eval: pd.DataFrame, sample_name: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(landmarks_eval["ReferenceRT"], landmarks_eval["ResidualAfterAlignmentMin"], s=25)
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_xlabel("Reference RT (min)")
    ax.set_ylabel("Residual after alignment (min)")
    ax.set_title(f"{sample_name}: Residual Error After Alignment")
    ax.grid(True, alpha=0.3)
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
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_interactive_eic(payload: dict, feature_id: str, sample_name: str):
    eic = payload["eic"]
    target_mz = payload["target_mz"]
    ref_rt = payload["ref_rt"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=eic["rt_min"], y=eic["intensity"], 
        mode='lines', name='Raw EIC', 
        line=dict(color='gray', width=1), opacity=0.6
    ))
    fig.add_trace(go.Scatter(
        x=eic["rt_min"], y=eic["intensity_smooth"], 
        mode='lines', name='Smoothed EIC', 
        line=dict(color='blue', width=2)
    ))
    fig.add_vline(x=ref_rt, line_dash="dash", line_color="red", annotation_text="Reference RT", annotation_position="top right")

    fig.update_layout(
        title=f"{sample_name}: {feature_id} | m/z {target_mz:.4f}",
        xaxis_title="RT (min)",
        yaxis_title="Intensity",
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=40, r=40, t=40, b=40),
        height=400
    )
    return fig


# ============================================================
# Main app
# ============================================================

def main():
    st.write(
        "Upload a reference Excel file and one or more mzML files. The app detects landmark lipids from MS1, builds a sample-specific RT mapping, "
        "shows QC plots and tables at each stage, writes realigned mzML files, and exports text tables for review."
    )

    with st.expander("What this app outputs", expanded=False):
        st.markdown(
            """
            **Per sample:**
            - raw MS1 QC tables
            - TIC and base peak plots
            - landmark matching table
            - interactive EIC QC plots for custom lipid selection
            - alignment curve and residual plots
            - realigned mzML file
            - tab-delimited text tables

            **Combined outputs:**
            - summary table across all samples
            - cross-sample merged feature intensity matrix
            - Excel workbook of all tables
            - ZIP file containing realigned mzML files and text outputs
            """
        )

    # --- 1. Initialize Session State to hold processed data ---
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
    col1, col2, col3 = st.columns(3)
    with col1:
        ppm = st.number_input("m/z tolerance (ppm)", min_value=1.0, max_value=100.0, value=5.0, step=1.0)
    with col2:
        rt_window = st.number_input("Peak search window around reference RT (min)", min_value=0.05, max_value=5.0, value=2.0, step=0.05)
    with col3:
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
                    "landmarks_eval": None, "obs_x": None, "ref_y": None, 
                    "ms1_after": None, "qc_summary": None, "fit_err": None, "error": None
                }

                exp = None
                tmp_path = None
                try:
                    exp, tmp_path = load_mzml_experiment(mzml_up.getvalue())
                    ms1_before = experiment_to_ms1_dataframe(exp)
                    sdata["ms1_before"] = ms1_before
                    
                    if ms1_before.empty:
                        raise ValueError("No MS1 spectra detected in the input mzML.")

                    landmarks_df, all_eics = build_landmark_table(exp, reference_tbl, ppm, rt_window, min_intensity)
                    landmarks_df.insert(0, "Sample", sample_name)
                    sdata["landmarks_df"] = landmarks_df
                    sdata["all_eics"] = all_eics
                    
                    combined_landmarks.append(landmarks_df.copy())
                    excel_outputs[f"{sample_name}_landmarks"] = landmarks_df

                    fit_obj, fit_err = fit_alignment_function(landmarks_df)
                    if fit_obj is None:
                        sdata["fit_err"] = fit_err
                        summary_row = {
                            "Sample": sample_name, "MatchedLandmarks": int(landmarks_df["ObservedRT"].notna().sum()),
                            "MedianAbsRawShiftMin": np.nan, "RMSEAfterAlignmentMin": np.nan, "Status": fit_err,
                        }
                        all_summary.append(summary_row)
                        excel_outputs[f"{sample_name}_summary"] = pd.DataFrame([summary_row])
                        zf.writestr(f"{sample_name}/{sample_name}_summary.tsv", pd.DataFrame([summary_row]).to_csv(sep="\t", index=False))
                        zf.writestr(f"{sample_name}/{sample_name}_landmarks.tsv", landmarks_df.to_csv(sep="\t", index=False))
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
                            "MedianAbsRawShiftMin": med_shift, "RMSEAfterAlignmentMin": rmse, "Status": "ok",
                        }
                        all_summary.append(summary_row)

                        excel_outputs[f"{sample_name}_ms1_before"] = ms1_before
                        excel_outputs[f"{sample_name}_landmarks_eval"] = sdata["landmarks_eval"]
                        excel_outputs[f"{sample_name}_ms1_after"] = ms1_after
                        excel_outputs[f"{sample_name}_qc_summary"] = qc_summary

                        zf.writestr(f"{sample_name}/{sample_name}_summary.tsv", pd.DataFrame([summary_row]).to_csv(sep="\t", index=False))
                        zf.writestr(f"{sample_name}/{sample_name}_ms1_before.tsv", ms1_before.to_csv(sep="\t", index=False))
                        zf.writestr(f"{sample_name}/{sample_name}_landmarks.tsv", landmarks_df.to_csv(sep="\t", index=False))
                        zf.writestr(f"{sample_name}/{sample_name}_landmarks_eval.tsv", sdata["landmarks_eval"].to_csv(sep="\t", index=False))
                        zf.writestr(f"{sample_name}/{sample_name}_ms1_after.tsv", ms1_after.to_csv(sep="\t", index=False))
                        zf.writestr(f"{sample_name}/{sample_name}_qc_summary.tsv", qc_summary.to_csv(sep="\t", index=False))

                        realigned_bytes = save_experiment_to_bytes(realigned_exp)
                        zf.writestr(f"{sample_name}/{sample_name}.realigned.mzML", realigned_bytes)

                except Exception as e:
                    sdata["error"] = str(e)
                    fail_row = {
                        "Sample": sample_name, "MatchedLandmarks": 0, "MedianAbsRawShiftMin": np.nan,
                        "RMSEAfterAlignmentMin": np.nan, "Status": f"failed: {e}",
                    }
                    all_summary.append(fail_row)
                finally:
                    if tmp_path is not None:
                        Path(tmp_path).unlink(missing_ok=True)

                st.session_state.sample_data[sample_name] = sdata
                progress.progress(i / len(mzml_files))

            # Compile overall summaries and merged intensity matrix
            st.session_state.summary_df = pd.DataFrame(all_summary)
            excel_outputs["summary"] = st.session_state.summary_df
            
            merged_intensity_df = pd.DataFrame()
            if combined_landmarks:
                combined_df = pd.concat(combined_landmarks, ignore_index=True)
                excel_outputs["combined_landmarks"] = combined_df
                zf.writestr("combined_landmarks.tsv", combined_df.to_csv(sep="\t", index=False))

                # Build the advanced cross-sample pivot matrix
                # 1. Create a base DataFrame with constant Feature properties
                base_features = combined_df[["FeatureID", "Type", "TargetMz", "ReferenceRT"]].drop_duplicates().reset_index(drop=True)
                
                intensity_cols = []
                obs_rt_cols = []
                delta_rt_cols = []
                status_cols = []
                
                merged_df = base_features.copy()

                for sample_name, sd in st.session_state.sample_data.items():
                    if sd["landmarks_df"] is not None:
                        sdf = sd["landmarks_df"].copy()
                        
                        # Calculate ΔRT (Reference RT - Observed RT)
                        sdf[f"ΔRT {sample_name}"] = sdf["ReferenceRT"] - sdf["ObservedRT"]
                        
                        # Define sample-specific column names
                        int_col = sample_name
                        rt_col = f"Observed RT {sample_name}"
                        delta_col = f"ΔRT {sample_name}"
                        stat_col = f"Status {sample_name}"
                        
                        intensity_cols.append(int_col)
                        obs_rt_cols.append(rt_col)
                        delta_rt_cols.append(delta_col)
                        status_cols.append(stat_col)
                        
                        # Rename columns so they don't overlap during the merge
                        sdf = sdf.rename(columns={
                            "PeakIntensity": int_col,
                            "ObservedRT": rt_col,
                            "Status": stat_col
                        })
                        
                        # Merge this sample's data into the master sheet
                        cols_to_merge = ["FeatureID", int_col, rt_col, delta_col, stat_col]
                        merged_df = pd.merge(merged_df, sdf[cols_to_merge], on="FeatureID", how="outer")
                
                # Reorder the final DataFrame to match the requested layout
                final_columns = ["FeatureID", "Type"] + intensity_cols + ["TargetMz", "ReferenceRT"] + obs_rt_cols + delta_rt_cols + status_cols
                merged_df = merged_df[final_columns]
                
                # Fill missing intensity values with 0
                merged_df[intensity_cols] = merged_df[intensity_cols].fillna(0) 
                
                if not merged_df.empty:
                    st.session_state.merged_intensity_df = merged_df
                    excel_outputs["merged_intensities"] = merged_df
                    zf.writestr("merged_intensities.tsv", merged_df.to_csv(sep="\t", index=False))

            zf.writestr("summary.tsv", st.session_state.summary_df.to_csv(sep="\t", index=False))
            
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine="xlsxwriter") as writer:
            for sheet_name, df in excel_outputs.items():
                df.to_excel(writer, sheet_name=sheet_name[:31], index=False)
        
        st.session_state.zip_bytes = zip_buffer.getvalue()
        st.session_state.excel_bytes = excel_buffer.getvalue()
        st.session_state.tsv_bytes = st.session_state.summary_df.to_csv(sep="\t", index=False).encode("utf-8")
        
        st.session_state.run_complete = True
        status_box.info("Processing complete. Use the dropdown below to explore QC plots.")

    if st.session_state.run_complete:
        st.markdown("---")
        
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

        st.markdown("---")

        sample_names = list(st.session_state.sample_data.keys())
        selected_sample = st.selectbox("Select a sample to view its detailed QC plots:", options=sample_names)

        sdata = st.session_state.sample_data[selected_sample]

        st.markdown(f"## {selected_sample} QC Dashboard")

        if sdata["error"]:
            st.error(f"Processing failed for this sample: {sdata['error']}")
        else:
            if sdata["ms1_before"] is not None:
                st.markdown("### Step 1: Raw file QC")
                metric_a, metric_b, metric_c = st.columns(3)
                metric_a.metric("MS1 scans", len(sdata["ms1_before"]))
                metric_b.metric("RT start (min)", f"{sdata['ms1_before']['rt_min'].min():.2f}")
                metric_c.metric("RT end (min)", f"{sdata['ms1_before']['rt_min'].max():.2f}")

                fig1 = plot_tic_bpc(sdata["ms1_before"], f"{selected_sample} before alignment")
                st.pyplot(fig1)
                plt.close(fig1)

                fig2 = plot_ms1_peak_density(sdata["ms1_before"], f"{selected_sample} before alignment")
                st.pyplot(fig2)
                plt.close(fig2)

                if show_tables:
                    st.dataframe(sdata["ms1_before"].head(100), use_container_width=True)

            if sdata["landmarks_df"] is not None:
                st.markdown("### Step 2: Landmark detection and EIC review")
                fig3 = plot_landmark_match_status(sdata["landmarks_df"], selected_sample)
                st.pyplot(fig3)
                plt.close(fig3)

                if show_tables:
                    st.dataframe(sdata["landmarks_df"], use_container_width=True)

                if sdata["all_eics"]:
                    st.markdown("#### Interactive Chromatograms")
                    all_feature_ids = sdata["landmarks_df"]["FeatureID"].tolist()
                    default_feats = all_feature_ids[:3] if len(all_feature_ids) >= 3 else all_feature_ids
                    
                    selected_features = st.multiselect(
                        "Choose lipids to view their interactive chromatograms:",
                        options=all_feature_ids,
                        default=default_feats
                    )
                    
                    for feat in selected_features:
                        fig = plot_interactive_eic(sdata["all_eics"][feat], feat, selected_sample)
                        st.plotly_chart(fig, use_container_width=True)

            st.markdown("### Step 3: Fit alignment model")
            if sdata["fit_err"]:
                st.warning(sdata["fit_err"])
            elif sdata["landmarks_eval"] is not None:
                fig4 = plot_alignment_curve(sdata["landmarks_eval"], sdata["obs_x"], sdata["ref_y"], selected_sample)
                st.pyplot(fig4)
                plt.close(fig4)

                fig5 = plot_shift_vs_rt(sdata["landmarks_eval"], selected_sample)
                st.pyplot(fig5)
                plt.close(fig5)

                fig6 = plot_residuals(sdata["landmarks_eval"], selected_sample)
                st.pyplot(fig6)
                plt.close(fig6)

                if show_tables:
                    st.dataframe(sdata["landmarks_eval"], use_container_width=True)

            if sdata["ms1_after"] is not None:
                st.markdown("### Step 4: Apply alignment to mzML and re-check")
                fig7 = plot_tic_bpc(sdata["ms1_after"], f"{selected_sample} after alignment")
                st.pyplot(fig7)
                plt.close(fig7)

                fig8 = plot_rt_before_after(sdata["ms1_before"], sdata["ms1_after"], selected_sample)
                st.pyplot(fig8)
                plt.close(fig8)

                if sdata["qc_summary"] is not None and show_tables:
                    st.dataframe(sdata["qc_summary"], use_container_width=True)

if __name__ == "__main__":
    main()