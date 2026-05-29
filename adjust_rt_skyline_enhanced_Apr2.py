import io
import os
import re
import tempfile
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from pyteomics import mzml as pymzml
from scipy.interpolate import UnivariateSpline
from sklearn.linear_model import RANSACRegressor
import plotly.express as px

# NOTE: psims may not be installed in all environments; we avoid requiring it by
# rewriting scan start times directly in the mzML XML using pymzml to read
# spectra and regex to update the corresponding xml blocks.


# ============================================================
#  Helpers & Lipidomics Parsing
# ============================================================

def extract_rt_from_spec(spec: dict) -> Optional[float]:
    """Safely extract RT from an mzML spectrum dict."""
    try:
        if "scanList" in spec and spec["scanList"].get("scan"):
            rt = spec["scanList"]["scan"][0].get("scan start time")
            return float(rt) if rt is not None else None
        rt = spec.get("scan start time")
        return float(rt) if rt is not None else None
    except Exception:
        return None

def estimate_ecn(lipid_name: str) -> float:
    """
    Parses a lipid name to estimate Equivalent Carbon Number (ECN).
    ECN = Total Carbons - 2 * (Total Double Bonds)
    """
    name = str(lipid_name)
    # Target contents inside parentheses if they exist to avoid double counting prefixes
    if '(' in name and ')' in name:
        part = name[name.find('('):name.rfind(')')+1]
        matches = re.findall(r'(\d+):(\d+)', part)
    else:
        matches = re.findall(r'(\d+):(\d+)', name)
    
    if not matches:
        return np.nan
    
    try:
        total_c = sum(int(m[0]) for m in matches)
        total_db = sum(int(m[1]) for m in matches)
        return total_c - (2 * total_db)
    except:
        return np.nan

# ============================================================
#  Predictive Dynamic Feature Extraction
# ============================================================

def extract_observed_rts(
    mzml_bytes: bytes, 
    target_mzs: np.ndarray, 
    ppm_tol: float = 15.0,
    expected_rts: np.ndarray = None,
    rt_window: float = 0.5
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Scans the mzML file and finds the RT of the maximum intensity peak.
    If 'expected_rts' is provided, it ONLY looks within +/- 'rt_window' of that time.
    """
    if len(target_mzs) == 0:
        return np.array([]), np.array([]), np.array([])
        
    best_ints = np.zeros(len(target_mzs))
    best_rts = np.full(len(target_mzs), np.nan)
    best_mzs = np.full(len(target_mzs), np.nan)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mzML") as tmp:
        tmp.write(mzml_bytes)
        tmp.flush()
        in_path = tmp.name

    try:
        reader = pymzml.MzML(in_path, use_index=False)
        for spec in reader:
            if spec.get("ms level") not in (None, 1):
                continue

            rt = extract_rt_from_spec(spec)
            if rt is None:
                continue

            try:
                mzs, ints = spec.peaks("m/z", "intensity")
            except Exception:
                mzs = spec.get("m/z array", [])
                ints = spec.get("intensity array", [])

            if len(mzs) == 0: 
                continue

            for i, tmz in enumerate(target_mzs):
                # ====================================================
                # PREDICTIVE EXTRACTION: Ignore peaks outside the window
                # ====================================================
                if expected_rts is not None and not np.isnan(expected_rts[i]):
                    if abs(rt - expected_rts[i]) > rt_window:
                        continue 

                delta = tmz * (ppm_tol / 1e6)
                l_idx = np.searchsorted(mzs, tmz - delta)
                u_idx = np.searchsorted(mzs, tmz + delta)

                if l_idx < u_idx:
                    local_max = np.max(ints[l_idx:u_idx])
                    if local_max > best_ints[i]:
                        best_ints[i] = local_max
                        best_rts[i] = rt
                        max_idx = l_idx + np.argmax(ints[l_idx:u_idx])
                        best_mzs[i] = mzs[max_idx]
    finally:
        try: os.remove(in_path)
        except OSError: pass

    return best_rts, best_ints, best_mzs

# ============================================================
#  RANSAC Outlier Rejection
# ============================================================

def filter_with_ransac(sample_rts: np.ndarray, ref_rts: np.ndarray, threshold: float = 0.5):
    """Filters noisy isomer matches using RANSAC robust regression."""
    mask = ~np.isnan(sample_rts) & ~np.isnan(ref_rts)
    valid_x = sample_rts[mask].reshape(-1, 1)
    valid_y = ref_rts[mask]

    final_inliers = np.zeros_like(sample_rts, dtype=bool)
    final_outliers = np.zeros_like(sample_rts, dtype=bool)

    if len(valid_x) < 5:
        valid_indices = np.where(mask)[0]
        final_inliers[valid_indices] = True
        return final_inliers, final_outliers

    try:
        ransac = RANSACRegressor(residual_threshold=threshold, random_state=42)
        ransac.fit(valid_x, valid_y)
        inlier_mask_valid = ransac.inlier_mask_
    except Exception:
        inlier_mask_valid = np.ones(len(valid_x), dtype=bool)

    valid_indices = np.where(mask)[0]
    final_inliers[valid_indices[inlier_mask_valid]] = True
    final_outliers[valid_indices[~inlier_mask_valid]] = True

    return final_inliers, final_outliers

# ============================================================
#  Build Alignment Model (Bidirectional)
# ============================================================

def build_alignment_models(sample_rts: np.ndarray, ref_rts: np.ndarray) -> Tuple[Optional[Callable], Optional[Callable], Dict]:
    """
    Builds TWO models:
    1. Forward: Observed -> Reference (Used to correct the mzML file times)
    2. Inverse: Reference -> Observed (Used to predict where Endogenous lipids will actually elute)
    """
    meta = {"n_pairs": int(sample_rts.size)}
    mask = ~np.isnan(sample_rts) & ~np.isnan(ref_rts)
    sample_rts = sample_rts[mask]
    ref_rts = ref_rts[mask]

    n = sample_rts.size
    meta["n_used_pairs"] = int(n)

    if n == 0:
        return None, None, {"model_type": "none"}

    order = np.argsort(sample_rts)
    sample_rts = sample_rts[order]
    ref_rts = ref_rts[order]

    uniq_sample, uniq_idx = np.unique(sample_rts, return_index=True)
    uniq_ref = ref_rts[uniq_idx]
    m = uniq_sample.size

    if m == 1:
        delta = uniq_ref[0] - uniq_sample[0]
        def align_fwd(rt, d=delta): return rt + d
        def align_inv(rt, d=delta): return rt - d
        return align_fwd, align_inv, {"model_type": "shift"}

    if m == 2:
        a = (uniq_ref[1] - uniq_ref[0]) / (uniq_sample[1] - uniq_sample[0] + 1e-12)
        b = uniq_ref[0] - a * uniq_sample[0]
        def align_fwd(rt, aa=a, bb=b): return aa * rt + bb
        def align_inv(rt, aa=a, bb=b): return (rt - bb) / aa
        return align_fwd, align_inv, {"model_type": "linear"}

    k = min(3, m - 1)
    # Forward: Observed to Reference
    spline_fwd = UnivariateSpline(uniq_sample, uniq_ref, k=k, s=0)
    def align_fwd(rt, sp=spline_fwd): return float(sp(rt))
    
    # Inverse: Reference to Observed
    order_ref = np.argsort(uniq_ref)
    spline_inv = UnivariateSpline(uniq_ref[order_ref], uniq_sample[order_ref], k=k, s=0)
    def align_inv(rt, sp=spline_inv): return float(sp(rt))

    return align_fwd, align_inv, {"model_type": f"spline_k{k}"}

# ============================================================
def apply_alignment_to_mzml_bytes(mzml_bytes: bytes, align_fn: Callable[[float], float]) -> bytes:
    """Rewrite mzML scan times in-place without requiring psims by locating each spectrum block
    and replacing the 'scan start time' cvParam value with the aligned time."""
    # Write to a temp file so pymzml can read it reliably
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mzML") as tmp:
        tmp.write(mzml_bytes)
        tmp.flush()
        in_path = tmp.name

    try:
        # Read spectra to determine mapping of spectrum id -> new scan start time
        reader = pymzml.MzML(in_path, use_index=False)
        spec_time_map = []  # list of (spec_id, old_rt, new_rt)
        for spec in reader:
            rt = extract_rt_from_spec(spec)
            if rt is None:
                continue
            spec_id = spec.get("id") or spec.get("index") or ""  # id used in mzML spectrum tag
            try:
                new_rt = float(align_fn(float(rt)))
            except Exception:
                continue
            spec_time_map.append((spec_id, rt, new_rt))

        # Read the raw mzML XML text
        with open(in_path, "rb") as f:
            xml_text = f.read().decode("utf-8", errors="ignore")

        # For each spectrum, find its <spectrum ... id="...">...</spectrum> block and replace
        # the scan start time value in any cvParam that has name="scan start time".
        for spec_id, old_rt, new_rt in spec_time_map:
            if not spec_id:
                continue
            # Find the spectrum block by id attribute
            spec_pattern = rf'(<spectrum[^>]*\bid="{re.escape(spec_id)}"[^>]*>.*?</spectrum>)'
            m = re.search(spec_pattern, xml_text, flags=re.DOTALL)
            if not m:
                # fallback: try matching id value inside single quotes or without quoting
                spec_pattern_alt = rf'(<spectrum[^>]*\bid=[\'"]?{re.escape(spec_id)}[\'"]?[^>]*>.*?</spectrum>)'
                m = re.search(spec_pattern_alt, xml_text, flags=re.DOTALL)
                if not m:
                    continue
            block = m.group(1)

            # Replace cvParam value for scan start time inside this block
            def _replace_cvparam(match):
                pre = match.group(1)
                # Format new_rt preserving reasonable precision
                return f'{pre}{new_rt}{match.group(3)}'

            new_block = re.sub(
                r'(<cvParam[^>]*name="scan start time"[^>]*value=")([^"]*)(")',
                _replace_cvparam,
                block,
                flags=re.IGNORECASE
            )

            # If no cvParam was matched, also try userParam pattern
            if new_block == block:
                new_block = re.sub(
                    r'(<userParam[^>]*name="scan start time"[^>]*value=")([^"]*)(")',
                    _replace_cvparam,
                    block,
                    flags=re.IGNORECASE
                )

            # Replace the block in the full XML text
            if new_block != block:
                xml_text = xml_text[:m.start(1)] + new_block + xml_text[m.end(1):]

        result_bytes = xml_text.encode("utf-8")
    finally:
        try:
            os.remove(in_path)
        except Exception:
            pass

    return result_bytes
        except: pass

    return result_bytes

# ============================================================
#  Streamlit UI
# ============================================================

def main():
    try: st.set_page_config(page_title="Dynamic Target RT Alignment", page_icon="⏱️", layout="wide")
    except: pass

    with st.sidebar:
        st.header("📂 Inputs")
        target_file = st.file_uploader("Target Feature List (CSV/Excel)", type=["csv", "tsv", "txt", "xlsx"])
        mzml_files = st.file_uploader("mzML files", type=["mzML", "mzml"], accept_multiple_files=True)

        st.markdown("---")
        st.header("⚙️ Expert Parameters")
        ppm_tol = st.number_input("Extraction m/z Tolerance (ppm)", value=5.0, min_value=1.0, max_value=50.0)
        ransac_thresh = st.number_input("IS RANSAC Tolerance (min)", value=0.5, min_value=0.1, max_value=5.0, step=0.1)
        
        st.markdown("**Predictive Extraction (Endogenous)**")
        st.caption("Restricts endogenous lipid search to a narrow window around where the IS model predicts it should be. Solves M+2 isotopes and isobars.")
        predictive_window = st.number_input("Target Extraction Window (± min)", value=0.5, min_value=0.1, max_value=5.0, step=0.1)

    if not target_file or not mzml_files:
        st.info("Upload **Target Feature List** and **≥1 mzML** file to begin.")
        return

    try:
        if target_file.name.endswith(".csv"): df = pd.read_csv(target_file)
        else: df = pd.read_excel(target_file)
    except Exception as e:
        st.error(f"Error reading file: {e}")
        return

    st.subheader("1️⃣ Feature List Configuration")
    cols = list(df.columns)
    
    col1, col2, col3, col4 = st.columns(4)
    mz_col = col1.selectbox("Theoretical m/z Column", cols, index=cols.index("CalcMz") if "CalcMz" in cols else 0)
    rt_col = col2.selectbox("Reference RT Column", cols, index=cols.index("BaseRt") if "BaseRt" in cols else 0)
    
    # NEW: Split the Name column from the Filter column
    name_col = col3.selectbox("Lipid Name Column", cols, index=cols.index("LipidID") if "LipidID" in cols else 0)
    filter_col = col4.selectbox("IS Tag Column", cols, index=cols.index("Compund") if "Compund" in cols else 0)

    st.markdown("---")
    is_keyword = st.text_input(f"Internal Standard Identifier (Text match in '{filter_col}')", value="IS")

    is_mask = df[filter_col].astype(str).str.contains(is_keyword, case=False, na=False)
    is_df = df[is_mask]
    non_is_df = df[~is_mask]  

    if len(is_df) == 0:
        st.error(f"❌ No Internal Standards found! Check your IS Tag Column or IS Keyword ('{is_keyword}').")
        return
    st.success(f"✅ Found {len(is_df)} Internal Standards (for the Model) and {len(non_is_df)} Endogenous Targets (for Predictive Extraction).")

    # ---- PARSE INTERNAL STANDARDS ----
    target_mzs = pd.to_numeric(is_df[mz_col], errors="coerce").to_numpy()
    target_rts = pd.to_numeric(is_df[rt_col], errors="coerce").to_numpy()
    target_names = is_df[name_col].to_numpy() # Use the proper name column here!

    valid_targets = ~np.isnan(target_mzs) & ~np.isnan(target_rts)
    target_mzs, target_rts, target_names = target_mzs[valid_targets], target_rts[valid_targets], target_names[valid_targets]

    # ---- PARSE NON-IS (ENDOGENOUS) DATA ----
    non_is_mzs = pd.to_numeric(non_is_df[mz_col], errors="coerce").to_numpy()
    non_is_rts = pd.to_numeric(non_is_df[rt_col], errors="coerce").to_numpy()
    non_is_names = non_is_df[name_col].to_numpy() # Use the proper name column here!

    valid_non_is = ~np.isnan(non_is_mzs) & ~np.isnan(non_is_rts)
    non_is_mzs, non_is_rts, non_is_names = non_is_mzs[valid_non_is], non_is_rts[valid_non_is], non_is_names[valid_non_is]

    mzml_bytes_map = {f.name: f.getvalue() for f in mzml_files}
    sample_names = list(mzml_bytes_map.keys())

    # Alignment Preview
    st.markdown("---")
    st.subheader("2️⃣ Predictive Extraction & Alignment Preview")
    preview_sample = st.selectbox("Select mzML to preview alignment model", sample_names)

    if st.button("Run Predictive Extraction"):
        # STEP 1: Extract IS (Full run)
        with st.spinner("1. Extracting Internal Standards (Full Chromatogram)..."):
            obs_rts, obs_ints, obs_mzs = extract_observed_rts(mzml_bytes_map[preview_sample], target_mzs, ppm_tol=ppm_tol)
        
        # STEP 2: RANSAC and Build Inverse Model
        with st.spinner("2. Building Alignment Model..."):
            inliers, outliers = filter_with_ransac(obs_rts, target_rts, threshold=ransac_thresh)
            obs_inliers = np.where(inliers, obs_rts, np.nan)
            ref_inliers = np.where(inliers, target_rts, np.nan)
            align_fwd, align_inv, meta = build_alignment_models(obs_inliers, ref_inliers)

        # STEP 3: Predictive Targeted Extraction
        with st.spinner(f"3. Targeted Extraction of Endogenous Lipids (±{predictive_window} min window)..."):
            if align_inv is not None:
                predicted_obs_rts = np.array([align_inv(rt) for rt in non_is_rts])
                obs_non_is_rts, obs_non_is_ints, obs_non_is_mzs = extract_observed_rts(
                    mzml_bytes_map[preview_sample], 
                    non_is_mzs, 
                    ppm_tol=ppm_tol,
                    expected_rts=predicted_obs_rts,
                    rt_window=predictive_window
                )
            else:
                st.error("Failed to build IS model. Cannot perform predictive extraction.")
                return

        # Calculate Confidence Scores
        ppm_errors = np.abs(obs_mzs - target_mzs) / target_mzs * 1e6
        match_scores = np.clip(100 * (1 - (ppm_errors / ppm_tol)), 0, 100)
        non_is_ppm_errors = np.abs(obs_non_is_mzs - non_is_mzs) / non_is_mzs * 1e6
        non_is_match_scores = np.clip(100 * (1 - (non_is_ppm_errors / ppm_tol)), 0, 100)

        # ECN Calculation (Now using the correct names!)
        ecns = np.array([estimate_ecn(name) for name in non_is_names])

        # Save to Session State
        st.session_state["preview_data"] = {
            "obs_rts": obs_rts, "obs_ints": obs_ints, "ppm_errors": ppm_errors, "match_scores": match_scores,
            "obs_non_is_rts": obs_non_is_rts, "obs_non_is_ints": obs_non_is_ints, "non_is_ppm_errors": non_is_ppm_errors, "non_is_match_scores": non_is_match_scores,
            "inliers": inliers, "outliers": outliers, "align_fwd": align_fwd, "ecns": ecns
        }

    if "preview_data" in st.session_state:
        d = st.session_state["preview_data"]
        obs_rts, inliers, outliers = d["obs_rts"], d["inliers"], d["outliers"]
        obs_non_is_rts = d["obs_non_is_rts"]
        align_fwd = d["align_fwd"]
        ecns = d["ecns"]

        if align_fwd is None:
            st.error("Model building failed.")
        else:
            # ----------------------------------------
            # PLOT 1: The IS Alignment Model
            # ----------------------------------------
            plot_df = pd.DataFrame({
                "Lipid": target_names, # Correct name mapped
                "Reference_RT": target_rts,
                "Observed_RT": np.round(obs_rts, 2),
                "Intensity": np.round(d["obs_ints"], 0),
                "PPM_Error": np.round(d["ppm_errors"], 2),
                "Score": np.round(d["match_scores"], 1),
                "Status": ["Inlier" if i else "Outlier" if o else "Not Found" for i, o in zip(inliers, outliers)]
            })
            plot_df = plot_df[plot_df["Status"] != "Not Found"]

            fig1 = px.scatter(
                plot_df, x="Observed_RT", y="Reference_RT", color="Status", 
                hover_name="Lipid", hover_data={"Lipid": False, "Intensity": True, "PPM_Error": True, "Score": True},
                color_discrete_map={"Inlier": "green", "Outlier": "red"}, title=f"Internal Standards (Model Builder)"
            )
            
            # Draw Curve
            obs_inliers = np.where(inliers, obs_rts, np.nan)
            if len(obs_inliers[~np.isnan(obs_inliers)]) > 0:
                all_obs = np.concatenate([obs_inliers[~np.isnan(obs_inliers)], obs_non_is_rts[~np.isnan(obs_non_is_rts)]])
                if len(all_obs) > 0:
                    x_min, x_max = np.nanmin(all_obs), np.nanmax(all_obs)
                    x_line = np.linspace(x_min, x_max, 100)
                    y_line = [align_fwd(x) for x in x_line]
                    fig1.add_scatter(x=x_line, y=y_line, mode="lines", name="Alignment Curve", line=dict(color="blue", dash="dash"))

            # ----------------------------------------
            # PLOT 2: Endogenous Data (Predictively Extracted)
            # ----------------------------------------
            non_is_plot_df = pd.DataFrame({
                "Lipid": non_is_names, # Correct name mapped
                "Reference_RT": non_is_rts,
                "Observed_RT": np.round(obs_non_is_rts, 2),
                "Intensity": np.round(d["obs_non_is_ints"], 0),
                "PPM_Error": np.round(d["non_is_ppm_errors"], 2),
                "Score": np.round(d["non_is_match_scores"], 1),
                "Status": ["Extracted (Targeted)" if not np.isnan(r) else "Not Found" for r in obs_non_is_rts]
            })
            non_is_plot_df = non_is_plot_df[non_is_plot_df["Status"] != "Not Found"]

            fig2 = px.scatter(
                non_is_plot_df, x="Observed_RT", y="Reference_RT", color="Status", 
                hover_name="Lipid", hover_data={"Lipid": False, "Intensity": True, "PPM_Error": True, "Score": True},
                color_discrete_sequence=["purple"], title=f"Endogenous Data (Window: ±{predictive_window}m)"
            )
            if len(all_obs) > 0:
                fig2.add_scatter(x=x_line, y=y_line, mode="lines", name="IS Curve", line=dict(color="blue", dash="dash"))

            # ----------------------------------------
            # PLOT 3: ECN QC Plot
            # ----------------------------------------
            ecn_df = pd.DataFrame({
                "Lipid": non_is_names, # Correct name mapped
                "Observed_RT": np.round(obs_non_is_rts, 2),
                "ECN": ecns
            })
            ecn_df = ecn_df.dropna(subset=["Observed_RT", "ECN"])
            
            fig3 = px.scatter(
                ecn_df, x="ECN", y="Observed_RT", color_discrete_sequence=["teal"],
                hover_name="Lipid", title="Lipidomics QC: RT vs ECN"
            )
            fig3.update_traces(marker=dict(size=8, opacity=0.7))

            # Layout Side-by-Side
            c1, c2, c3 = st.columns(3)
            with c1: st.plotly_chart(fig1, use_container_width=True)
            with c2: st.plotly_chart(fig2, use_container_width=True)
            with c3: st.plotly_chart(fig3, use_container_width=True)

            # Downloads
            clean_name = preview_sample.replace(".mzML", "").replace(".mzml", "")
            dl1, dl2 = st.columns(2)
            with dl1: st.download_button("⬇️ Download IS Mapping QC", data=plot_df.to_csv(index=False).encode('utf-8'), file_name=f"{clean_name}_IS_QC.csv", mime="text/csv")
            with dl2: st.download_button("⬇️ Download Endogenous Mapping QC", data=non_is_plot_df.to_csv(index=False).encode('utf-8'), file_name=f"{clean_name}_Endogenous_QC.csv", mime="text/csv")


    # Run Bulk Alignment
    st.markdown("---")
    st.subheader("3️⃣ Run Bulk Alignment")
    
    if "aligned_mzml" not in st.session_state:
        st.session_state.aligned_mzml = {}

    if st.button("🚀 Align all mzML files (Using IS Model)"):
        aligned_map = {}
        progress = st.progress(0.0)
        status = st.empty()

        for idx, sample_file in enumerate(sample_names, start=1):
            status.text(f"Extracting IS features for {sample_file}...")
            obs_rts, _, _ = extract_observed_rts(mzml_bytes_map[sample_file], target_mzs, ppm_tol=ppm_tol)
            
            status.text(f"Building IS model for {sample_file}...")
            inliers, _ = filter_with_ransac(obs_rts, target_rts, threshold=ransac_thresh)
            obs_inliers = np.where(inliers, obs_rts, np.nan)
            ref_inliers = np.where(inliers, target_rts, np.nan)
            
            align_fwd, _, _ = build_alignment_models(obs_inliers, ref_inliers)

            if align_fwd:
                status.text(f"Applying alignment to whole file: {sample_file}...")
                aligned_map[sample_file] = apply_alignment_to_mzml_bytes(mzml_bytes_map[sample_file], align_fwd)
            else:
                st.warning(f"Skipped {sample_file}: Could not build alignment model.")

            progress.progress(idx / len(sample_names))

        st.session_state.aligned_mzml = aligned_map
        status.text("✅ Bulk alignment complete.")

    # Download
    st.subheader("4️⃣ Download corrected mzML files")
    aligned = st.session_state.get("aligned_mzml", {})
    if aligned:
        for orig_name, data in aligned.items():
            out_name = orig_name.replace(".mzML", "_IS_Aligned.mzML").replace(".mzml", "_IS_Aligned.mzML")
            st.download_button(label=f"⬇️ Download {out_name}", data=data, file_name=out_name, mime="application/octet-stream")
    else:
        st.info("No aligned files yet.")

if __name__ == "__main__":
    main()