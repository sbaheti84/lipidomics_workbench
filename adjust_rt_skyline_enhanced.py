#!/usr/bin/env python3
"""
RT Alignment from Skyline Table → Corrected mzML
------------------------------------------------
- Upload a Skyline-style RT table (Skyline export)
- Upload the corresponding mzML files
- Pick a reference run
- Align all other mzML files to reference using explicit RT landmarks
- Download RT-corrected mzML files
"""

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
import plotly.express as px
from psims.mzml.writer import MzMLWriter


# ============================================================
#  Helpers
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


def show_mzml_metadata_in_app(mzml_bytes: bytes, max_spectra: int = 3):
    """
    Display mzML metadata for first few spectra directly inside Streamlit.
    Shows keys and full dict for quick inspection.
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mzML") as tmp:
        tmp.write(mzml_bytes)
        tmp.flush()
        in_path = tmp.name

    reader = pymzml.MzML(in_path, use_index=False)

    st.markdown("### 🧬 mzML Metadata Preview (first few spectra)")

    for idx, spec in enumerate(reader, start=1):
        st.markdown(f"**Spectrum {idx}**")

        # Top-level keys
        keys_df = pd.DataFrame({"Metadata Keys": list(spec.keys())})
        st.dataframe(keys_df, use_container_width=True, height=200)

        # Full dict
        st.json(spec)

        if idx >= max_spectra:
            break

    st.info(f"Displayed metadata for first {min(max_spectra, idx)} spectra.")
    try:
        os.remove(in_path)
    except OSError:
        pass


# ============================================================
#  Apply RT alignment to mzML (FINAL, SAFE VERSION)
# ============================================================

def apply_alignment_to_mzml_bytes(
    mzml_bytes: bytes,
    align_fn: Callable[[float], float],
) -> bytes:
    """
    SAFEST POSSIBLE mzML writer:
      - Write to temp file (psims will not break BytesIO)
      - Strip all metadata
      - Only write peaks, scan_start_time
      - No ms_level passed (psims will auto-handle)
    """

    # 1 — Write input mzML to temp
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mzML") as tmp:
        tmp.write(mzml_bytes)
        tmp.flush()
        in_path = tmp.name

    # 2 — Output temp file (never BytesIO → psims will close it)
    out_tmp = tempfile.NamedTemporaryFile(delete=False, suffix="_aligned.mzML")
    out_path = out_tmp.name
    out_tmp.close()  # let psims open/close it safely

    try:
        reader = pymzml.MzML(in_path, use_index=False)

        # ---- write to real file, not BytesIO ----
        with MzMLWriter(out_path) as writer:
            with writer.run(id="RT_aligned_run"):
                with writer.spectrum_list(count=None):

                    for i, spec in enumerate(reader, start=1):
                        rt = extract_rt_from_spec(spec)
                        if rt is None:
                            continue

                        new_rt = float(align_fn(rt))

                        # peak extraction
                        try:
                            mz_array, intensity_array = spec.peaks("m/z", "intensity")
                        except Exception:
                            mz_array = spec.get("m/z array", [])
                            intensity_array = spec.get("intensity array", [])

                        mz_array = np.asarray(mz_array, dtype=float)
                        intensity_array = np.asarray(intensity_array, dtype=float)

                        # write minimal spectrum
                        writer.write_spectrum(
                            mz_array=mz_array,
                            intensity_array=intensity_array,
                            id=f"scan_{i}",
                            params={},  # stripped metadata
                            centroided=True,
                            scan_start_time=float(new_rt)
                        )

        # 3 — Read back into memory safely
        with open(out_path, "rb") as f:
            result_bytes = f.read()

    finally:
        # Cleanup temp files
        try:
            os.remove(in_path)
        except:
            pass
        try:
            os.remove(out_path)
        except:
            pass

    return result_bytes


# ============================================================
#  Build Alignment Model (with strict x-fix)
# ============================================================

def build_alignment_model_from_pairs(
    sample_rts: np.ndarray,
    ref_rts: np.ndarray,
) -> Tuple[Optional[Callable[[float], float]], Dict]:
    """
    Builds mapping between sample RT → reference RT using RT pairs.
    Handles duplicated sample RT values (makes x strictly increasing for spline).
    """

    meta = {"n_pairs": int(sample_rts.size)}

    # Keep only valid pairs
    mask = ~np.isnan(sample_rts) & ~np.isnan(ref_rts)
    sample_rts = sample_rts[mask]
    ref_rts = ref_rts[mask]

    n = sample_rts.size
    meta["n_used_pairs"] = int(n)

    if n == 0:
        meta["model_type"] = "none"
        meta["message"] = "No overlapping RT values."
        return None, meta

    # Sort by sample RT
    order = np.argsort(sample_rts)
    sample_rts = sample_rts[order]
    ref_rts = ref_rts[order]

    # --- FIX: enforce strictly increasing x for spline ---
    uniq_sample, uniq_idx = np.unique(sample_rts, return_index=True)
    uniq_ref = ref_rts[uniq_idx]

    m = uniq_sample.size

    if m == 1:
        # Only 1 point → constant shift
        delta = uniq_ref[0] - uniq_sample[0]

        def align_fn(rt, d=delta):
            return rt + d

        meta["model_type"] = "shift"
        meta["shift"] = float(delta)
        return align_fn, meta

    if m == 2:
        # 2 points → linear
        a = (uniq_ref[1] - uniq_ref[0]) / (uniq_sample[1] - uniq_sample[0] + 1e-12)
        b = uniq_ref[0] - a * uniq_sample[0]

        def align_fn(rt, aa=a, bb=b):
            return aa * rt + bb

        meta["model_type"] = "linear"
        meta["slope"] = float(a)
        meta["intercept"] = float(b)
        return align_fn, meta

    # 3+ points → spline (k up to 3)
    k = min(3, m - 1)
    spline = UnivariateSpline(uniq_sample, uniq_ref, k=k, s=0)

    def align_fn(rt, sp=spline):
        return float(sp(rt))

    meta["model_type"] = f"spline_k{k}"
    return align_fn, meta


# ============================================================
#  SkyLine Table Reading
# ============================================================

def match_rt_column_to_file(col_name: str, mzml_name: str) -> bool:
    """Match Skyline RT column name to mzML file basename."""
    col = col_name.strip()
    base_file = re.sub(r"\.(raw|RAW|mzML|mzml|mzXML|mzxml)$", "", mzml_name)
    base_col = re.sub(r"\.(raw|RAW|mzML|mzml|mzXML|mzxml)$", "", col)
    return base_col == base_file or base_file in col


def read_rt_table(uploaded) -> pd.DataFrame:
    """Read Skyline-style RT table from CSV/TSV/Excel."""
    if uploaded is None:
        return pd.DataFrame()
    try:
        ext = uploaded.name.lower()
        if ext.endswith(".csv"):
            return pd.read_csv(uploaded)
        elif ext.endswith(".tsv") or ext.endswith(".txt"):
            return pd.read_csv(uploaded, sep="\t")
        else:
            return pd.read_excel(uploaded)
    except Exception as e:
        st.error(f"Error reading RT table: {e}")
        return pd.DataFrame()


# ============================================================
#  Streamlit UI
# ============================================================

def main():
    try:
        st.set_page_config(
            page_title="RT Alignment from Skyline",
            page_icon="⏱️",
            layout="wide",
        )
    except Exception:
        # In case this is run inside an environment that sets page config already
        pass

    #3st.title("⏱️ RT Alignment from Skyline RT Table → Corrected mzML")
    #st.caption(
    #    "Use a Skyline / reference table of precursor retention times to align multiple runs "
    #    "and export RT-corrected mzML files."
    #)

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.header("📂 Inputs")
        rt_file = st.file_uploader(
            "Skyline RT table (csv/tsv/xlsx)",
            type=["csv", "tsv", "txt", "xlsx"],
        )
        mzml_files = st.file_uploader(
            "mzML files",
            type=["mzML", "mzml"],
            accept_multiple_files=True,
        )

        st.markdown("---")
        st.info(
            "Expected RT table format example:\n"
            "`Precursor Name | Precursor Adduct | Precursor m/z | Pooled.raw | Sample1.raw | Sample2.raw ...`"
        )

    # ---------------- Load RT table ----------------
    rt_df = read_rt_table(rt_file)
    if rt_df.empty or not mzml_files:
        st.info("Upload **Skyline RT table** and **≥1 mzML** file to begin.")
        return

    st.subheader("1️⃣ RT Table Preview")
    st.dataframe(rt_df.head(20), use_container_width=True)

    # Identify precursor/meta columns
    meta_cols = [c for c in rt_df.columns if str(c).lower().startswith("precursor")]
    if not meta_cols:
        meta_cols = list(rt_df.columns[:3])

    # RT columns = everything else
    rt_cols = [c for c in rt_df.columns if c not in meta_cols]
    if not rt_cols:
        st.error("No RT columns found beyond precursor metadata.")
        return

    st.markdown(f"**Detected RT columns (runs):** `{', '.join(map(str, rt_cols))}`")

    # ---------------- Reference selection ----------------
    st.subheader("2️⃣ Choose reference run")
    ref_col = st.selectbox("Reference RT column", rt_cols, index=0)
    st.caption(f"Reference column set to: **{ref_col}**")

    # ---------------- Map mzML files ↔ columns ----------------
    mzml_bytes_map: Dict[str, bytes] = {f.name: f.getvalue() for f in mzml_files}
    mzml_names = list(mzml_bytes_map.keys())

    mapping_rows = []
    col_to_file: Dict[str, str] = {}

    for col in rt_cols:
        if col == ref_col:
            mapping_rows.append({"RT column": col, "Mapped mzML": "(reference only)"})
            continue

        best = None
        for fname in mzml_names:
            if match_rt_column_to_file(col, fname):
                best = fname
                break

        mapping_rows.append({"RT column": col, "Mapped mzML": best or "❌ no match"})
        if best:
            col_to_file[col] = best

    st.subheader("3️⃣ Column ↔ mzML mapping (auto-detected)")
    st.dataframe(pd.DataFrame(mapping_rows), use_container_width=True, height=220)

    if not col_to_file:
        st.error(
            "No RT columns could be matched to the uploaded mzML files. "
            "Check that mzML basenames correspond to RT column names."
        )
        return

    # ---------------- Alignment Preview ----------------
    st.subheader("4️⃣ Alignment preview for one sample")

    preview_candidates = [c for c in rt_cols if c != ref_col and c in col_to_file]
    if not preview_candidates:
        st.warning("No non-reference RT columns mapped to mzML for preview.")
        return

    # ⬇️ Dropdown already here – we keep it
    sample_col = st.selectbox(
        "Select RT column to preview alignment",
        preview_candidates,
    )
    sample_file = col_to_file[sample_col]

    st.write(f"Sample RT column: **{sample_col}** → mzML file: **{sample_file}**")

    # Button to inspect mzML metadata on screen
    with st.expander("🔍 Show mzML metadata (first few spectra)"):
        if st.button("Show metadata", key="show_meta"):
            show_mzml_metadata_in_app(mzml_bytes_map[sample_file], max_spectra=3)

    # Build alignment model for preview
    sample_rts = pd.to_numeric(rt_df[sample_col], errors="coerce").to_numpy()
    ref_rts = pd.to_numeric(rt_df[ref_col], errors="coerce").to_numpy()

    align_fn, meta = build_alignment_model_from_pairs(sample_rts, ref_rts)

    # Show landmark pairs actually used
    mask = ~np.isnan(sample_rts) & ~np.isnan(ref_rts)
    landmarks_df = rt_df.loc[mask].copy()
    landmarks_df = landmarks_df[[*meta_cols, sample_col, ref_col]]

    st.markdown(f"**Landmark pairs used ({landmarks_df.shape[0]}):**")
    st.dataframe(landmarks_df, use_container_width=True)

    if align_fn is None:
        st.error(
            f"Could not build alignment model for {sample_col}. "
            f"Details: {meta.get('message', 'unknown reason')}."
        )
    else:
        st.markdown(
            f"**Model type:** `{meta.get('model_type')}` — "
            f"{meta.get('n_used_pairs', 0)} landmark pairs used."
        )

        x = sample_rts[mask]
        y = ref_rts[mask]

        if x.size:
            # Scatter with identity line (sample vs ref)
            fig_sc = px.scatter(
                x=x,
                y=y,
                labels={"x": f"{sample_col} RT", "y": f"{ref_col} RT"},
                title="Landmark RT pairs (sample vs reference)",
            )
            min_rt = float(min(x.min(), y.min()))
            max_rt = float(max(x.max(), y.max()))

            fig_sc.add_shape(
                type="line",
                x0=min_rt,
                y0=min_rt,
                x1=max_rt,
                y1=max_rt,
                line=dict(dash="dash"),
            )

            st.plotly_chart(fig_sc, use_container_width=True)

            # RT shift histogram (ref - sample, landmarks only)
            delta = y - x
            fig_hist, ax = plt.subplots(figsize=(4, 3))
            ax.hist(delta, bins=10, edgecolor="black")
            ax.set_xlabel("RT_ref - RT_sample")
            ax.set_ylabel("Count")
            ax.set_title("Distribution of RT shifts (landmarks)")
            st.pyplot(fig_hist)

        # ============================================================
        #  NEW SECTION: RT Before vs After (per-precursor, this sample)
        # ============================================================
        st.markdown("### 📊 RT Before vs After for this sample")

        # Full-length arrays (including NaN)
        full_sample = sample_rts
        # Apply alignment fn elementwise
        aligned_sample = np.array(
            [align_fn(v) if (not np.isnan(v)) else np.nan for v in full_sample],
            dtype=float,
        )
        full_ref = ref_rts

        rt_compare_df = pd.DataFrame({
            meta_cols[0]: rt_df[meta_cols[0]],              # first precursor column
            "RT_sample_before": full_sample,
            "RT_ref": full_ref,
            "RT_sample_after": aligned_sample,
            "RT_shift_after_minus_before": aligned_sample - full_sample,
        })

        st.dataframe(rt_compare_df, use_container_width=True)

        # Scatter: RT_before vs RT_after
        valid = ~np.isnan(full_sample) & ~np.isnan(aligned_sample)
        if np.any(valid):
            fig_map = px.scatter(
                x=full_sample[valid],
                y=aligned_sample[valid],
                labels={"x": "RT (sample before)", "y": "RT (sample after)"},
                title=f"RT mapping: {sample_col} (before vs after)",
            )
            min_ba = float(min(full_sample[valid].min(), aligned_sample[valid].min()))
            max_ba = float(max(full_sample[valid].max(), aligned_sample[valid].max()))
            fig_map.add_shape(
                type="line",
                x0=min_ba,
                y0=min_ba,
                x1=max_ba,
                y1=max_ba,
                line=dict(dash="dash"),
            )
            st.plotly_chart(fig_map, use_container_width=True)

            # Histogram of RT shifts (after - before)
            shifts = aligned_sample[valid] - full_sample[valid]
            fig_shift, ax2 = plt.subplots(figsize=(4, 3))
            ax2.hist(shifts, bins=20, edgecolor="black")
            ax2.set_xlabel("RT_after - RT_before")
            ax2.set_ylabel("Count")
            ax2.set_title("Distribution of RT shifts (after - before)")
            st.pyplot(fig_shift)

    # ---------------- Run alignment for all ----------------
    st.markdown("---")
    st.subheader("5️⃣ Run alignment for all mapped samples")

    if "aligned_mzml" not in st.session_state:
        st.session_state.aligned_mzml = {}

    if st.button("🚀 Align all non-reference runs"):
        aligned_map: Dict[str, bytes] = {}
        progress = st.progress(0.0)
        status = st.empty()

        ref_rts_full = pd.to_numeric(rt_df[ref_col], errors="coerce").to_numpy()
        cols_to_align = [c for c in rt_cols if c != ref_col and c in col_to_file]
        total = len(cols_to_align) if cols_to_align else 1

        for idx, col in enumerate(cols_to_align, start=1):
            sample_file = col_to_file[col]
            status.text(f"Building RT model for {col} ({sample_file}) ...")

            sample_rts_full = pd.to_numeric(rt_df[col], errors="coerce").to_numpy()
            align_fn, meta = build_alignment_model_from_pairs(
                sample_rts_full, ref_rts_full
            )

            if align_fn is None:
                st.warning(
                    f"⚠️ Skipped {col} ({sample_file}): could not build alignment model "
                    f"(reason: {meta.get('message', 'unknown')})."
                )
            else:
                status.text(
                    f"Aligning {sample_file} using model {meta.get('model_type')} ..."
                )
                aligned_bytes = apply_alignment_to_mzml_bytes(
                    mzml_bytes_map[sample_file], align_fn
                )
                aligned_map[sample_file] = aligned_bytes

            progress.progress(idx / total)

        st.session_state.aligned_mzml = aligned_map
        status.text("✅ Alignment complete.")

    # ---------------- Download section ----------------
    st.subheader("6️⃣ Download corrected mzML files")
    aligned = st.session_state.get("aligned_mzml", {})
    if aligned:
        for orig_name, data in aligned.items():
            out_name = orig_name.replace(".mzML", "_RTaligned.mzML").replace(
                ".mzml", "_RTaligned.mzML"
            )
            st.download_button(
                label=f"⬇️ Download {out_name}",
                data=data,
                file_name=out_name,
                mime="application/octet-stream",
            )
    else:
        st.info("No aligned mzML files yet. Click **'Align all non-reference runs'** above.")


if __name__ == "__main__":
    main()
