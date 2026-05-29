#!/usr/bin/env python3
"""
RT Alignment Workbench
----------------------
Align multiple mzML runs to a chosen reference using TIC-based landmarks
and export RT-corrected mzML files.

Requires:
    pip install streamlit pyteomics scipy plotly matplotlib
"""

import os
import io
import tempfile
from typing import Tuple, Dict, Callable, Optional

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from pyteomics import mzml
from scipy.signal import find_peaks
from scipy.interpolate import UnivariateSpline
import plotly.express as px


# ---------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------
def extract_rt(spec: dict) -> Optional[float]:
    """Safely extract RT from an mzML spectrum dict."""
    try:
        # Typical mzML location
        if "scanList" in spec and spec["scanList"].get("scan"):
            rt = spec["scanList"]["scan"][0].get("scan start time")
            return float(rt) if rt is not None else None
        # Fallback in some mzML exports
        rt = spec.get("scan start time")
        return float(rt) if rt is not None else None
    except Exception:
        return None


def extract_tic_series_from_bytes(
    bytes_data: bytes, max_scans: int = 50000
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Read an mzML from bytes and return arrays of RT and TIC
    for up to `max_scans` scans.
    """
    rts, tics = [], []
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mzML") as tmp:
        tmp.write(bytes_data)
        tmp.flush()
        path = tmp.name

    try:
        for i, spec in enumerate(mzml.read(path)):
            if i >= max_scans:
                break
            rt = extract_rt(spec)
            tic = float(spec.get("total ion current", 0.0))
            if rt is not None:
                rts.append(rt)
                tics.append(tic)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

    return np.array(rts), np.array(tics)


def build_rt_alignment_model(
    ref_rts: np.ndarray,
    ref_tics: np.ndarray,
    samp_rts: np.ndarray,
    samp_tics: np.ndarray,
    prominence_frac: float = 0.05,
    min_peaks: int = 5,
) -> Tuple[Optional[Callable[[float], float]], Dict]:
    """
    Build an RT alignment function mapping sample RT -> reference RT
    using TIC peak landmarks and non-linear spline.

    Returns:
        align_fn(rt) or None, and metadata dict with peaks, counts, etc.
    """
    meta = {
        "n_ref_points": int(ref_rts.size),
        "n_samp_points": int(samp_rts.size),
        "n_ref_peaks": 0,
        "n_samp_peaks": 0,
        "n_used_peaks": 0,
    }

    if ref_rts.size == 0 or samp_rts.size == 0:
        meta["message"] = "No RT points in reference or sample."
        return None, meta

    # Find TIC peaks in both
    ref_prom = ref_tics.max() * prominence_frac if ref_tics.size else 0
    samp_prom = samp_tics.max() * prominence_frac if samp_tics.size else 0

    ref_idx, _ = find_peaks(ref_tics, prominence=ref_prom)
    samp_idx, _ = find_peaks(samp_tics, prominence=samp_prom)

    ref_peaks = ref_rts[ref_idx]
    samp_peaks = samp_rts[samp_idx]

    meta["n_ref_peaks"] = int(ref_peaks.size)
    meta["n_samp_peaks"] = int(samp_peaks.size)

    n = min(ref_peaks.size, samp_peaks.size)
    if n < max(1, min_peaks):
        meta["message"] = (
            f"Insufficient matching peaks: ref={ref_peaks.size}, samp={samp_peaks.size}, used={n}"
        )
        return None, meta

    # Use the first n peaks ordered by RT
    ref_order = np.argsort(ref_peaks)
    samp_order = np.argsort(samp_peaks)
    ref_peaks = ref_peaks[ref_order][:n]
    samp_peaks = samp_peaks[samp_order][:n]

    meta["n_used_peaks"] = int(n)
    meta["ref_peaks"] = ref_peaks
    meta["samp_peaks"] = samp_peaks

    # Different strategies depending on number of peaks
    if n == 1:
        # Simple constant RT shift
        delta = ref_peaks[0] - samp_peaks[0]

        def align_fn(rt, d=delta):
            return rt + d

        meta["model_type"] = "shift"
        meta["shift"] = float(delta)
        return align_fn, meta

    elif n == 2:
        # Linear scaling + shift
        slope = (ref_peaks[1] - ref_peaks[0]) / (samp_peaks[1] - samp_peaks[0] + 1e-12)
        intercept = ref_peaks[0] - slope * samp_peaks[0]

        def align_fn(rt, m=slope, b=intercept):
            return m * rt + b

        meta["model_type"] = "linear"
        meta["slope"] = float(slope)
        meta["intercept"] = float(intercept)
        return align_fn, meta

    else:
        # Non-linear spline fit
        k = min(3, n - 1)
        spline = UnivariateSpline(samp_peaks, ref_peaks, k=k, s=0)

        def align_fn(rt, sp=spline):
            return float(sp(rt))

        meta["model_type"] = f"spline_k{k}"
        return align_fn, meta


def apply_alignment_to_mzml_bytes(
    bytes_data: bytes, align_fn: Callable[[float], float]
) -> bytes:
    """
    Apply RT alignment to an mzML (bytes) and return new mzML bytes.
    """
    # Write uploaded bytes to temp file for reading
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mzML") as tmp:
        tmp.write(bytes_data)
        tmp.flush()
        in_path = tmp.name

    out_buf = io.BytesIO()

    try:
        with mzml.MzMLWriter(out_buf) as writer:
            for spec in mzml.read(in_path):
                rt = extract_rt(spec)
                if rt is not None:
                    new_rt = float(align_fn(rt))
                    # Update RT in both typical and fallback locations
                    if "scanList" in spec and spec["scanList"].get("scan"):
                        spec["scanList"]["scan"][0]["scan start time"] = new_rt
                    else:
                        spec["scan start time"] = new_rt

                writer.write_spectrum(
                    mz_array=spec.get("m/z array"),
                    intensity_array=spec.get("intensity array"),
                    params=spec,
                )
    finally:
        try:
            os.remove(in_path)
        except OSError:
            pass

    out_buf.seek(0)
    return out_buf.getvalue()


# ---------------------------------------------------------
# Streamlit App
# ---------------------------------------------------------
def main():
    try:
        st.set_page_config(
            page_title="RT Alignment Workbench",
            page_icon="⏱️",
            layout="wide",
        )
    except Exception:
        pass

    st.title("⏱️ RT Alignment Workbench")
    st.caption(
        "Align multiple mzML runs to a reference using TIC-based RT landmarks "
        "and export RT-corrected mzML files."
    )

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.header("📂 Data & Parameters")

        uploaded_files = st.file_uploader(
            "Upload mzML files (≥ 2)",
            type=["mzML"],
            accept_multiple_files=True,
        )

        max_scans = st.number_input(
            "Max scans to inspect per file",
            min_value=100,
            max_value=500000,
            value=50000,
            step=1000,
            help="Upper limit on number of spectra to read for TIC/RT profiles.",
        )

        prominence_frac = st.slider(
            "TIC peak prominence (fraction of max)",
            min_value=0.01,
            max_value=0.50,
            value=0.05,
            step=0.01,
            help=(
                "Controls which TIC peaks are used as landmarks. "
                "Higher = fewer, stronger peaks."
            ),
        )

        min_peaks = st.number_input(
            "Minimum peaks required",
            min_value=2,
            max_value=50,
            value=5,
            step=1,
            help="Minimum number of matched TIC peaks to build an alignment model.",
        )

        st.markdown("---")
        st.info(
            "💡 Tip: Use the same preprocessing for all runs (e.g. same filters) "
            "before alignment."
        )

    if not uploaded_files or len(uploaded_files) < 2:
        st.info("Upload at least **2 mzML files** in the sidebar to begin.")
        return

    # Map file name -> bytes
    file_bytes_map: Dict[str, bytes] = {f.name: f.getvalue() for f in uploaded_files}
    file_names = sorted(file_bytes_map.keys())

    # ---------------- Reference selection ----------------
    st.subheader("1️⃣ Select reference run")

    ref_name = st.selectbox("Reference mzML file", file_names, index=0)
    st.caption(f"All other runs will be aligned to: **{ref_name}**")

    # Extract TIC/RT for reference
    with st.spinner(f"Extracting TIC from reference: {ref_name}"):
        ref_rts, ref_tics = extract_tic_series_from_bytes(
            file_bytes_map[ref_name], max_scans=max_scans
        )

    if ref_rts.size == 0:
        st.error("Could not extract RT from reference file. Check mzML contents.")
        return

    # ---------------- Tabs ----------------
    tab1, tab2, tab3 = st.tabs(
        ["📊 Overview", "🔧 Alignment Preview", "💾 Export Aligned mzML"]
    )

    # =================== Tab 1: Overview ===================
    with tab1:
        st.subheader("📊 File Overview & Reference TIC")

        # Summary for all files
        summary_rows = []
        for name in file_names:
            rts, tics = extract_tic_series_from_bytes(
                file_bytes_map[name], max_scans=max_scans
            )
            summary_rows.append(
                {
                    "File": name,
                    "RT min": float(rts.min()) if rts.size else np.nan,
                    "RT max": float(rts.max()) if rts.size else np.nan,
                    "# RT points": int(rts.size),
                }
            )

        import pandas as pd

        st.markdown("### File summary")
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, height=250)

        # Reference TIC plot
        st.markdown("### Reference TIC")
        fig_ref = px.line(
            x=ref_rts,
            y=ref_tics,
            labels={"x": "RT (arbitrary units)", "y": "TIC"},
            title=f"TIC – {ref_name}",
        )
        st.plotly_chart(fig_ref, use_container_width=True)

    # =================== Tab 2: Alignment Preview ===================
    with tab2:
        st.subheader("2️⃣ Alignment Preview")

        target_name = st.selectbox(
            "Select a sample to preview alignment",
            [n for n in file_names if n != ref_name],
        )

        with st.spinner(f"Extracting TIC for sample: {target_name}"):
            samp_rts, samp_tics = extract_tic_series_from_bytes(
                file_bytes_map[target_name], max_scans=max_scans
            )

        if samp_rts.size == 0:
            st.error("Could not extract RT from selected sample.")
        else:
            # Build alignment model
            align_fn, meta = build_rt_alignment_model(
                ref_rts,
                ref_tics,
                samp_rts,
                samp_tics,
                prominence_frac=prominence_frac,
                min_peaks=min_peaks,
            )

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### TIC (Reference vs Sample, unaligned)")
                fig_overlay = px.line(
                    labels={"x": "RT", "y": "TIC"},
                )
                fig_overlay.add_scatter(
                    x=ref_rts,
                    y=ref_tics,
                    name=f"Reference: {ref_name}",
                )
                fig_overlay.add_scatter(
                    x=samp_rts,
                    y=samp_tics,
                    name=f"Sample: {target_name}",
                    opacity=0.7,
                )
                fig_overlay.update_layout(legend_title_text="Run")
                st.plotly_chart(fig_overlay, use_container_width=True)

            with c2:
                st.markdown("#### Landmark mapping (sample → reference)")

                if meta.get("n_used_peaks", 0) == 0 or align_fn is None:
                    st.warning(
                        meta.get(
                            "message",
                            "No valid alignment model could be built with current parameters.",
                        )
                    )
                else:
                    ref_peaks = meta["ref_peaks"]
                    samp_peaks = meta["samp_peaks"]

                    # Scatter: x = sample RT, y = reference RT
                    fig_map = px.scatter(
                        x=samp_peaks,
                        y=ref_peaks,
                        labels={"x": "Sample RT", "y": "Reference RT"},
                        title=f"Landmark mapping ({meta['model_type']})",
                    )
                    fig_map.add_shape(
                        type="line",
                        x0=min(samp_peaks),
                        y0=min(samp_peaks),
                        x1=max(samp_peaks),
                        y1=max(samp_peaks),
                        line=dict(dash="dash"),
                    )
                    st.plotly_chart(fig_map, use_container_width=True)

                    st.markdown("**Model details:**")
                    st.json(
                        {
                            "model_type": meta.get("model_type"),
                            "n_reference_peaks": meta.get("n_ref_peaks"),
                            "n_sample_peaks": meta.get("n_samp_peaks"),
                            "n_peaks_used": meta.get("n_used_peaks"),
                        }
                    )

            # Optional: show example RT correction on grid
            if align_fn is not None:
                st.markdown("#### Example RT correction curve")
                rt_grid = np.linspace(
                    float(samp_rts.min()), float(samp_rts.max()), 200
                )
                aligned_grid = np.array([align_fn(rt) for rt in rt_grid])

                fig_corr, ax_corr = plt.subplots(figsize=(5, 3))
                ax_corr.plot(rt_grid, aligned_grid)
                ax_corr.plot(rt_grid, rt_grid, linestyle="--")
                ax_corr.set_xlabel("Sample RT")
                ax_corr.set_ylabel("Aligned RT (to reference)")
                ax_corr.set_title("RT mapping function")
                st.pyplot(fig_corr)

    # =================== Tab 3: Export Aligned mzML ===================
    with tab3:
        st.subheader("3️⃣ Export RT-aligned mzML files")
        st.write(f"Reference run (unaltered): **{ref_name}**")

        st.markdown(
            "Click the button below to compute alignment models for all non-reference "
            "files and generate RT-corrected mzMLs."
        )

        if "aligned_files" not in st.session_state:
            st.session_state.aligned_files = {}

        if st.button("🚀 Run alignment for all samples"):
            aligned_files = {}
            non_ref_files = [n for n in file_names if n != ref_name]

            progress = st.progress(0.0)
            status = st.empty()

            for i, name in enumerate(non_ref_files, start=1):
                status.text(f"Aligning {name} ...")
                samp_rts, samp_tics = extract_tic_series_from_bytes(
                    file_bytes_map[name], max_scans=max_scans
                )

                align_fn, meta = build_rt_alignment_model(
                    ref_rts,
                    ref_tics,
                    samp_rts,
                    samp_tics,
                    prominence_frac=prominence_frac,
                    min_peaks=min_peaks,
                )

                if align_fn is None:
                    st.warning(
                        f"⚠️ Skipped {name}: could not build alignment model "
                        f"(details: {meta.get('message', 'unknown')})."
                    )
                else:
                    aligned_bytes = apply_alignment_to_mzml_bytes(
                        file_bytes_map[name], align_fn
                    )
                    aligned_files[name] = aligned_bytes

                progress.progress(i / len(non_ref_files))

            st.session_state.aligned_files = aligned_files
            status.text("✅ Alignment complete.")

        if st.session_state.get("aligned_files"):
            st.markdown("### ⬇️ Download RT-aligned mzMLs")
            for orig_name, data in st.session_state.aligned_files.items():
                out_name = orig_name.replace(".mzML", "_aligned.mzML")
                st.download_button(
                    label=f"Download {out_name}",
                    data=data,
                    file_name=out_name,
                    mime="application/octet-stream",
                )
        else:
            st.info("No aligned files available yet. Run the alignment first.")


if __name__ == "__main__":
    main()
