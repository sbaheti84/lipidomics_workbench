import streamlit as st
import pandas as pd
import numpy as np


def _clean_text_series(s: pd.Series) -> pd.Series:
    return s.astype(str).fillna("").str.strip()


def _clean_is_value(x):
    """Convert NA-ish strings to None."""
    if x is None:
        return None
    x = str(x).strip()
    if x.lower() in {"na", "n/a", "nan", ""}:
        return None
    return x


def main():
    pd.options.display.float_format = "{:.10f}".format

    skyline_file = st.file_uploader("Upload Skyline results (.csv)", type=["csv"], key="skyline_csv")
    mapping_file = st.file_uploader("Upload Target–IS mapping (.csv)", type=["csv"], key="mapping_csv")

    if not skyline_file or not mapping_file:
        st.info("Upload both files to continue.")
        return

    # -----------------------------
    # Read input files
    # -----------------------------
    try:
        sky = pd.read_csv(skyline_file)
    except Exception as e:
        st.error(f"Failed to read Skyline CSV: {e}")
        return

    try:
        mapdf = pd.read_csv(mapping_file)
    except Exception as e:
        st.error(f"Failed to read mapping CSV: {e}")
        return

    # Strip column names
    sky.columns = sky.columns.str.strip()
    mapdf.columns = mapdf.columns.str.strip()

    # -----------------------------
    # Validate required columns (MINIMAL)
    # -----------------------------
    required_cols = ["Molecule", "Replicate Name", "Area"]
    missing = [c for c in required_cols if c not in sky.columns]
    if missing:
        st.error(f"Skyline file missing required columns: {missing}")
        st.stop()

    map_required = ["Species name", "IS"]
    map_missing = [c for c in map_required if c not in mapdf.columns]
    if map_missing:
        st.error(f"Mapping file missing required columns: {map_missing}")
        st.stop()

    # -----------------------------
    # Clean mapping
    # -----------------------------
    mapdf["Species name"] = _clean_text_series(mapdf["Species name"])
    mapdf["IS"] = mapdf["IS"].apply(_clean_is_value)
    mapping = dict(zip(mapdf["Species name"], mapdf["IS"]))  # target -> IS (or None)

    # -----------------------------
    # Clean Skyline fields
    # -----------------------------
    sky["Molecule"] = _clean_text_series(sky["Molecule"])
    sky["Replicate Name"] = _clean_text_series(sky["Replicate Name"])
    sky["Area"] = pd.to_numeric(sky["Area"], errors="coerce").fillna(0.0)

    # -----------------------------
    # Collapse Skyline to precursor-agnostic totals:
    # (Molecule, Replicate) -> sum(Area)
    # -----------------------------
    mol_rep_area = (
        sky.groupby(["Molecule", "Replicate Name"], as_index=False)["Area"]
        .sum()
        .rename(columns={"Area": "Raw_Area", "Replicate Name": "Replicate"})
    )

    # Build quick lookup: (molecule, rep) -> area
    area_lookup = {
        (r["Molecule"], r["Replicate"]): float(r["Raw_Area"])
        for _, r in mol_rep_area.iterrows()
    }

    # -----------------------------
    # Normalize using mapping only
    # -----------------------------
    norm_rows = []
    issues = []

    molecules = sorted(mol_rep_area["Molecule"].unique().tolist())
    reps = sorted(mol_rep_area["Replicate"].unique().tolist())

    # Only normalize molecules present in Skyline
    for mol in molecules:
        is_mol = mapping.get(mol, None)  # None means "no mapping / treat as not normalized"

        for rep in reps:
            mol_area = area_lookup.get((mol, rep), 0.0)

            if is_mol is None:
                # no mapping: keep raw
                is_area = np.nan
                norm_val = mol_area
            else:
                is_area = area_lookup.get((is_mol, rep), 0.0)
                if is_area > 0:
                    norm_val = mol_area / is_area
                else:
                    norm_val = mol_area
                    issues.append((mol, is_mol, rep, "IS missing in this replicate (or IS area = 0)"))

            norm_rows.append([mol, rep, mol_area, is_mol if is_mol else "", is_area, norm_val])

    norm_df = pd.DataFrame(
        norm_rows,
        columns=["Molecule", "Replicate", "Raw_Area", "IS_Molecule", "IS_Area", "Normalized_Area"]
    )

    # Wide output
    out_wide = norm_df.pivot_table(
        index="Molecule",
        columns="Replicate",
        values="Normalized_Area",
        aggfunc="first"
    ).reset_index()

    st.subheader("📊 Normalized Output (mapping-only)")
    st.dataframe(out_wide, use_container_width=True)

    with st.expander("🔍 Debug view (Raw / IS / Normalized)"):
        st.dataframe(norm_df.sort_values(["Molecule", "Replicate"]), use_container_width=True)

    with st.expander("🧩 Mapping checks"):
        mapped_targets = set(mapping.keys())
        skyline_mols = set(molecules)

        in_map_not_in_sky = sorted(mapped_targets - skyline_mols)
        st.write(f"Targets in mapping but NOT in Skyline: {len(in_map_not_in_sky)}")
        if in_map_not_in_sky:
            st.write(in_map_not_in_sky[:100])

        # also check IS molecules exist
        is_set = set([v for v in mapping.values() if v])
        missing_is = sorted(is_set - skyline_mols)
        st.write(f"IS molecules in mapping but NOT in Skyline: {len(missing_is)}")
        if missing_is:
            st.write(missing_is[:100])

    if issues:
        st.subheader("⚠️ Issues found")
        st.dataframe(
            pd.DataFrame(issues, columns=["Molecule", "Expected_IS", "Replicate", "Reason"]),
            use_container_width=True
        )

    # Downloads
    st.download_button(
        "⬇️ Download normalized (wide)",
        data=out_wide.to_csv(index=False).encode("utf-8"),
        file_name="normalized_wide.csv",
        mime="text/csv",
    )
    st.download_button(
        "⬇️ Download normalized (long, debug)",
        data=norm_df.to_csv(index=False).encode("utf-8"),
        file_name="normalized_long_debug.csv",
        mime="text/csv",
    )
