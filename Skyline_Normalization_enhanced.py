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
    # NOTE: Do NOT call st.set_page_config() here because your launcher already does it.

    pd.options.display.float_format = "{:.10f}".format

    #st.subheader("📐 Skyline Normalization (Precursor-only)")
    #st.caption("Normalize each target by its assigned IS (using IS rows only).")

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
    # Validate required columns
    # -----------------------------
    required_cols = [
        "Molecule", "Molecule List Name", "Replicate Name",
        "Fragment Ion", "Precursor Adduct", "Precursor Charge", "Area"
    ]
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
    mapping = dict(zip(mapdf["Species name"], mapdf["IS"]))

    # -----------------------------
    # Clean Skyline fields
    # -----------------------------
    for c in ["Molecule", "Molecule List Name", "Replicate Name", "Fragment Ion", "Precursor Adduct"]:
        sky[c] = _clean_text_series(sky[c])

    sky["Precursor Charge"] = pd.to_numeric(sky["Precursor Charge"], errors="coerce")
    sky["Area"] = pd.to_numeric(sky["Area"], errors="coerce").fillna(0.0)

    # -----------------------------
    # Precursor-only rows (robust)
    # -----------------------------
    frag_raw = sky["Fragment Ion"].fillna("").astype(str).str.strip()
    frag_lc = frag_raw.str.lower()

    # Skyline sometimes uses:
    #  - "Precursor"
    #  - "precursor"
    #  - "precursor (something)"
    #  - or blanks
    is_precursor = frag_lc.eq("") | frag_lc.str.contains("precursor", na=False)

    sky_prec = sky[is_precursor].copy()

    # If still empty, don't crash — let user decide
    if sky_prec.empty:
        st.error("No rows matched precursor detection from 'Fragment Ion'.")
        st.write("Top Fragment Ion values (helpful):")
        st.write(sky["Fragment Ion"].value_counts().head(30))

        # Optional: user selects which Fragment Ion values to treat as 'precursor'
        frag_vals = sorted(sky["Fragment Ion"].dropna().astype(str).str.strip().unique().tolist())
        pick = st.multiselect(
            "Select Fragment Ion values to use (if Skyline doesn't label precursor as 'precursor')",
            options=frag_vals,
            default=[]
        )
        if not pick:
            st.stop()

        sky_prec = sky[sky["Fragment Ion"].astype(str).str.strip().isin(pick)].copy()

    # -----------------------------
    # Diagnostics
    # -----------------------------
    with st.expander("🧪 Diagnostics (what Skyline contains)"):
        st.write("Total Skyline rows:", len(sky))
        st.write("Precursor-like rows:", len(sky_prec))
        st.write("Top 'Fragment Ion' values:", sky["Fragment Ion"].value_counts().head(15))
        st.write("Unique Precursor Adduct values:", sorted(sky_prec["Precursor Adduct"].dropna().unique().tolist()))
        st.write("Unique Precursor Charge values:", sorted(sky_prec["Precursor Charge"].dropna().unique().tolist()))
        st.write("Unique Molecule List Name values:", sorted(sky_prec["Molecule List Name"].dropna().unique().tolist()))

    # -----------------------------
    # Select Adduct / Charge (prevents empty output)
    # -----------------------------
    adducts = sorted([x for x in sky_prec["Precursor Adduct"].dropna().unique().tolist() if str(x).strip() != ""])
    charges = sorted([x for x in sky_prec["Precursor Charge"].dropna().unique().tolist()])

    if not adducts:
        st.error("No Precursor Adduct values found in precursor rows.")
        st.stop()
    if not charges:
        st.error("No Precursor Charge values found in precursor rows.")
        st.stop()

    # Sensible defaults: prefer [M+H] and charge 1 if present
    default_adducts = ["[M+H]"] if "[M+H]" in adducts else adducts
    default_charges = [1] if 1 in charges else charges

    sel_adducts = st.multiselect("Use precursor adduct(s)", options=adducts, default=default_adducts)
    sel_charges = st.multiselect("Use precursor charge(s)", options=charges, default=default_charges)

    if not sel_adducts or not sel_charges:
        st.warning("Select at least one adduct and one charge.")
        st.stop()

    sky_prec = sky_prec[
        sky_prec["Precursor Adduct"].isin(sel_adducts) &
        sky_prec["Precursor Charge"].isin(sel_charges)
    ].copy()

    st.info(f"Rows after adduct/charge filter: {len(sky_prec)}")
    if sky_prec.empty:
        st.error("No rows left after filtering. Select different adduct/charge values.")
        st.stop()

    # -----------------------------
    # Normalization (replicate-aware)
    # -----------------------------
    norm_data = []
    issues = []

    # Only normalize molecules we see in Skyline after filters
    molecules = sky_prec["Molecule"].dropna().unique().tolist()

    for mol in molecules:
        mol_rows = sky_prec[sky_prec["Molecule"] == mol]
        is_target = mapping.get(mol, None)  # None => unmapped or IS row (N/A)

        reps = mol_rows["Replicate Name"].dropna().unique().tolist()

        for rep in reps:
            mol_area = mol_rows.loc[mol_rows["Replicate Name"] == rep, "Area"].sum()

            if is_target is not None:
                # IS must come ONLY from Molecule List Name == "IS"
                is_area = sky_prec.loc[
                    (sky_prec["Molecule"] == is_target) &
                    (sky_prec["Molecule List Name"].str.strip().str.lower() == "is") &
                    (sky_prec["Replicate Name"] == rep),
                    "Area"
                ].sum()

                if is_area > 0:
                    norm_val = mol_area / is_area
                else:
                    norm_val = mol_area
                    issues.append((mol, is_target, rep, "IS not found (or IS area = 0)"))
            else:
                is_area = np.nan
                norm_val = mol_area

            norm_data.append([
                mol,
                rep,
                mol_area,
                is_target if is_target is not None else "",
                is_area,
                norm_val
            ])

    norm_df = pd.DataFrame(
        norm_data,
        columns=["Molecule", "Replicate", "Raw_Area", "IS_Molecule", "IS_Area", "Normalized_Area"]
    )

    # Wide view
    out_wide = norm_df.pivot_table(
        index="Molecule",
        columns="Replicate",
        values="Normalized_Area",
        aggfunc="first"
    ).reset_index()

    st.subheader("📊 Normalized Output")
    st.dataframe(out_wide, use_container_width=True)

    with st.expander("🔍 Debug view (Raw / IS / Normalized)"):
        st.dataframe(norm_df.sort_values(["Molecule", "Replicate"]), use_container_width=True)

    # Mapping mismatch helper
    with st.expander("🧩 Mapping checks"):
        mapped_targets = set(mapping.keys())
        skyline_mols = set(molecules)

        in_map_not_in_sky = sorted(mapped_targets - skyline_mols)
        in_sky_not_in_map = sorted(skyline_mols - mapped_targets)

        st.write(f"Targets in mapping but NOT in Skyline (after filters): {len(in_map_not_in_sky)}")
        if in_map_not_in_sky:
            st.write(in_map_not_in_sky[:100])

        st.write(f"Molecules in Skyline (after filters) but NOT in mapping: {len(in_sky_not_in_map)}")
        if in_sky_not_in_map:
            st.write(in_sky_not_in_map[:100])

    if issues:
        st.subheader("⚠️ Issues found")
        st.dataframe(pd.DataFrame(issues, columns=["Molecule", "Expected_IS", "Replicate", "Reason"]),
                     use_container_width=True)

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
