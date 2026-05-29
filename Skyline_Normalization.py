import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(layout="wide")
#st.title("🧬 Skyline Normalization App")

#st.markdown(
#    "Upload Skyline results CSV and a Target–IS mapping CSV. "
#    "Normalization is replicate-aware, precursor-only, and uses IS rows only."
#)
def main():
    # Show more digits
    pd.options.display.float_format = "{:.10f}".format

    # --- File uploads ---
    skyline_file = st.file_uploader("Upload Skyline results (.csv)", type=["csv"])
    mapping_file = st.file_uploader("Upload Target–IS mapping (.csv)", type=["csv"])

    if skyline_file and mapping_file:
        # Read input files
        sky = pd.read_csv(skyline_file)
        mapdf = pd.read_csv(mapping_file)

        # Strip column names
        sky.columns = sky.columns.str.strip()
        mapdf.columns = mapdf.columns.str.strip()

        # Clean mapping
        mapdf["Species name"] = mapdf["Species name"].astype(str).str.strip()
        mapdf["IS"] = mapdf["IS"].astype(str).str.strip()
        mapping = dict(zip(mapdf["Species name"], mapdf["IS"]))

        # Required columns
        required_cols = [
            "Molecule", "Molecule List Name", "Replicate Name",
            "Fragment Ion", "Precursor Adduct", "Precursor Charge", "Area"
        ]
        if not all(c in sky.columns for c in required_cols):
            st.error(f"Skyline file missing required columns: {required_cols}")
            st.stop()

        # Standardize values
        for c in ["Molecule", "Molecule List Name", "Replicate Name", "Fragment Ion", "Precursor Adduct"]:
            sky[c] = sky[c].astype(str).str.strip()

        sky["Precursor Charge"] = pd.to_numeric(sky["Precursor Charge"], errors="coerce")
        sky["Area"] = pd.to_numeric(sky["Area"], errors="coerce").fillna(0.0)

        # Keep only precursor rows
        sky_prec = sky[sky["Fragment Ion"].str.lower() == "precursor"].copy()

        # Assume adduct = [M+NH4], charge = 1
        sky_prec = sky_prec[
            (sky_prec["Precursor Adduct"] == "[M+NH4]") &
            (sky_prec["Precursor Charge"] == 1)
        ]

        norm_data = []
        warnings = []

        for mol in sky_prec["Molecule"].unique():
            mol_rows = sky_prec[sky_prec["Molecule"] == mol]
            is_target = mapping.get(mol, None)

            for rep in mol_rows["Replicate Name"].unique():
                mol_area = mol_rows.loc[mol_rows["Replicate Name"] == rep, "Area"].sum()

                if is_target and is_target.lower() != "nan":
                    # IS must come from Molecule List Name == IS
                    is_area = sky_prec.loc[
                        (sky_prec["Molecule"] == is_target) &
                        (sky_prec["Molecule List Name"] == "IS") &
                        (sky_prec["Replicate Name"] == rep),
                        "Area"
                    ].sum()

                    if is_area > 0:
                        norm_val = mol_area / is_area
                    else:
                        norm_val = mol_area
                        warnings.append((mol, is_target, rep, "IS not found"))
                else:
                    # For IS molecules themselves → keep raw
                    is_area = np.nan
                    norm_val = mol_area

                norm_data.append([mol, rep, mol_area, is_target, is_area, norm_val])

        # Build DataFrame
        norm_df = pd.DataFrame(norm_data, columns=[
            "Molecule", "Replicate", "Raw_Area", "IS_Molecule", "IS_Area", "Normalized_Area"
        ])

        # Wide format for quick view
        out_wide = norm_df.pivot_table(
            index="Molecule", columns="Replicate", values="Normalized_Area"
        ).reset_index()

        st.subheader("📊 Normalized Data (precursor-only, IS rows only)")
        st.dataframe(out_wide, use_container_width=True)

        # Debug view with IS_Area
        with st.expander("🔍 Debug view (Raw, IS, Normalized)"):
            st.dataframe(norm_df.sort_values(["Molecule", "Replicate"]), use_container_width=True)

        # Warnings
        if warnings:
            warn_df = pd.DataFrame(warnings, columns=["Molecule", "Expected_IS", "Replicate", "Reason"])
            st.subheader("⚠️ Issues found")
            st.dataframe(warn_df, use_container_width=True)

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

if __name__ == "__main__":
    main()