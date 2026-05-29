
import io
import zipfile
import pandas as pd
import streamlit as st
import plotly.express as px

# ============================================================
# Core Reference Data
# ============================================================

LIPID_CLASSES = pd.DataFrame({
    'class': [
        'Sphingolipids', 'Sphingolipids', 'Sphingolipids', 'Sphingolipids', 'Sphingolipids', 'Sphingolipids',
        'Phospholipids', 'Phospholipids', 'Phospholipids', 'Phospholipids', 'Phospholipids', 'Phospholipids',
        'Phospholipids', 'Phospholipids', 'Phospholipids', 'Phospholipids',
        'Glycerides', 'Glycerides'
    ],
    'subclass': [
        'SM', 'CER', 'Hex1Cer', 'Hex2Cer', 'LGB3', 'HexSph',
        'LPC', 'LPE', 'LPG', 'LPI', 'LPS', 'PC', 'PE', 'PG', 'PI', 'PS',
        'TAG', 'DAG'
    ]
})

# ============================================================
# Helper Functions
# ============================================================

def process_lipidomics_data(is_mapping_df, is_conc_df, raw_df):
    """
    Replicates the R tidyr/dplyr pipeline to calculate concentrations
    and generate summary matrices.
    """
    # 1. Merge IS Mapping and Concentration
    is_info = pd.merge(
        is_mapping_df.drop_duplicates(), 
        is_conc_df.drop_duplicates(), 
        on='IS_Compound_ID'
    )

    # 2. Extract targets and merge with IS information
    targets_df = pd.merge(
        is_info, 
        raw_df.drop_duplicates(), 
        left_on='Compound_ID', 
        right_on='Component Name'
    )

    # 3. Extract IS areas from the raw data
    is_areas = raw_df[['Sample Name', 'Component Name', 'Area']].drop_duplicates()
    is_areas = is_areas.rename(columns={'Component Name': 'IS_Compound_ID', 'Area': 'IS_Area'})

    # 4. Self-join to align Target Areas with their corresponding IS Areas
    merged_df = pd.merge(
        targets_df, 
        is_areas, 
        on=['Sample Name', 'IS_Compound_ID']
    )

    # 5. Calculate Absolute Concentration
    # conc = (Area_target / Area_IS) * IS_Concentration
    merged_df['Area'] = pd.to_numeric(merged_df['Area'], errors='coerce')
    merged_df['IS_Area'] = pd.to_numeric(merged_df['IS_Area'], errors='coerce')
    merged_df['IS_Concentration (pmol/ul)'] = pd.to_numeric(merged_df['IS_Concentration (pmol/ul)'], errors='coerce')

    merged_df['concentration'] = (merged_df['Area'] / merged_df['IS_Area']) * merged_df['IS_Concentration (pmol/ul)']

    # --------------------------------------------------------
    # Aggregations
    # --------------------------------------------------------
    
    # A. Analyte Summary
    analyte_long = merged_df[['Sample Name', 'Compound_ID', 'concentration']].dropna(subset=['concentration'])
    analyte_summary = analyte_long.pivot_table(
        index='Compound_ID', 
        columns='Sample Name', 
        values='concentration', 
        aggfunc='first'
    ).reset_index()

    # B. Subgroup Summary
    subgroup_long = merged_df.groupby(['Sample Name', 'Component Group Name'], as_index=False)['concentration'].sum()
    subgroup_summary = subgroup_long.pivot_table(
        index='Component Group Name', 
        columns='Sample Name', 
        values='concentration',
        aggfunc='first'
    ).reset_index()

    # C. Group Summary
    group_merged = pd.merge(
        merged_df, 
        LIPID_CLASSES, 
        left_on='Component Group Name', 
        right_on='subclass'
    )
    group_long = group_merged.groupby(['Sample Name', 'class'], as_index=False)['concentration'].sum()
    group_summary = group_long.pivot_table(
        index='class', 
        columns='Sample Name', 
        values='concentration',
        aggfunc='first'
    ).reset_index()

    return {
        "analyte_summary": analyte_summary,
        "subgroup_summary": subgroup_summary,
        "group_summary": group_summary,
        "subgroup_long": subgroup_long,
        "group_long": group_long
    }

def create_zip_archive(results_dict, filename_prefix):
    """Packages the dataframes into a downloadable zip file of TSVs."""
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            f"{filename_prefix}-analyte_summary.tsv", 
            results_dict["analyte_summary"].to_csv(sep="\t", index=False)
        )
        zf.writestr(
            f"{filename_prefix}-analyte_subGroup_summary.tsv", 
            results_dict["subgroup_summary"].to_csv(sep="\t", index=False)
        )
        zf.writestr(
            f"{filename_prefix}-analyte_Group_summary.tsv", 
            results_dict["group_summary"].to_csv(sep="\t", index=False)
        )
    return zip_buffer.getvalue()


# ============================================================
# Main App
# ============================================================

def main():
    st.title("Absolute Quantification and Normalization")
    st.write("Upload your IS mapping, IS concentration, and raw quantitative files to calculate absolute concentrations and generate summary matrices.")

    # Initialize session state variables to prevent app resets
    if "processing_complete" not in st.session_state:
        st.session_state.processing_complete = False
    if "results" not in st.session_state:
        st.session_state.results = None
    if "zip_bytes" not in st.session_state:
        st.session_state.zip_bytes = None
    if "base_filename" not in st.session_state:
        st.session_state.base_filename = "lipidomics_results"

    col1, col2, col3 = st.columns(3)
    with col1:
        is_mapping_file = st.file_uploader("IS Details", type=["xlsx", "xls"])
    with col2:
        is_conc_file = st.file_uploader("IS Concentration", type=["xlsx", "xls"])
    with col3:
        raw_quan_file = st.file_uploader("Quantitative Data", type=["xlsx", "xls"])

    if st.button("Run Processing", type="primary"):
        if not (is_mapping_file and is_conc_file and raw_quan_file):
            st.error("Please upload all three required Excel files.")
            st.stop()

        try:
            is_mapping_df = pd.read_excel(is_mapping_file, sheet_name=0)
            is_conc_df = pd.read_excel(is_conc_file)
            raw_df = pd.read_excel(raw_quan_file, na_values=["N/A", "NA", ""])
            
            st.session_state.base_filename = raw_quan_file.name.rsplit('.', 1)[0]
        except Exception as e:
            st.error(f"Error reading Excel files: {e}")
            st.stop()

        with st.spinner("Processing data..."):
            try:
                results = process_lipidomics_data(is_mapping_df, is_conc_df, raw_df)
                
                # Store results in session state
                st.session_state.results = results
                st.session_state.zip_bytes = create_zip_archive(results, st.session_state.base_filename)
                st.session_state.processing_complete = True
                
            except Exception as e:
                st.error(f"An error occurred during data processing: {e}")
                st.stop()

    # Only render the visualization and download section if processing is complete
    if st.session_state.processing_complete:
        st.success("Processing complete.")
        st.markdown("---")

        st.subheader("Data Distribution Plots")
        
        # Configuration for the Plotly export toolbar
        plot_config = {
            "displayModeBar": True,
            "toImageButtonOptions": {
                "format": "svg", # Exports as SVG. You can change to 'png' and add 'scale': 3 for high-res PNGs.
                "filename": "lipidomics_distribution_plot"
            }
        }
        
        tab1, tab2 = st.tabs(["Group Level", "Subgroup Level"])
        
        with tab1:
            fig_group = px.box(
                st.session_state.results["group_long"], 
                x='class', 
                y='concentration',
                color='class',          # Adds discrete colors per class
                points="outliers",      # Standard boxplot style (removes the "weird" side points)
                title="Concentration Distribution by Lipid Class",
                labels={'class': 'Lipid Class', 'concentration': 'Concentration'}
            )
            fig_group.update_layout(xaxis_tickangle=-45, template="plotly_white", showlegend=False)
            st.plotly_chart(fig_group, use_container_width=True, config=plot_config)
            
        with tab2:
            fig_subgroup = px.box(
                st.session_state.results["subgroup_long"], 
                x='Component Group Name', 
                y='concentration',
                color='Component Group Name', 
                points="outliers", 
                title="Concentration Distribution by Lipid Subclass",
                labels={'Component Group Name': 'Lipid Subclass', 'concentration': 'Concentration'}
            )
            fig_subgroup.update_layout(xaxis_tickangle=-90, template="plotly_white", showlegend=False)
            st.plotly_chart(fig_subgroup, use_container_width=True, config=plot_config)

        st.markdown("---")
        
        st.subheader("Export Results")
        st.write("Download all summary matrices (Analyte, Subgroup, and Group levels) as TSV files packaged in a ZIP archive.")
        
        # Download button now safely references session state
        st.download_button(
            label="Download Summary Tables (ZIP)",
            data=st.session_state.zip_bytes,
            file_name=f"{st.session_state.base_filename}_summaries.zip",
            mime="application/zip",
            use_container_width=True
        )

        with st.expander("Preview Group Summary Matrix"):
            st.dataframe(st.session_state.results["group_summary"], use_container_width=True)
            
        with st.expander("Preview Analyte Summary Matrix"):
            st.dataframe(st.session_state.results["analyte_summary"], use_container_width=True)

if __name__ == "__main__":
    main()