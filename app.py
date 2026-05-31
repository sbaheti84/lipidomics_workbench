#!/usr/bin/env python3

"""
Lipidomics Workbench Tools Launcher
-----------------------------------
Modular Streamlit entrypoint for:
 - RT Alignment from Skyline Table
 - Skyline Normalization
"""

import os
import sys
import importlib
import importlib.util
import traceback
import streamlit as st


# ==============================================================
# PyInstaller Compatibility Layer for Standalone Builds
# ==============================================================
def get_resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller """
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except AttributeError:
        base_path = os.path.dirname(os.path.abspath(__file__))

    return os.path.normpath(os.path.join(base_path, relative_path))


# Establish the correct runtime context directory
current_dir = get_resource_path("")

if current_dir not in sys.path:
    sys.path.insert(0, current_dir)


# ==============================================================
# CONFIGURATION
# ==============================================================
APP_MODULES = {
    "RT Alignment": {
        "module": "rt_v7_tg",
        "desc": "Align retention times using Skyline RT table and export corrected mzML.",
        "category": "Alignment Tools",
    },
    "Skyline Normalization": {
        "module": "Skyline_Normalization_mapping_only",
        "desc": "Normalize intensity values across Skyline exports.",
        "category": "Data Processing",
    },
    "Lipidomics Target IS Normalizer": {
        "module": "Lipidomics_Target-IS_Normalizer",
        "desc": "Normalize lipidomics data using internal standards.",
        "category": "Data Processing",
    }
}


# ==============================================================
# PAGE SETUP
# ==============================================================
st.set_page_config(
    page_title="Lipidomics Workbench | Mayo Clinic",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}
    .block-container {padding-top: 2rem; max-width: 1400px;}

    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 12px !important;
        border: 1px solid #e0e6ed !important;
        background-color: #ffffff;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02), 0 4px 12px rgba(0,0,0,0.04) !important;
        transition: all 0.25s cubic-bezier(0.25,0.8,0.25,1) !important;
        padding: 10px !important;
    }

    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        box-shadow: 0 4px 8px rgba(0,0,0,0.05), 0 12px 24px rgba(0,90,156,0.1) !important;
        transform: translateY(-4px);
        border-color: #005a9c !important;
    }

    h1 {
        font-weight: 700 !important;
        letter-spacing: -0.5px !important;
    }

    h3 {
        color: #202124 !important;
        font-weight: 600 !important;
        margin-bottom: 0.5rem !important;
    }

    h4 {
        color: #005a9c !important;
        font-weight: 600 !important;
        margin-bottom: 0.2rem !important;
    }

    .card-text {
        color: #5f6368 !important;
        font-size: 0.95rem;
        line-height: 1.4;
        margin-bottom: 15px;
    }

    [data-testid="stSidebar"] {
        background-color: #f8f9fa;
        border-right: 1px solid #e0e6ed;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================
# SESSION STATE
# ==============================================================
if "current_app" not in st.session_state:
    st.session_state.current_app = "-- Select an app --"


def update_app_from_sidebar():
    st.session_state.current_app = st.session_state.sidebar_nav


def launch_app(app_name):
    st.session_state.current_app = app_name


# ==============================================================
# SAFE MODULE LOADER
# ==============================================================
def load_module_safely(module_name: str):
    """
    Load <module_name>.py dynamically from the execution root directory.
    This architecture natively supports unpacking in PyInstaller deployment environments.
    """
    module_file = get_resource_path(f"{module_name}.py")

    if not os.path.exists(module_file):
        raise FileNotFoundError(
            f"Could not find expected file:\n{module_file}\n\n"
            f"Files found in app directory:\n{os.listdir(current_dir)}"
        )

    if module_name in sys.modules:
        del sys.modules[module_name]

    spec = importlib.util.spec_from_file_location(module_name, module_file)

    if spec is None or spec.loader is None:
        raise ImportError(f"Could not build import spec for: {module_file}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module

    try:
        spec.loader.exec_module(module)
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            f"While loading '{module_name}.py', Python could not import: '{e.name}'. "
            f"The file exists, but one dependency/module is missing."
        ) from e

    return module


# ==============================================================
# SIDEBAR
# ==============================================================
# Logo checks evaluate safely without breaking when assets directory is absent
logo_path = get_resource_path(os.path.join("assets", "logo.png"))
if os.path.exists(logo_path):
    st.sidebar.image(logo_path, width=160)

logo_path2 = get_resource_path(os.path.join("assets", "pandeylab_logo.png"))
if os.path.exists(logo_path2):
    st.sidebar.image(logo_path2, width=160)

st.sidebar.title("Workbench Menu")

nav_options = ["-- Select an app --"] + list(APP_MODULES.keys())

if st.session_state.current_app not in nav_options:
    st.session_state.current_app = "-- Select an app --"

current_index = nav_options.index(st.session_state.current_app)

st.sidebar.selectbox(
    "Navigation",
    options=nav_options,
    index=current_index,
    key="sidebar_nav",
    on_change=update_app_from_sidebar,
)

st.sidebar.markdown("---")

# Reset & Clear Cache block
if st.sidebar.button("🔄 Reset App & Clear Cache", use_container_width=True):
    st.cache_data.clear()
    st.cache_resource.clear()
    
    for key in list(st.session_state.keys()):
        del st.session_state[key]
        
    st.rerun()
    
# ==============================================================
# MAIN APP ROUTING
# ==============================================================
if st.session_state.current_app == "-- Select an app --":

    st.markdown(
        "<h1 style='text-align: center; color: #005a9c; margin-bottom: 0px;'>"
        "Lipidomics Data Explorer Workbench</h1>",
        unsafe_allow_html=True,
    )

    st.markdown(
        "<p style='text-align: center; font-size: 1.15em; color: #5f6368; "
        "margin-top: 8px; font-weight: 400;'>"
        "An integrated analytical suite for lipidomics alignment and normalization."
        "</p>",
        unsafe_allow_html=True,
    )

    st.markdown("<br><br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")

    def render_category_cards(column, category_name):
        with column:
            st.markdown(f"### {category_name}")

            for app_name, info in APP_MODULES.items():
                if info["category"] == category_name:
                    with st.container(border=True):
                        st.markdown(f"#### {app_name}")
                        st.markdown(
                            f"<p class='card-text'>{info['desc']}</p>",
                            unsafe_allow_html=True,
                        )
                        st.button(
                            "Open Application",
                            key=f"btn_{app_name}",
                            use_container_width=True,
                            on_click=launch_app,
                            args=(app_name,),
                        )

    render_category_cards(col1, "Alignment Tools")
    render_category_cards(col2, "Data Processing")

    st.markdown(
        "<br><hr style='margin-top: 40px; border-color: #e0e6ed;'>",
        unsafe_allow_html=True,
    )

    st.markdown(
        "<p style='text-align: center; font-size: 0.85em; color: #9aa0a6;'>"
        "Developed and maintained by the Mayo Clinic Bioinformatics Core • Version 1.0"
        "</p>",
        unsafe_allow_html=True,
    )

else:
    app_choice = st.session_state.current_app
    app_meta = APP_MODULES[app_choice]
    module_name = app_meta["module"]
    expected_module_path = get_resource_path(f"{module_name}.py")

    col1, col2 = st.columns([0.85, 0.15])

    with col1:
        st.markdown(
            f"<h2 style='color: #005a9c; margin-bottom: 0;'>{app_choice}</h2>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<p style='color: #5f6368; font-size: 1.1em;'>{app_meta['desc']}</p>",
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        st.button(
            "Back to Dashboard",
            on_click=launch_app,
            args=("-- Select an app --",),
            use_container_width=True,
        )

    st.markdown(
        "<hr style='margin-top: 0; margin-bottom: 30px; border-color: #e0e6ed;'>",
        unsafe_allow_html=True,
    )

    try:
        if not os.path.exists(expected_module_path):
            st.error(f"Could not find module file: {expected_module_path}")
            st.info("Make sure the Python file is bundled in your PyInstaller specifications.")
            st.stop()

        app_module = load_module_safely(module_name)

        if hasattr(app_module, "main") and callable(app_module.main):
            app_module.main()
        else:
            st.error(f"Module '{module_name}.py' does not define a callable main() function.")

    except FileNotFoundError as e:
        st.error("Module file not found inside runtime folder.")
        st.code(str(e))

    except ModuleNotFoundError as e:
        st.error("A required Python package or internal module is missing.")
        st.exception(e)
        st.info(
            "The app file exists, but one of its imports failed. "
            "Check the missing module name in the traceback above."
        )

    except ImportError as e:
        st.error("Import error while loading the selected app.")
        st.exception(e)

    except Exception as e:
        st.error("Unexpected error while loading or running the selected app.")
        st.exception(e)

        with st.expander("Full traceback"):
            st.code(traceback.format_exc())