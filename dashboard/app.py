"""Main entry point for the Cycling Speed vs Road Gradient Streamlit Presentation Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from components import inject_academic_css  # noqa: E402
from data_loader import load_final_model, load_validation_summary  # noqa: E402
from sections import (  # noqa: E402
    dataset_explorer,
    math_foundations,
    model_comparison,
    model_training,
    overview,
    prediction_lab,
    visual_analysis,
    viva_prep,
)

PAGES = [
    ("1. Project Overview", overview),
    ("2. Dataset Explorer", dataset_explorer),
    ("3. Mathematical Foundations", math_foundations),
    ("4. Visual Analysis", visual_analysis),
    ("5. Model Training", model_training),
    ("6. Model Comparison", model_comparison),
    ("7. Prediction Lab", prediction_lab),
    ("8. Viva Preparation", viva_prep),
]


def _step_page(delta: int, page_labels: list[str]) -> None:
    """Callback to move Prev/Next cleanly across sidebar navigation."""
    current = st.session_state.get("selected_page", page_labels[0])
    idx = page_labels.index(current) if current in page_labels else 0
    st.session_state["selected_page"] = page_labels[max(0, min(len(page_labels) - 1, idx + delta))]


def main() -> None:
    """Configure Streamlit app and dispatch clean academic sidebar navigation."""
    st.set_page_config(
        page_title="Case Study 33 — Cycling Speed vs Road Gradient",
        page_icon="🚴",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_academic_css()

    page_labels = [name for name, _ in PAGES]
    if "selected_page" not in st.session_state:
        st.session_state["selected_page"] = page_labels[0]

    with st.sidebar:
        st.markdown("## Case Study 33")
        st.caption("Cycling Speed vs Road Gradient · MCA Presentation")
        st.divider()

        selected_label = st.radio(
            "Navigate Presentation Sections",
            page_labels,
            key="selected_page",
        )
        cur_idx = page_labels.index(selected_label)

        nav1, nav2 = st.columns(2)
        nav1.button(
            "← Prev",
            width="stretch",
            disabled=cur_idx == 0,
            on_click=_step_page,
            args=(-1, page_labels),
        )
        nav2.button(
            "Next →",
            width="stretch",
            disabled=cur_idx == len(PAGES) - 1,
            on_click=_step_page,
            args=(1, page_labels),
        )

        st.divider()
        fm = load_final_model()
        val = load_validation_summary()
        st.markdown("**Audited Snapshot (Read-Only)**")
        st.markdown(
            f"- Dataset: `{val['counts']['total']}` (`{val['counts']['real']}` real / `{val['counts']['synthetic']}` synth)\n"
            f"- Split: `{val['counts']['train_total']}` train / `{val['counts']['test_real_only']}` real test\n"
            f"- Final Model: `{fm['model']}`\n"
            f"- Test R²: `{fm['test_metrics']['R2']:.4f}` | RMSE: `{fm['test_metrics']['RMSE']:.2f} km/h`\n"
            f"- Audit Status: `{val['status']}`"
        )

    active_page = PAGES[cur_idx][1]
    active_page.render()


if __name__ == "__main__":
    main()
