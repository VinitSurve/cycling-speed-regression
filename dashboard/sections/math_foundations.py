"""Page 3: Mathematical Foundations — comprehensive 27-topic viva walkthrough."""

from __future__ import annotations

import streamlit as st

from components import render_banner, render_callout
from data_loader import (
    load_dataset,
    load_final_model,
    load_math_diagnostics,
    load_model_comparison,
    load_test_predictions,
    load_training_history,
)
from math_topics_part1 import get_part1_topics
from math_topics_part2 import get_part2_topics


def _render_topic_card(topic: dict, expanded: bool = False) -> None:
    """Render all 10 required viva subsections cleanly inside an expandable card."""
    title = f"{topic['id']}. {topic['title']}  —  [{topic['category']}]"
    with st.expander(title, expanded=expanded):
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.markdown(f"**1. Simple Definition**\n\n{topic['definition']}")
        with c2:
            st.markdown(f"**2. Why Used in This Project**\n\n{topic['why_used']}")

        st.markdown("**3. Mathematical Formula**")
        st.latex(topic["formula"])

        st.markdown("**4. Symbol Breakdown**")
        sym_lines = "\n".join(f"- `{sym}`: {desc}" for sym, desc in topic["symbols"])
        st.markdown(sym_lines)

        c3, c4 = st.columns(2, gap="medium")
        with c3:
            st.markdown("**5. Relevant NumPy Implementation**")
            st.code(topic["numpy_code"], language="python")
        with c4:
            st.markdown("**6. Step-by-Step Example (Actual Project Data)**")
            st.markdown(topic["step_example"])
            st.markdown("**7. Actual Result From Frozen Implementation**")
            st.success(topic["actual_result"])

        st.markdown(f"**8. Interpretation of Result**\n\n{topic['interpretation']}")

        render_callout(
            "9. What to Speak During External Viva",
            topic["viva_script"],
            variant="viva",
        )

        st.markdown("**10. Common Examiner Viva Questions**")
        for q, a in topic["qa"]:
            st.markdown(f"- **Q:** *{q}*\n  - **A:** {a}")


def render() -> None:
    """Render the interactive Mathematical Foundations page."""
    df = load_dataset()
    fm = load_final_model()
    diag = load_math_diagnostics()
    comp = load_model_comparison()
    hist = load_training_history()
    test_preds = load_test_predictions()

    topics = get_part1_topics(df, fm, diag) + get_part2_topics(df, fm, diag, comp, hist, test_preds)

    render_banner(
        "Maths Explained · 27 Audited Concepts",
        "Mathematical Foundations (From-Scratch NumPy Derivations)",
        "Select any topic for live viva explanation or filter by mathematical module. Every example uses actual frozen project numbers.",
    )

    categories = ["All Topics (27)"] + list(dict.fromkeys(t["category"] for t in topics))
    f1, f2, f3 = st.columns([1.2, 1.4, 0.8])
    sel_cat = f1.selectbox("Filter by Module", categories)
    search_kw = f2.text_input("Search Keyword (e.g., SVD, rank, decay, entropy)", "")
    expand_mode = f3.checkbox("Expand matching cards", value=False)

    filtered = topics
    if sel_cat != "All Topics (27)":
        filtered = [t for t in filtered if t["category"] == sel_cat]
    if search_kw.strip():
        kw = search_kw.strip().lower()
        filtered = [
            t
            for t in filtered
            if kw in t["title"].lower()
            or kw in t["definition"].lower()
            or kw in t["actual_result"].lower()
            or kw in t["interpretation"].lower()
        ]

    # Single-topic quick focus dropdown for live viva jumping
    topic_names = ["Browse Filtered List Below"] + [f"{t['id']}. {t['title']}" for t in topics]
    quick_jump = st.selectbox("Quick Examiner Jump (Auto-Expands Selected Concept)", topic_names)

    if quick_jump != "Browse Filtered List Below":
        sel_id = int(quick_jump.split(".", 1)[0])
        chosen = next(t for t in topics if t["id"] == sel_id)
        st.caption(f"Focused view for Concept #{chosen['id']}: **{chosen['title']}**")
        _render_topic_card(chosen, expanded=True)
    else:
        st.caption(f"Showing **{len(filtered)}** of **27** mathematical topics.")
        if not filtered:
            st.warning("No mathematical topics match your filter/search criteria.")
        for idx, topic in enumerate(filtered):
            _render_topic_card(topic, expanded=expand_mode or (len(filtered) == 1) or (idx == 0 and sel_cat != "All Topics (27)"))
