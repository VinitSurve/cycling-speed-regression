"""Page 4: Visual Analysis — all 12 audited plots with interpretations."""

from __future__ import annotations

import streamlit as st

from components import render_banner, render_callout
from data_loader import get_figure_catalog


def render() -> None:
    """Render all 12 existing project visualizations with curated explanations."""
    catalog = get_figure_catalog()

    render_banner(
        "Audited Visualizations · 12 Frozen Figures",
        "Visual Analysis Gallery (reports/figures/)",
        "Every figure rendered directly from frozen project runs with verified statistical interpretations.",
    )

    c1, c2 = st.columns([2, 1])
    categories = ["All Categories (12)"] + list(dict.fromkeys(item["category"] for item in catalog))
    sel_cat = c1.selectbox("Filter by Theme", categories)
    layout_mode = c2.radio("Gallery Layout", ["1-Column Detail", "2-Column Grid"], horizontal=True)

    items = catalog if sel_cat == "All Categories (12)" else [x for x in catalog if x["category"] == sel_cat]
    st.caption(f"Displaying **{len(items)}** verified figure(s) from `reports/figures/`.")

    if layout_mode == "1-Column Detail":
        for idx, item in enumerate(items, start=1):
            st.markdown(f"#### Figure {idx}: {item['title']}")
            st.caption(f"Category: `{item['category']}` · Source File: `reports/figures/{item['filename']}`")
            st.image(str(item["path"]), width="stretch")
            st.info(item["caption"])
            st.divider()
    else:
        for i in range(0, len(items), 2):
            cols = st.columns(2, gap="medium")
            for col, offset in zip(cols, (0, 1)):
                if i + offset < len(items):
                    item = items[i + offset]
                    with col:
                        st.markdown(f"**{i + offset + 1}. {item['title']}**")
                        st.image(str(item["path"]), width="stretch")
                        st.caption(f"`{item['filename']}` — {item['caption']}")

    render_callout(
        "Technical Audit Note on Frozen Figures",
        "All charts are displayed directly from the frozen pipeline without modification. "
        "As noted during verification: (1) <code>regression_plane.png</code> renders the fitted OLS surface as the semi-transparent green plane without a separate legend swatch, and "
        "(2) <code>actual_vs_predicted.png</code> preserves the unclipped negative extrapolated prediction (<code>-8.7656 km/h</code>) for steep climb <code>OBS_0005</code> (+14.1801%).",
        variant="warn",
    )
