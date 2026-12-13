"""Shared academic styling and reusable UI helper widgets for the Streamlit app."""

from __future__ import annotations

from html import escape
import streamlit as st

ACADEMIC_CSS = """
<style>
  .block-container {
    padding-top: 3.5rem;
    padding-bottom: 2.2rem;
    max-width: 1180px;
  }
  .acad-table-wrap {
    width: 100%;
    margin: 0.45rem 0 0.85rem 0;
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid light-dark(#cbd5e1, rgba(255, 255, 255, 0.16));
    background: light-dark(#ffffff, rgba(255, 255, 255, 0.03));
  }
  table.acad-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.86rem;
    line-height: 1.4;
    font-variant-numeric: tabular-nums;
  }
  table.acad-table thead th {
    background: light-dark(#0f2942, #163a5f);
    color: #ffffff;
    text-align: left;
    padding: 0.5rem 0.65rem;
    font-weight: 600;
    border-bottom: 1px solid light-dark(#0f2942, #2563eb);
  }
  table.acad-table tbody td {
    padding: 0.45rem 0.65rem;
    border-top: 1px solid light-dark(#e2e8f0, rgba(255, 255, 255, 0.10));
    vertical-align: top;
    white-space: normal;
    overflow-wrap: break-word;
    color: light-dark(#1e293b, #e2e8f0);
    background: transparent;
  }
  table.acad-table tbody tr:nth-child(even) td {
    background: light-dark(#f8fafc, rgba(255, 255, 255, 0.04));
  }
  .acad-banner {
    background: linear-gradient(135deg, #0f2942 0%, #1d4e78 100%);
    color: #ffffff;
    padding: 1.15rem 1.45rem;
    border-radius: 10px;
    margin-bottom: 1.1rem;
    border-left: 6px solid #38bdf8;
  }
  .acad-banner .kicker {
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #bae6fd;
    font-weight: 700;
    margin-bottom: 0.25rem;
  }
  .acad-banner h1 {
    margin: 0 0 0.3rem 0;
    font-size: 1.65rem;
    line-height: 1.22;
    color: #ffffff;
  }
  .acad-banner p {
    margin: 0;
    font-size: 0.94rem;
    color: #e2e8f0;
  }
  .acad-box {
    background: light-dark(#f8fafc, rgba(56, 189, 248, 0.09));
    border: 1px solid light-dark(#cbd5e1, rgba(56, 189, 248, 0.26));
    border-left: 4px solid light-dark(#1d5b8f, #38bdf8);
    border-radius: 0 8px 8px 0;
    padding: 0.85rem 1rem;
    margin: 0.65rem 0;
    color: light-dark(#1e293b, #e2e8f0);
  }
  .acad-box.warn {
    background: light-dark(#fffbeb, rgba(245, 158, 11, 0.12));
    border-color: light-dark(#fde68a, rgba(245, 158, 11, 0.32));
    border-left-color: light-dark(#d97706, #fbbf24);
  }
  .acad-box.viva {
    background: light-dark(#ecfdf5, rgba(34, 197, 94, 0.12));
    border-color: light-dark(#bbf7d0, rgba(34, 197, 94, 0.32));
    border-left-color: light-dark(#15803d, #4ade80);
  }
  .acad-box-title {
    font-weight: 700;
    font-size: 0.9rem;
    color: light-dark(#0f2942, #7dd3fc);
    margin-bottom: 0.25rem;
  }
  .acad-box.warn .acad-box-title {
    color: light-dark(#92400e, #fcd34d);
  }
  .acad-box.viva .acad-box-title {
    color: light-dark(#166534, #86efac);
  }
  .acad-box code {
    background: light-dark(#e2e8f0, rgba(255, 255, 255, 0.15));
    color: light-dark(#0f172a, #f8fafc);
    padding: 0.08rem 0.35rem;
    border-radius: 4px;
  }
  .eq-panel {
    background: light-dark(#f8fafc, rgba(255, 255, 255, 0.04));
    border: 1px solid light-dark(#cbd5e1, rgba(255, 255, 255, 0.15));
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0 0.9rem 0;
  }
  div[data-testid="stMetric"] {
    background: light-dark(#f8fafc, rgba(255, 255, 255, 0.05));
    border: 1px solid light-dark(#d6dfe8, rgba(255, 255, 255, 0.15));
    border-top: 3px solid light-dark(#1d5b8f, #38bdf8);
    border-radius: 8px;
    padding: 0.7rem 0.85rem;
  }
  div[data-testid="stMetricValue"] {
    font-size: 1.55rem !important;
  }
  [data-testid="stCode"] pre,
  [data-testid="stCode"] code {
    white-space: pre-wrap !important;
    word-break: break-word !important;
  }
</style>
"""


def inject_academic_css() -> None:
    """Inject consistent academic typography and layout rules."""
    st.markdown(ACADEMIC_CSS, unsafe_allow_html=True)


def render_banner(kicker: str, title: str, subtitle: str) -> None:
    """Render a consistent top academic page header banner."""
    st.markdown(
        f"""
        <div class="acad-banner">
          <div class="kicker">{escape(kicker)}</div>
          <h1>{escape(title)}</h1>
          <p>{escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_callout(title: str, body: str, variant: str = "info") -> None:
    """Render styled info, warning, or viva script callout block."""
    cls = "acad-box"
    if variant in ("warn", "viva"):
        cls = f"acad-box {variant}"
    st.markdown(
        f"""
        <div class="{cls}">
          <div class="acad-box-title">{escape(title)}</div>
          <div>{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_table(df, numeric_cols: set[str] | None = None) -> None:
    """Render a full, horizontally wrapping academic HTML table without clipped columns."""
    numeric_cols = numeric_cols or set()
    headers = "".join(
        f"<th style='text-align:right;'>{escape(str(col))}</th>"
        if str(col) in numeric_cols
        else f"<th>{escape(str(col))}</th>"
        for col in df.columns
    )
    rows_html = []
    for _, row in df.iterrows():
        cells = []
        for col in df.columns:
            val = row[col]
            style = " style='text-align:right;white-space:nowrap;'" if str(col) in numeric_cols else ""
            cells.append(f"<td{style}>{escape(str(val))}</td>")
        rows_html.append(f"<tr>{''.join(cells)}</tr>")
    st.markdown(
        f"""
        <div class="acad-table-wrap">
          <table class="acad-table">
            <thead><tr>{headers}</tr></thead>
            <tbody>{''.join(rows_html)}</tbody>
          </table>
        </div>
        """,
        unsafe_allow_html=True,
    )
