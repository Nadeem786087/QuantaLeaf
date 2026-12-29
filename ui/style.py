"""Shared visual language for the portfolio's evidence explorers."""

import streamlit as st


def header(title, area, description):
    st.set_page_config(page_title=title, layout="wide")
    st.markdown(
        """<style>
    .block-container {max-width:1240px;padding-top:3.8rem}
    .kicker{font:600 0.76rem monospace;letter-spacing:.13em;color:#087A73}
    [data-testid="stMetric"]{padding:1rem;background:#eff6f5;border-radius:14px;color:#112e40}
    [data-testid="stMetricValue"]{font-size:1.5rem}
    h1{letter-spacing:-.04em}
    </style>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="kicker">MUHAMMAD NADEEM &nbsp; / &nbsp; {area}</div>',
        unsafe_allow_html=True,
    )
    st.title(title)
    st.write(description)
    st.sidebar.markdown("**RESEARCH  /  EXPLORER**")
    st.sidebar.divider()


def cards(items):
    for col, (name, value) in zip(st.columns(len(items)), items):
        col.metric(name, value)
