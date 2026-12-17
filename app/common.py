"""Shared app helpers: design tokens, cached data and model loading, chart styling.

Design (design-taste skill, adapted to a data app): zinc neutrals + ONE burnt-orange
accent used everywhere, Geist / Geist Mono (numbers), one 8px radius, light and dark
themes (.streamlit/config.toml), no decorative motion, plain functional copy.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from flightdelay.model import DelayModel

DATA = Path(__file__).parent / "data"

ACCENT = {"light": "#B4491A", "dark": "#E07A45"}
ACCENT_SOFT = {"light": "#E9A47E", "dark": "#8A3C17"}
NEUTRAL = {"light": "#A1A1AA", "dark": "#52525B"}
MONO = "'Geist Mono', ui-monospace, SFMono-Regular, monospace"

CSS = f"""
<style>
.big-number {{ font-family: {MONO}; font-size: 3.5rem; font-weight: 500; line-height: 1.1;
               letter-spacing: -0.02em; color: var(--accent, inherit); margin: 0.25rem 0 0.5rem; }}
[data-testid="stMetricValue"] {{ font-family: {MONO}; }}
</style>
"""


def mode() -> str:
    try:
        return st.context.theme.type or "light"
    except Exception:  # older Streamlit / thumbnail rendering
        return "light"


def accent() -> str:
    return ACCENT[mode()]


@st.cache_resource(show_spinner="Loading the model")
def load_model() -> DelayModel:
    return DelayModel()


@st.cache_data(show_spinner=False)
def table(name: str) -> pd.DataFrame:
    df = pd.read_parquet(DATA / f"{name}.parquet")
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(show_spinner=False)
def evaluation() -> dict | None:
    path = DATA / "eval.json"
    return json.loads(path.read_text()) if path.exists() else None


def airport_label(code: str) -> str:
    airports = table("airports").set_index("iata_code")
    return f"{airports.at[code, 'city_key']} ({code})" if code in airports.index else code


def scoped_airports() -> list[str]:
    airports = table("airports")
    return airports[airports["in_scope"]].sort_values("city_key")["iata_code"].tolist()


def style(fig: go.Figure, height: int = 320, title: str | None = None) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=40 if title else 12, b=8),
                      title=dict(text=title, x=0, font=dict(size=14)) if title else None,
                      font=dict(family="Geist, sans-serif"), hoverlabel=dict(font_family=MONO), bargap=0.35,
                      legend=dict(orientation="h", y=1.08, x=0, title=None))
    fig.update_xaxes(showgrid=False, title=None)
    fig.update_yaxes(gridcolor="rgba(127,127,127,0.18)", zeroline=False, title=None)
    return fig


def chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, theme="streamlit", width="stretch", config={"displayModeBar": False})
