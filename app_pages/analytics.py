"""Analytics: charts computed directly from the scraped table (no hand-typed values)."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from atlas_ui import CHART_COLORS, TYPE_LABELS, load_documents_df, load_table, setup_page

setup_page("Analytics", "Charts built from the scraped Wikipedia population table and the indexed documents.")

table = load_table()
documents = load_documents_df()
if table.empty:
    st.error("No scraped data found in `data/`. Run `python scraper.py` first.")
    st.stop()

table = table.sort_values("Population", ascending=False).reset_index(drop=True)
table["Rank"] = np.arange(1, len(table) + 1)
table["Has article"] = table["Wikipedia URL"].notna().map({True: "Article collected", False: "Population only"})


def reference_year(value) -> float:
    """'1-Jul-26' -> 2026, '2025' -> 2025 (None when the text has no year)."""
    text = str(value)
    four = re.search(r"(20\d{2}|19\d{2})", text)
    if four:
        return float(four.group(1))
    two = re.search(r"-(\d{2})$", text.strip())
    return float(2000 + int(two.group(1))) if two else np.nan


table["Reference year"] = table["Date"].map(reference_year)


def style(fig, height=340):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=50, b=10), font=dict(size=13),
                      title=dict(font=dict(size=15)), colorway=CHART_COLORS, legend_title_text="")
    return fig


top = table.head(10).iloc[::-1]
fig_top = px.bar(top, x="Population", y="Location", orientation="h", text=top["Population"].map(lambda v: f"{v / 1e6:,.0f} M"),
                 title="Top 10 most populous locations", color_discrete_sequence=[CHART_COLORS[0]])
fig_top.update_traces(textposition="outside", cliponaxis=False)
fig_top.update_xaxes(title="Population", range=[0, float(top["Population"].max()) * 1.2])
fig_top.update_yaxes(title="")

fig_hist = px.histogram(x=np.log10(table["Population"]), nbins=30, title="Population distribution (log scale)",
                        color_discrete_sequence=[CHART_COLORS[1]])
fig_hist.update_xaxes(title="Population", tickvals=[3, 4, 5, 6, 7, 8, 9], ticktext=["1K", "10K", "100K", "1M", "10M", "100M", "1B"])
fig_hist.update_yaxes(title="Number of locations")

fig_rank = px.scatter(table, x="Rank", y="Population", log_x=True, log_y=True, hover_name="Location", color="Has article",
                      title="Population by rank (log-log)", color_discrete_sequence=[CHART_COLORS[0], CHART_COLORS[2]])
fig_rank.update_traces(marker=dict(size=7, opacity=0.8))

share = table.dropna(subset=["% of world"]).copy()
share["Cumulative share"] = share["% of world"].cumsum()
fig_share = px.line(share, x="Rank", y="Cumulative share", title="Cumulative share of world population (%)",
                    color_discrete_sequence=[CHART_COLORS[0]], hover_name="Location")
fig_share.update_xaxes(type="log")
fig_share.update_yaxes(title="Cumulative % of world")

article_counts = table["Has article"].value_counts().reset_index()
article_counts.columns = ["Status", "Locations"]
fig_article = px.pie(article_counts, names="Status", values="Locations", hole=0.55, title="Article text collected vs unavailable",
                     color="Status", color_discrete_map={"Article collected": CHART_COLORS[0], "Population only": CHART_COLORS[2]})
fig_article.update_traces(textinfo="value+percent")

composition = documents["document_type"].map(lambda k: TYPE_LABELS.get(k, k)).value_counts().reset_index() if not documents.empty else pd.DataFrame(columns=["Type", "Documents"])
composition.columns = ["Type", "Documents"]
fig_comp = px.bar(composition, x="Type", y="Documents", text="Documents", title="Indexed documents by source type", color="Type",
                  color_discrete_sequence=[CHART_COLORS[1], CHART_COLORS[0], CHART_COLORS[2]])
fig_comp.update_layout(showlegend=False)
fig_comp.update_traces(textposition="outside")

sources = table["Source"].fillna("(none)").value_counts().head(10).iloc[::-1].reset_index()
sources.columns = ["Source", "Locations"]
fig_source = px.bar(sources, x="Locations", y="Source", orientation="h", title="Most common estimate source labels (top 10)", color_discrete_sequence=[CHART_COLORS[3]])

years = table["Reference year"].dropna().astype(int).value_counts().sort_index().reset_index()
years.columns = ["Year", "Locations"]
fig_year = px.bar(years, x="Year", y="Locations", title="Reference year of the population figures", color_discrete_sequence=[CHART_COLORS[1]])
fig_year.update_xaxes(type="category")

bins = pd.cut(table["Rank"], bins=[0, 40, 80, 120, 160, 200, 240], labels=["1-40", "41-80", "81-120", "121-160", "161-200", "201-239"])
coverage = table.groupby(bins, observed=True)["Has article"].apply(lambda s: 100 * (s == "Article collected").mean()).reset_index()
coverage.columns = ["Population rank", "% with article"]
fig_cov = px.bar(coverage, x="Population rank", y="% with article", text=coverage["% with article"].map(lambda v: f"{v:.0f}%"),
                 title="Article coverage by population rank", color_discrete_sequence=[CHART_COLORS[0]])
fig_cov.update_yaxes(range=[0, 110])
fig_cov.update_traces(textposition="outside")

first, second = st.columns(2)
first.plotly_chart(style(fig_top, 380), width="stretch")
second.plotly_chart(style(fig_hist, 380), width="stretch")
first, second = st.columns(2)
first.plotly_chart(style(fig_rank), width="stretch")
second.plotly_chart(style(fig_share), width="stretch")
first, second = st.columns(2)
first.plotly_chart(style(fig_article), width="stretch")
second.plotly_chart(style(fig_comp), width="stretch")
first, second = st.columns(2)
first.plotly_chart(style(fig_source), width="stretch")
second.plotly_chart(style(fig_year), width="stretch")
st.plotly_chart(style(fig_cov, 300), width="stretch")

missing = table[table["Has article"] == "Population only"]["Location"].tolist()
with st.expander(f"Locations without article text ({len(missing)})"):
    st.write(", ".join(missing) if missing else "None")
st.caption("No regional map or continent chart is shown: the scraped table has no region column, and Atlas does not add unverified metadata.")
