"""Data Explorer: browse the scraped table and documents exactly as they are stored."""

from __future__ import annotations

import streamlit as st

from atlas_ui import TYPE_LABELS, load_documents_df, load_table, safe_url, setup_page

setup_page("Data Explorer", "The scraped Wikipedia data that Atlas uses as its only knowledge base.")

table = load_table()
documents = load_documents_df()
if table.empty or documents.empty:
    st.error("No scraped data found in `data/`. Run `python scraper.py` first.")
    st.stop()

has_article = table["Wikipedia URL"].notna()
counts = documents["document_type"].value_counts()
st.caption(
    f"{len(table)} locations · {int(has_article.sum())} with an article · {int((~has_article).sum())} without · "
    f"{len(documents)} documents (" + ", ".join(f"{TYPE_LABELS.get(k, k)}: {v}" for k, v in counts.items()) + ")"
)

tab_locations, tab_documents = st.tabs(["Locations", "Documents"])

with tab_locations:
    left, middle, right = st.columns([2, 1.2, 1.6])
    query = left.text_input("Search country or territory", placeholder="e.g. Algeria")
    availability = middle.selectbox("Article", ["All", "Has article", "No article"])
    low, high = int(table["Population"].min()), int(table["Population"].max())
    population_range = right.slider("Population range", low, high, (low, high), format="%d")

    view = table[(table["Population"] >= population_range[0]) & (table["Population"] <= population_range[1])]
    if query.strip():
        view = view[view["Location"].str.contains(query.strip(), case=False, na=False, regex=False)]
    if availability == "Has article":
        view = view[view["Wikipedia URL"].notna()]
    elif availability == "No article":
        view = view[view["Wikipedia URL"].isna()]

    shown = view[["Location", "Population", "% of world", "Date", "Source", "Wikipedia URL"]].copy()
    shown["Article"] = shown["Wikipedia URL"].notna().map({True: "yes", False: "no"})
    st.caption(f"{len(shown)} locations match")
    st.dataframe(
        shown[["Location", "Population", "% of world", "Date", "Source", "Article", "Wikipedia URL"]],
        hide_index=True, width="stretch", height=380,
        column_config={
            "Population": st.column_config.NumberColumn(format="localized"),
            "% of world": st.column_config.NumberColumn(format="%.1f%%"),
            "Wikipedia URL": st.column_config.LinkColumn("Wikipedia article", display_text="open ↗"),
        },
    )

    st.subheader("Location details")
    options = view["Location"].tolist() or table["Location"].tolist()
    chosen = st.selectbox("Location", options, label_visibility="collapsed")
    row = table[table["Location"] == chosen].iloc[0]
    slug_docs = documents[documents["location"] == chosen]
    cols = st.columns(2)
    with cols[0].container(border=True):
        st.markdown(f"**{chosen}**")
        st.markdown(f"Population **{int(row['Population']):,}** · {row['% of world']}% of world · {row['Date']} · {row['Source']}")
        if safe_url(row.get("Wikipedia URL")):
            st.markdown(f"[Wikipedia article ↗]({row['Wikipedia URL']})")
        else:
            st.caption("No article text was collected for this location (population figures only).")
    with cols[1].container(border=True):
        st.markdown("**Documents indexed for this location**")
        for _, doc in slug_docs.iterrows():
            st.markdown(f"- {TYPE_LABELS.get(doc['document_type'], doc['document_type'])} · {int(doc['words'])} words · `{doc['id']}`")
    article = slug_docs[slug_docs["document_type"] == "country_article"]
    if not article.empty:
        with st.expander("Article introduction as scraped"):
            st.write(article.iloc[0]["text"])

with tab_documents:
    left, right = st.columns([2, 1.2])
    text_query = left.text_input("Search in document text", placeholder="e.g. landlocked")
    kind = right.selectbox("Document type", ["All"] + [TYPE_LABELS.get(k, k) for k in counts.index])
    docs = documents.copy()
    if kind != "All":
        reverse = {v: k for k, v in TYPE_LABELS.items()}
        docs = docs[docs["document_type"] == reverse.get(kind, kind)]
    if text_query.strip():
        docs = docs[docs["text"].str.contains(text_query.strip(), case=False, na=False, regex=False)]
    st.caption(f"{len(docs)} documents")
    st.dataframe(
        docs[["id", "document_type", "location", "words", "source_url"]], hide_index=True, width="stretch", height=420,
        column_config={"source_url": st.column_config.LinkColumn("Source URL", display_text="open ↗"), "words": st.column_config.NumberColumn("Words")},
    )
