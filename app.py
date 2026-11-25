"""Atlas - Wikipedia research assistant (Streamlit entry point).

Pages live in app_pages/. Start with:  python -m streamlit run app.py
Heavy work (embedding model, Chroma index) is loaded lazily by the Chat page only,
so every other page opens instantly.
"""

import streamlit as st

st.set_page_config(page_title="Atlas | Wikipedia Research Assistant", page_icon="🌍", layout="wide", initial_sidebar_state="expanded")

from atlas_ui import sidebar_status  # noqa: E402  (must come after set_page_config)

st.logo("assets/atlas_logo.svg")

navigation = st.navigation(
    [
        st.Page("app_pages/chat.py", title="Chat", icon="💬", default=True),
        st.Page("app_pages/data_explorer.py", title="Data Explorer", icon="🗂️"),
        st.Page("app_pages/analytics.py", title="Analytics", icon="📊"),
        st.Page("app_pages/performance.py", title="RAG Performance", icon="⏱️"),
        st.Page("app_pages/about.py", title="About / Architecture", icon="🧭"),
    ]
)
sidebar_status()
navigation.run()
