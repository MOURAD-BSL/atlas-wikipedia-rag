"""ATLAS — Agentic, Multimodal Knowledge & Intelligence Platform.

Pages live in app_pages/. Start with:  python -m streamlit run app.py
Heavy work is loaded lazily by the page that needs it, so lightweight workflows
such as Audio Studio and Multimodal Studio do not initialize the Wikipedia index.
"""

import streamlit as st

st.set_page_config(page_title="ATLAS | Knowledge & Intelligence Platform", page_icon="🌍", layout="wide", initial_sidebar_state="expanded")

from atlas_ui import sidebar_status  # noqa: E402  (must come after set_page_config)

st.logo("assets/atlas_logo.svg")

navigation = st.navigation(
    [
        st.Page("app_pages/chat.py", title="Chat", icon="💬", default=True),
        st.Page("app_pages/library.py", title="Knowledge Library", icon="📚", help="Ingest, browse, and ask questions across your documents."),
        st.Page("app_pages/multimodal.py", title="Multimodal Studio", icon=":material/image:", help="Analyze images with Gemini Vision and connect observations to your knowledge collections."),
        st.Page("app_pages/audio.py", title="Audio Studio", icon=":material/headphones:", help="Transcribe and summarize audio, then index the transcript into a knowledge collection."),
        st.Page("app_pages/video.py", title="Video Studio", icon=":material/movie:", help="Analyze video, transcribe speech, identify scenes, and connect results to a knowledge collection."),
        st.Page("app_pages/research.py", title="Research Workspace", icon=":material/biotech:", help="Coordinate bounded retrieval across Wikipedia and selected knowledge collections."),
        st.Page("app_pages/recommendations.py", title="Recommendations", icon=":material/recommend:", help="Find content related to your explicitly entered interests."),
        st.Page("app_pages/data_analysis.py", title="Data Analysis Lab", icon=":material/monitoring:", help="Profile and explore bounded CSV/XLSX uploads using fixed local Pandas operations."),
        st.Page("app_pages/data_explorer.py", title="Data Explorer", icon="🗂️"),
        st.Page("app_pages/analytics.py", title="Analytics", icon="📊"),
        st.Page("app_pages/performance.py", title="RAG Performance", icon="⏱️"),
        st.Page("app_pages/about.py", title="About / Architecture", icon="🧭"),
    ]
)
sidebar_status()
navigation.run()
