import streamlit as st

def render_sidebar() -> str:
    """Render the sidebar navigation (with optional logo) and return the selected page name."""
    # Attempt to display a logo; if missing, show a text title.
    logo_path = "assets/logo.png"
    try:
        st.sidebar.image(logo_path, width=80)
    except Exception:
        st.sidebar.write("Smart Recruitment")

    page = st.sidebar.radio(
        "Navigate",
        [
            "Dashboard Overview",
            "Task 1: Resume Analytics",
            "Task 2: Information Extraction",
            "Task 3 & 6: Ranking Engine",
            "Task 4 & 5: Deep Learning (Attention & Positional)",
            "Task 7 & Bonus: Explainability Module",
        ],
    )
    return page
