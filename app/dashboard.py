import streamlit as st

from src.database.database import SessionLocal
from src.database.models import Candidate


st.set_page_config(
    page_title="SmartHire Dashboard",
    page_icon="📊",
    layout="wide"
)


st.title("📊 SmartHire Candidate Dashboard")


db = SessionLocal()


candidates = db.query(Candidate).all()


total_candidates = len(candidates)


st.metric(
    "Total Candidates",
    total_candidates
)


st.divider()


search = st.text_input(
    "Search Candidate"
)


if search:

    candidates = [
        c for c in candidates
        if search.lower() in c.name.lower()
    ]


for candidate in candidates:

    with st.expander(
        f"👤 {candidate.name}"
    ):

        col1, col2 = st.columns(2)


        with col1:

            st.write(
                "**Email:**",
                candidate.email
            )

            st.write(
                "**Phone:**",
                candidate.phone
            )

            st.write(
                "**Target Role:**",
                candidate.target_role
            )


        with col2:

            st.write(
                "**Skills:**"
            )

            st.write(
                candidate.skills
            )


        st.write(
            "**Education:**"
        )

        st.write(
            candidate.education
        )


        st.write(
            "**Experience:**"
        )

        st.write(
            candidate.experience
        )


        st.write(
            "**Projects:**"
        )

        st.write(
            candidate.projects
        )


        st.write(
            "**Resume File:**",
            candidate.resume_file
        )


db.close()