import streamlit as st

from src.database.database import SessionLocal
from src.database.models import Candidate

from src.ai.ranking import rank_candidate



st.title("🎯 AI Resume Ranking")


job_description = st.text_area(
    "Enter Job Description"
)


db = SessionLocal()


candidate = st.selectbox(
    "Select Candidate",

    db.query(Candidate).all(),

    format_func=lambda x:x.name
)



if st.button("Analyze Candidate"):

    if job_description:

        with st.spinner(
            "AI analyzing..."
        ):

            result = rank_candidate(
                candidate,
                job_description
            )


        st.success("Analysis Complete")


        st.metric(
            "Match Score",
            str(result["score"])+"%"
        )


        st.subheader(
            "Matched Skills"
        )

        st.write(
            result["matched_skills"]
        )


        st.subheader(
            "Missing Skills"
        )

        st.write(
            result["missing_skills"]
        )


        st.subheader(
            "Recommendation"
        )

        st.write(
            result["recommendation"]
        )


db.close()