"""
app/streamlit_app.py

SmartHire GenAI — full portal.
Upload resume -> parsed profile -> matched jobs (FAISS semantic search) ->
CV improvement suggestions -> AI Career Mentor (RAG chat).

ASSUMPTIONS ABOUT YOUR EXISTING CODE (adjust the imports below if different):
  - src.parsing.resume_parser exposes: parse_resume(resume_text: str) -> dict
    with keys: name, skills (list[str]), experience (str), education (str),
    target_role (str)
  - You have a PDF text-extraction utility already (used in your earlier
    "Resume Preview / Extracted Text" screen) — this file uses pypdf as a
    fallback if you don't already import one; swap for your existing loader
    if you have one in src/parsing/loader.py
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path so `src.*` imports resolve no matter
# where `streamlit run` is invoked from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from pypdf import PdfReader

from src.safety.guardrails import check_input
from src.search.job_search import search_jobs
from src.generate.cv_suggestions import generate_cv_suggestions
from src.mentor.rag_chain import ask_mentor

# --- If your actual resume parser has a different import path/signature,
# --- change this one line and nothing else below needs to change.
from src.parsing.resume_parser import parse_resume


st.set_page_config(page_title="SmartHire GenAI", page_icon="💼", layout="wide")


# ---------------------------------------------------------------------------
# Session state — keeps parsed resume/profile available across tabs
# ---------------------------------------------------------------------------
if "resume_text" not in st.session_state:
    st.session_state.resume_text = None
if "profile" not in st.session_state:
    st.session_state.profile = None
if "mentor_history" not in st.session_state:
    st.session_state.mentor_history = []


def extract_text_from_pdf(uploaded_file) -> str:
    reader = PdfReader(uploaded_file)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("💼 SmartHire GenAI")
st.caption("Resume Matching & AI Career Mentor")

tab_upload, tab_jobs, tab_suggestions, tab_mentor = st.tabs(
    ["📄 Upload & Parse", "🎯 Matched Jobs", "✨ CV Suggestions", "🧑‍🏫 AI Career Mentor"]
)


# ---------------------------------------------------------------------------
# TAB 1 — Upload & Parse
# ---------------------------------------------------------------------------
with tab_upload:
    st.header("Upload Resume")
    uploaded_file = st.file_uploader("Upload your resume (PDF)", type=["pdf"])

    if uploaded_file:
        resume_text = extract_text_from_pdf(uploaded_file)
        st.session_state.resume_text = resume_text
        st.success("Resume uploaded successfully!")

        with st.expander("Extracted Text", expanded=False):
            st.text(resume_text[:2000])

        if st.button("Parse Resume"):
            with st.spinner("Parsing with AI..."):
                profile = parse_resume(resume_text)
            st.session_state.profile = profile
            st.success("Resume parsed!")

    if st.session_state.profile:
        st.subheader("Parsed Profile")
        profile = st.session_state.profile
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Name:**", profile.get("name", "—"))
            st.write("**Target Role:**", profile.get("target_role", "—"))
            st.write("**Skills:**", ", ".join(profile.get("skills", [])))
        with col2:
            st.write("**Experience:**", profile.get("experience", "—"))
            st.write("**Education:**", profile.get("education", "—"))


# ---------------------------------------------------------------------------
# TAB 2 — Matched Jobs (Module 2: semantic search)
# ---------------------------------------------------------------------------
with tab_jobs:
    st.header("Matched Jobs")

    if not st.session_state.profile:
        st.info("Upload and parse a resume in the first tab to see matches.")
    else:
        top_n = st.slider("Number of matches", min_value=3, max_value=15, value=5)
        if st.button("Find Matching Jobs"):
            with st.spinner("Searching job corpus..."):
                matches = search_jobs(st.session_state.profile, top_n=top_n)
            st.session_state.job_matches = matches

        if "job_matches" in st.session_state:
            for m in st.session_state.job_matches:
                with st.container(border=True):
                    st.markdown(f"**{m['title']}** @ {m['company']}")
                    score = float(m["score"])
                    st.progress(min(score, 1.0), text=f"{score*100:.0f}% match")
                    st.caption(f"Skills: {m['skills']}")


# ---------------------------------------------------------------------------
# TAB 3 — CV Improvement Suggestions (Module 3)
# ---------------------------------------------------------------------------
with tab_suggestions:
    st.header("CV Improvement Suggestions")

    if not st.session_state.resume_text:
        st.info("Upload a resume in the first tab first.")
    else:
        job_description = st.text_area(
            "Paste a target job description",
            height=150,
            placeholder="Paste the job posting you're targeting...",
        )

        if st.button("Get Suggestions") and job_description:
            with st.spinner("Analyzing against target role..."):
                suggestions = generate_cv_suggestions(
                    st.session_state.resume_text, job_description
                )

            if "error" in suggestions:
                st.error(suggestions["error"])
            else:
                st.subheader("Missing Skills")
                st.write(", ".join(suggestions["missing_skills"]) or "None found — good coverage!")

                st.subheader("Weak Bullet Points")
                for b in suggestions["weak_bullet_points"]:
                    st.markdown(f"- ~~{b['original']}~~")
                    st.markdown(f"  → **{b['improved']}**")
                    st.caption(b["issue"])

                st.subheader("Rewritten Summary")
                st.write(suggestions["rewritten_summary"])

                st.subheader("Overall Notes")
                st.write(suggestions["overall_notes"])


# ---------------------------------------------------------------------------
# TAB 4 — AI Career Mentor (Module 4: RAG + Module 5: guardrails)
# ---------------------------------------------------------------------------
with tab_mentor:
    st.header("AI Career Mentor")
    st.caption("Ask career questions — answers are grounded in the job corpus and career notes.")

    question = st.text_input("Ask a career question", key="mentor_input")

    if st.button("Ask Mentor") and question:
        guard_result = check_input(question, require_on_topic=True)

        if not guard_result["allowed"]:
            st.warning(guard_result["reason"])
        else:
            with st.spinner("Thinking..."):
                response = ask_mentor(question)
            st.session_state.mentor_history.append((question, response))

    for q, r in reversed(st.session_state.mentor_history):
        with st.container(border=True):
            st.markdown(f"**You:** {q}")
            st.markdown(f"**Mentor:** {r['answer']}")
            if r.get("sources"):
                with st.expander("Sources"):
                    for s in r["sources"]:
                        st.write(s)