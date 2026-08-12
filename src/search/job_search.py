"""
src/search/job_search.py

Module 2: Semantic Job Search - query step.

Embeds a candidate profile (from the resume parser) and runs a similarity
search against the FAISS job index built by embed.py, returning the
top-N matching jobs with similarity scores.
"""

from src.search.embed import build_job_index


def _profile_to_query_text(profile: dict) -> str:
    """Turn the parsed resume JSON (Module 1 output) into a single text
    blob shaped like the job documents, so the embedding spaces line up
    (skills + target role + experience, same way jobs are: title/skills/desc)."""
    skills = ", ".join(profile.get("skills", []))
    target_role = profile.get("target_role", "")
    experience = profile.get("experience", "")

    return f"Title: {target_role}\nSkills: {skills}\nDescription: {experience}"


def search_jobs(candidate_profile: dict, top_n: int = 5) -> list[dict]:
    """
    Args:
        candidate_profile: the structured JSON dict from Module 1's resume parser
                            (expects keys like 'skills', 'target_role', 'experience')
        top_n: how many matches to return

    Returns:
        list of dicts: [{"title", "company", "skills", "score"}, ...]
        sorted best match first. score is 0-1 similarity (1 = perfect match).
    """
    vectorstore = build_job_index()  # loads cached index; instant after first build
    query_text = _profile_to_query_text(candidate_profile)

    # similarity_search_with_score returns (Document, L2 distance) - lower is better
    results = vectorstore.similarity_search_with_score(query_text, k=top_n)

    matches = []
    for doc, distance in results:
        # Convert L2 distance to a 0-1 "similarity" score for a friendlier UI
        # (FAISS L2 distances are unbounded, so this is an approximation, not
        # a true cosine similarity - fine for ranking/display purposes here.)
        score = 1 / (1 + distance)
        matches.append({
            "title": doc.metadata["title"],
            "company": doc.metadata["company"],
            "skills": doc.metadata["skills"],
            "score": round(score, 3),
        })

    return matches


if __name__ == "__main__":
    sample_profile = {
        "skills": ["Python", "React", "SQL", "Machine Learning"],
        "target_role": "Data Analyst",
        "experience": "2 years building dashboards and internal tools",
    }

    matches = search_jobs(sample_profile, top_n=5)
    for i, m in enumerate(matches, 1):
        print(f"{i}. {m['title']} @ {m['company']}  (score: {m['score']})")
        print(f"   Skills: {m['skills']}\n")