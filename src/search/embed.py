"""
src/search/embed.py

Module 2: Semantic Job Search - embedding + index build step.

Embeds every job posting in data/jobs/jobs.csv and stores the vectors in a
FAISS index. Run this once (or whenever jobs.csv changes) to (re)build the
index; job_search.py then loads it for fast querying.
"""

from pathlib import Path

import pandas as pd
from langchain_community.docstore.document import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

BASE_DIR = Path(__file__).resolve().parent.parent.parent
JOBS_CSV = BASE_DIR / "data" / "jobs" / "jobs.csv"  # adjust filename if different
VECTORSTORE_DIR = BASE_DIR / "vectorstore" / "job_index"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Matches the merged jobs.csv (title, company, experience, package, locations, skills)
TITLE_COL = "title"
SKILLS_COL = "skills"
DESCRIPTION_COL = "locations"  # no free-text description in this dataset; locations adds useful context
COMPANY_COL = "company"

# Cap rows during development so embedding doesn't take 10-20+ minutes on CPU.
# Set to None for your final submission run to embed the full corpus.
MAX_JOBS = 3000


def _row_to_document(row: pd.Series, idx: int) -> Document:
    """One job posting -> one embeddable document. We embed title + skills +
    description together so the vector captures the full posting, but keep
    the structured fields in metadata for display and filtering later."""
    text = f"Title: {row.get(TITLE_COL, '')}\n" \
           f"Skills: {row.get(SKILLS_COL, '')}\n" \
           f"Description: {row.get(DESCRIPTION_COL, '')}"

    return Document(
        page_content=text,
        metadata={
            "job_id": idx,
            "title": row.get(TITLE_COL, "Unknown"),
            "company": row.get(COMPANY_COL, "Unknown"),
            "skills": row.get(SKILLS_COL, ""),
        },
    )


def build_job_index(force_rebuild: bool = False):
    """Build (or load cached) FAISS index over the job corpus."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    if VECTORSTORE_DIR.exists() and not force_rebuild:
        return FAISS.load_local(
            str(VECTORSTORE_DIR), embeddings, allow_dangerous_deserialization=True
        )

    if not JOBS_CSV.exists():
        raise FileNotFoundError(
            f"Job corpus not found at {JOBS_CSV}. "
            "Download a Naukri/LinkedIn job postings dataset from Kaggle and "
            "place it there (see README.md, Section 5)."
        )

    df = pd.read_csv(JOBS_CSV)
    df = df.dropna(subset=[TITLE_COL])  # skip rows with no title

    if MAX_JOBS is not None:
        df = df.sample(n=min(MAX_JOBS, len(df)), random_state=42)
        print(f"MAX_JOBS={MAX_JOBS} set - using a random sample of {len(df)} jobs. "
              f"Set MAX_JOBS = None in embed.py for the full corpus.")

    documents = [_row_to_document(row, idx) for idx, row in df.iterrows()]

    print(f"Embedding {len(documents)} job postings... (this can take a while on first run)")
    vectorstore = FAISS.from_documents(documents, embeddings)

    VECTORSTORE_DIR.parent.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(VECTORSTORE_DIR))
    print(f"Saved index to {VECTORSTORE_DIR}")
    return vectorstore


if __name__ == "__main__":
    build_job_index(force_rebuild=True)