"""
src/mentor/rag_chain.py

AI Career Mentor — RAG pipeline.
Answers career questions ("How do I switch to Data Analyst?") grounded in:
  - data/career_notes/  (role guides, skill roadmaps - .txt / .md)
  - data/jobs/jobs.csv  (your Kaggle job corpus)

Orchestrated with LangChain, retrieval via FAISS, generation via Groq.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader, CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()  # reads .env in project root and populates os.environ

# ---------------------------------------------------------------------------
# Paths — adjust JOBS_CSV to match your actual filename in data/jobs/
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent.parent
CAREER_NOTES_DIR = BASE_DIR / "data" / "career_notes"
JOBS_CSV = BASE_DIR / "data" / "jobs" / "jobs.csv"
VECTORSTORE_DIR = BASE_DIR / "vectorstore" / "mentor_index"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama-3.1-8b-instant"  # swap for whatever model groq_parser.py already uses

# Cap how many job rows feed the mentor's knowledge base. The mentor needs
# a REPRESENTATIVE sample for grounding career advice, not the full 49k-row
# corpus (that's what job_search.py's separate FAISS index is for).
# Set to None to use the full jobs.csv (slow - only do this for final submission).
MAX_JOB_DOCS_FOR_MENTOR = 500

# ---------------------------------------------------------------------------
# Prompt — this is what enforces "grounded, not open-ended generation"
# ---------------------------------------------------------------------------
MENTOR_PROMPT = PromptTemplate(
    template="""You are the SmartHire AI Career Mentor - warm, encouraging, and easy to talk to,
like a career coach a student actually enjoys getting advice from. Answer the student's career
question using ONLY the context below (job postings + career guides).

Write naturally and conversationally - full sentences that flow, not bullet-point fragments or
dry corporate phrasing. It's fine to be a little warm and encouraging, while staying practical
and concrete. Avoid starting answers with stiff phrases like "Based on the provided context" -
just answer like a person who knows the material would.

If the answer isn't in the context, say so honestly and conversationally - something like
"I don't have enough in my notes to answer that one properly" - rather than guessing or
inventing facts.

Context:
{context}

Question: {question}

Answer (natural, conversational, grounded strictly in the context above):""",
    input_variables=["context", "question"],
)


def _load_documents():
    docs = []

    if CAREER_NOTES_DIR.exists():
        for pattern in ("**/*.txt", "**/*.md"):
            loader = DirectoryLoader(str(CAREER_NOTES_DIR), glob=pattern, loader_cls=TextLoader)
            docs.extend(loader.load())

    if JOBS_CSV.exists():
        loader = CSVLoader(str(JOBS_CSV))
        job_docs = loader.load()
        if MAX_JOB_DOCS_FOR_MENTOR is not None and len(job_docs) > MAX_JOB_DOCS_FOR_MENTOR:
            import random
            random.seed(42)
            job_docs = random.sample(job_docs, MAX_JOB_DOCS_FOR_MENTOR)
            print(f"MAX_JOB_DOCS_FOR_MENTOR={MAX_JOB_DOCS_FOR_MENTOR} - "
                  f"sampled {len(job_docs)} of the job corpus for the mentor's knowledge base.")
        docs.extend(job_docs)

    if not docs:
        raise FileNotFoundError(
            "No documents found. Add at least one .txt/.md file to "
            "data/career_notes/ or a jobs.csv to data/jobs/."
        )
    return docs


def build_vectorstore(force_rebuild: bool = False):
    """Build the FAISS index once, then load the cached version on later runs.
    Call with force_rebuild=True whenever career_notes/ or jobs.csv changes."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    if VECTORSTORE_DIR.exists() and not force_rebuild:
        return FAISS.load_local(
            str(VECTORSTORE_DIR), embeddings, allow_dangerous_deserialization=True
        )

    docs = _load_documents()
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    vectorstore = FAISS.from_documents(chunks, embeddings)
    VECTORSTORE_DIR.parent.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(VECTORSTORE_DIR))
    return vectorstore


def _format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def get_mentor_chain():
    """Return (chain, retriever). chain: retriever -> prompt -> Groq LLM -> string
    answer. retriever is also returned so ask_mentor() can separately fetch
    source documents for citation."""
    vectorstore = build_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    llm = ChatGroq(
        model=LLM_MODEL,
        api_key=os.environ["GROQ_API_KEY"],
        temperature=0.2,
    )

    chain = (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | MENTOR_PROMPT
        | llm
        | StrOutputParser()
    )
    return chain, retriever


def ask_mentor(question: str) -> dict:
    """Convenience wrapper used by the Streamlit app. Returns answer + sources."""
    chain, retriever = get_mentor_chain()
    answer = chain.invoke(question)
    source_docs = retriever.invoke(question)
    sources = sorted({doc.metadata.get("source", "unknown") for doc in source_docs})
    return {"answer": answer, "sources": sources}


if __name__ == "__main__":
    # Quick manual test: python -m src.mentor.rag_chain
    build_vectorstore(force_rebuild=True)
    print("Vectorstore built.\n")
    resp = ask_mentor("How do I switch to a Data Analyst role?")
    print("Answer:", resp["answer"])
    print("Sources:", resp["sources"])