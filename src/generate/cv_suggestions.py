"""
src/generate/cv_suggestions.py

Module 3: CV Improvement Generator.
Given a resume and a target job description, prompts the LLM for specific,
actionable suggestions: missing skills, weak bullet points (with rewrites),
and a rewritten summary. Validates the JSON before returning it.
"""

import os
import json
import re

from dotenv import load_dotenv
from groq import Groq  # same client your groq_parser.py already uses

load_dotenv()  # reads .env in project root and populates os.environ

from src.generate.prompts import CV_IMPROVEMENT_PROMPT
from src.safety.guardrails import check_input

LLM_MODEL = "llama-3.1-8b-instant"  # match whatever model groq_parser.py uses

REQUIRED_KEYS = {"missing_skills", "weak_bullet_points", "rewritten_summary", "overall_notes"}


def _extract_json(raw_text: str) -> dict:
    """LLMs sometimes wrap JSON in markdown fences or add stray text.
    Strip that and parse defensively."""
    cleaned = re.sub(r"```json|```", "", raw_text).strip()
    return json.loads(cleaned)


def _validate_schema(data: dict) -> None:
    missing = REQUIRED_KEYS - data.keys()
    if missing:
        raise ValueError(f"LLM output missing required keys: {missing}")
    if not isinstance(data["missing_skills"], list):
        raise ValueError("'missing_skills' must be a list")
    if not isinstance(data["weak_bullet_points"], list):
        raise ValueError("'weak_bullet_points' must be a list")
    for bullet in data["weak_bullet_points"]:
        if not {"original", "issue", "improved"} <= bullet.keys():
            raise ValueError("Each weak_bullet_points entry needs original/issue/improved")


def generate_cv_suggestions(resume_text: str, job_description: str) -> dict:
    """Returns a validated dict of CV improvement suggestions, or a dict
    with an 'error' key if guardrails block the input or the LLM output
    fails validation after retry."""

    # Guardrails first - resume/job text isn't a chat question, so skip topic check
    safety = check_input(resume_text, require_on_topic=False)
    if not safety["allowed"]:
        return {"error": safety["reason"]}

    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    prompt = CV_IMPROVEMENT_PROMPT.format(
        resume_text=resume_text, job_description=job_description
    )

    for attempt in range(2):  # one retry if JSON parsing/validation fails
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        raw_text = response.choices[0].message.content

        try:
            data = _extract_json(raw_text)
            _validate_schema(data)
            return data
        except (json.JSONDecodeError, ValueError) as e:
            if attempt == 0:
                prompt += (
                    f"\n\nYour previous response was invalid ({e}). "
                    "Return ONLY the raw JSON object, no extra text."
                )
                continue
            return {"error": f"Failed to get valid suggestions after retry: {e}"}

    return {"error": "Unexpected failure generating suggestions."}


if __name__ == "__main__":
    sample_resume = """COLLINGS S.T.
    Technical Skills: JavaScript, Python, HTML, CSS
    Frontend: React.js, Bootstrap, Responsive UI Development"""

    sample_job = """We are hiring a Frontend Developer with strong React,
    TypeScript, and testing (Jest) experience. FAANG-style interview process."""

    result = generate_cv_suggestions(sample_resume, sample_job)
    print(json.dumps(result, indent=2))