"""
src/parsing/resume_parser.py

Module 1: Resume Parser.
Sends extracted resume text to the LLM with a strict prompt and gets back
clean, validated JSON: name, skills, experience, education, target_role.
"""

import os
import json
import re

from dotenv import load_dotenv
from groq import Groq

from src.safety.guardrails import check_input

load_dotenv()

LLM_MODEL = "llama-3.1-8b-instant"  # match whatever model your other modules use

RESUME_PARSE_PROMPT = """You are a resume-parsing assistant. Read the resume text
below and extract structured information. Be accurate - only include information
that is actually present in the resume. Do not invent details.

Return ONLY valid JSON matching this exact schema, nothing else, no markdown fences:

{{
  "name": "candidate's full name",
  "skills": ["skill1", "skill2"],
  "experience": "a short summary of work experience (roles, years, key responsibilities)",
  "education": "a short summary of educational background",
  "target_role": "the most likely job title this candidate is suited for, based on their skills and experience"
}}

Resume text:
{resume_text}

JSON:"""

REQUIRED_KEYS = {"name", "skills", "experience", "education", "target_role"}


def _extract_json(raw_text: str) -> dict:
    """Strip markdown fences or stray text the LLM might add around the JSON."""
    cleaned = re.sub(r"```json|```", "", raw_text).strip()
    return json.loads(cleaned)


def _validate_schema(data: dict) -> None:
    missing = REQUIRED_KEYS - data.keys()
    if missing:
        raise ValueError(f"LLM output missing required keys: {missing}")
    if not isinstance(data["skills"], list):
        raise ValueError("'skills' must be a list")


def parse_resume(resume_text: str) -> dict:
    """
    Args:
        resume_text: raw extracted text from an uploaded resume PDF/DOCX

    Returns:
        dict with keys: name, skills (list[str]), experience, education, target_role
        or {"error": "..."} if guardrails block the input or parsing fails.
    """
    safety = check_input(resume_text, require_on_topic=False)
    if not safety["allowed"]:
        return {"error": safety["reason"]}

    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    prompt = RESUME_PARSE_PROMPT.format(resume_text=resume_text)

    for attempt in range(2):  # one retry if JSON parsing/validation fails
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,  # low temperature - this is extraction, not creative generation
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
            return {"error": f"Failed to parse resume after retry: {e}"}

    return {"error": "Unexpected failure parsing resume."}


if __name__ == "__main__":
    sample_resume = """COLLINGS S.T.
    +91 81100 08318 - collingsselvan03@gmail.com - Kanyakumari, Tamil Nadu, India
    TECHNICAL SKILLS
    Languages: JavaScript, Python, HTML, CSS
    Frontend: React.js, Bootstrap, Responsive UI Development"""

    result = parse_resume(sample_resume)
    print(json.dumps(result, indent=2))