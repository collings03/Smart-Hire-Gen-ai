from groq import Groq
import os
import json
from dotenv import load_dotenv


load_dotenv()


client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


def rank_candidate(candidate, job_description):

    prompt = f"""
You are an expert technical recruiter.

Your task is to compare a candidate resume with a job description.

IMPORTANT:
- Only mark skills as matched if they appear in BOTH candidate skills and job requirements.
- Missing skills must contain skills required by the job but not present in the candidate profile.
- Do not copy all candidate skills into matched_skills.
- Give a realistic score from 0 to 100.

Candidate Profile:

Name:
{candidate.name}

Candidate Skills:
{candidate.skills}

Experience:
{candidate.experience}

Projects:
{candidate.projects}


Job Description:

{job_description}


Analyze:

1. Skill match
2. Experience relevance
3. Project relevance


Return ONLY JSON:

{{
    "score": 0,
    "matched_skills": [],
    "missing_skills": [],
    "recommendation": ""
}}

Example:

{{
 "score":85,
 "matched_skills":[
   "Python",
   "Django"
 ],
 "missing_skills":[
   "PostgreSQL",
   "Docker",
   "AWS",
   "FastAPI"
 ],
 "recommendation":"Good Python developer but lacks cloud deployment skills"
}}


"""

    try:

        response = client.chat.completions.create(

            model="llama-3.3-70b-versatile",

            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            temperature=0.1
        )


        result = response.choices[0].message.content


        print("\nAI RAW RESPONSE:")
        print(result)


        # Remove markdown if AI adds it
        result = result.replace("```json", "")
        result = result.replace("```", "")

        result = result.strip()


        # Extract JSON if extra text exists
        start = result.find("{")
        end = result.rfind("}") + 1

        if start != -1 and end != -1:

            result = result[start:end]


        data = json.loads(result)


        # Convert decimal score to percentage
        if data.get("score", 0) <= 1:
            data["score"] = round(data["score"] * 100)


        return data


    except json.JSONDecodeError:

        return {

            "score": 0,

            "matched_skills": [],

            "missing_skills": [],

            "recommendation": "JSON parsing failed",

            "raw_response": result
        }


    except Exception as e:

        return {

            "score": 0,

            "matched_skills": [],

            "missing_skills": [],

            "recommendation": "AI service error",

            "error": str(e)
        }