import os
import json

from dotenv import load_dotenv
from groq import Groq


load_dotenv()


client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


def parse_resume(resume_text):

    prompt = f"""
You are an expert HR resume parser.

Extract candidate information from this resume.

Return ONLY JSON.

Format:

{{
"name":"",
"email":"",
"phone":"",
"skills":[],
"education":"",
"experience":"",
"projects":[],
"certifications":[],
"target_role":"",
"summary":""
}}

Resume:

{resume_text}
"""


    response = client.chat.completions.create(

        model="llama-3.3-70b-versatile",

        messages=[
            {
                "role":"user",
                "content":prompt
            }
        ],

        temperature=0
    )


    text = response.choices[0].message.content


    text = text.replace("```json","")
    text = text.replace("```","")
    text = text.strip()


    try:
        return json.loads(text)

    except:
        return {
            "raw_response": text
        }