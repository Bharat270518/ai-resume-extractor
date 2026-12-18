
import os
from google.colab import userdata

os.environ["OPENAI_API_KEY"] = userdata.get("OPENAI_API_KEY")

print("API Key configured:", bool(os.getenv("OPENAI_API_KEY")))

from openai import OpenAI

client = OpenAI()
print("OpenAI client initialized successfully!")

!pip install "pydantic[email]"

import json
from openai import OpenAI
from pydantic import BaseModel, Field, EmailStr, ValidationError
from typing import List

# 1. Initialize client
client = OpenAI()


# 2. Nested Education model
class Education(BaseModel):
    degree: str
    institution: str
    year: int


# 3. Main Resume model
class Resume(BaseModel):
    name: str
    email: EmailStr
    skills: List[str] = Field(min_length=1)
    years_experience: int = Field(ge=0, le=50)
    education: List[Education]


# 4. System prompt
SYSTEM_PROMPT = f"""
You are a resume extraction engine.

Extract information from the given resume text.
Return only a valid JSON object matching this schema:

{json.dumps(Resume.model_json_schema())}

Rules:
- Do not invent missing information.
- Extract all available skills.
- Education must be a list of objects.
- years_experience must be between 0 and 50.
- Return valid JSON only.
"""


# 5. Extraction + Retry function
def extract_resume(text: str, max_retries=3, force_bad_first=False) -> Resume:

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text}
    ]

    # 3 retries = 4 total attempts
    for attempt in range(max_retries + 1):

        print(f"\nAttempt: {attempt + 1}")

        # Intentionally invalid output for testing
        if force_bad_first and attempt == 0:

            raw = json.dumps({
                "name": "Rahul Sharma",
                "email": "rahul.sharma@gmail.com",
                "skills": ["Python", "Django", "FastAPI"],
                "years_experience": -3,
                "education": [
                    {
                        "degree": "B.Tech CSE",
                        "institution": "Delhi University",
                        "year": 2023
                    }
                ]
            })

            print("Testing with intentionally invalid data...")

        else:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                response_format={"type": "json_object"}
            )

            raw = response.choices[0].message.content

        try:
            resume = Resume.model_validate_json(raw)

            print("Validation successful!")
            return resume

        except ValidationError as e:

            print("Validation failed!")
            print(e)

            messages.append({
                "role": "assistant",
                "content": raw
            })

            messages.append({
                "role": "user",
                "content": (
                    "Fix the validation errors in your previous response. "
                    "Return corrected JSON only:\n" + str(e)
                )
            })

    raise RuntimeError("Resume extraction failed after all attempts.")


# 6. Messy resume text
resume_text = """
Hey, I am Rahul Sharma.
You can contact me at rahul.sharma@gmail.com.

I completed B.Tech in Computer Science from Delhi University in 2023.

I have around 2 years of experience working as a Python Backend Developer.
I know Python, Django, FastAPI, PostgreSQL, MongoDB and Docker.

I also completed a Diploma in Computer Applications from ABC Institute in 2020.
"""


# 7. Run extraction with retry test
resume = extract_resume(
    resume_text,
    max_retries=3,
    force_bad_first=True
)


# 8. Print final result
print("\nFINAL RESUME")
print(resume.model_dump_json(indent=2))
