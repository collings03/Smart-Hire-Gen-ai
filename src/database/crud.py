from src.database.database import SessionLocal
from src.database.models import Candidate


def save_candidate(data, resume_file):

    db = SessionLocal()

    candidate = Candidate(

        name=data.get("name"),

        email=data.get("email"),

        phone=data.get("phone"),

        skills=", ".join(
            data.get("skills", [])
        ) if isinstance(data.get("skills"), list) else data.get("skills"),


        education=data.get("education"),


        experience=data.get("experience"),


        projects=", ".join(
            data.get("projects", [])
        ) if isinstance(data.get("projects"), list) else data.get("projects"),


        target_role=data.get("target_role"),

        resume_file=resume_file
    )


    db.add(candidate)

    db.commit()

    db.refresh(candidate)

    db.close()


    return candidate.id