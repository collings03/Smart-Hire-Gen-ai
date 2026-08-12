from sqlalchemy import Column, Integer, String, Text
from .database import Base


class Candidate(Base):

    __tablename__ = "candidates"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )

    name = Column(
        String(100)
    )

    email = Column(
        String(150)
    )

    phone = Column(
        String(50)
    )

    skills = Column(
        Text
    )

    education = Column(
        Text
    )

    experience = Column(
        Text
    )

    projects = Column(
        Text
    )

    target_role = Column(
        String(100)
    )

    resume_file = Column(
        String(255)
    )