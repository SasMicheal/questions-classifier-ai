from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, EmailStr


# Schemi Pydantic per Email
class QuestionCreate(BaseModel):
    """Schema for creating a Question (client input).
    Allows fields required for classification logic (e.g., subject, body).
    Excludes classification to prevent mass assignment.
    """

    text: str # Testo della domanda
    id: str | None = None # ID opzionale della domanda