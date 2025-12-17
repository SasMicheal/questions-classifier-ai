from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

# App modules
from app.config import get_settings
from app.models.question import QuestionCreate
from app.models.subject import Subject

settings = get_settings()


class QuestionClassificationResult(BaseModel):
    """Structured result of a question classification."""

    predicted_subject: Subject
    reasoning: str | None = None


class QuestionClassifierAgent:
    """LLM-based classifier that returns a structured result."""

    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.openai_model or "gpt-5-mini",
            api_key=settings.openai_api_key,
            temperature=settings.openai_temperature,
            base_url=settings.openai_base_url or "https://api.openai.com/v1",
            timeout=60,
            max_retries=1,
        )

        subject_list = "\n".join(f"- {s.value}" for s in Subject)

        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an AI assistant for classifying questions by subject.\n"
                    "Your task is to classify each question into one subject from the following list:\n\n"
                    f"{subject_list}\n\n"
                    "Choose one and only one.\n"
                    "If you see a question with a subject that is not on the list, enter “Unknown”\n"
                    "Return ONLY valid JSON matching the given schema.",
                ),
                (
                    "human",
                    "Question: {question_text}\nID: {question_id}",
                ),
            ]
        )

        # Ask the model to produce a `QuestionClassificationResult` directly
        self.chain = self.prompt | self.llm.with_structured_output(QuestionClassificationResult)

    def classify(self, question: QuestionCreate) -> QuestionClassificationResult | None:
        """Classify a question into a subject and return a structured result."""
        try:
            return self.chain.invoke(
                {
                    "question_text": question.text,
                    "question_id": question.id or "",
                }
            )
        except Exception as e:
            print(f"[agent] classification error: {e}")
            return None
