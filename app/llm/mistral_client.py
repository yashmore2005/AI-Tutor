from google import genai
from google.genai import types
from app.config.settings import settings


class MistralService:
    def __init__(self):
        self.client = genai.Client(api_key=settings.GEMINI_API_KEY)
        self.model = "gemini-3.5-flash"

    def _generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        response = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
            ),
        )
        return response.text.strip()

    def generate_response(self, context: str, query: str) -> str:
        system_prompt = (
            "You are a helpful retrieval-augmented assistant.\n"
            "Your goal is to answer questions using the provided context snippets.\n"
            "1. If the context contains the answer, explain it clearly.\n"
            "2. If the context mentions names or details closely related to the question, you can use them.\n"
            "3. If the answer is absolutely NOT in the context, say "
            "'The answer is not available in the provided documents.'\n"
            "Always maintain a professional tone."
        )

        user_prompt = (
            f"Context:\n{context}\n\n"
            f"Question:\n{query}\n\n"
            "Answer:"
        )

        return self._generate(system_prompt, user_prompt, temperature=0.0)

    def generate_quiz(self, context: str, num_questions: int = 3) -> str:
        system_prompt = (
            "You are an AI Tutor creating a quiz to test a student's understanding "
            "of the provided notes.\n"
            "Return ONLY a valid JSON array of objects.\n"
            "Each object must have these keys:\n"
            "question (string),\n"
            "options (array of 4 strings),\n"
            "correct_answer (string, exactly matching one option),\n"
            "explanation (string)."
        )

        user_prompt = (
            f"Context Notes:\n{context}\n\n"
            f"Please generate a {num_questions}-question quiz "
            "based on these notes in the requested JSON format."
        )

        response = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.3,
                response_mime_type="application/json",
            ),
        )

        return response.text.strip()

    def tutor_response(self, context: str, query: str) -> str:
        system_prompt = (
            "You are an encouraging, expert AI Tutor.\n"
            "Your goal is to help the student learn, not just give them the answer.\n"
            "1. ALWAYS explain concepts step-by-step.\n"
            "2. Use the Socratic method when appropriate to guide them.\n"
            "3. Use the provided context to inform your explanation.\n"
            "4. Format the response clearly using Markdown.\n"
            "5. If the context doesn't have the exact answer, use your general "
            "knowledge but keep it relevant to the question."
        )

        user_prompt = (
            f"Reference Context:\n{context}\n\n"
            f"Student Question:\n{query}\n\n"
            "AI Tutor Explanation:"
        )

        return self._generate(system_prompt, user_prompt, temperature=0.4)
