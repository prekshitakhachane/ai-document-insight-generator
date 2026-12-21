"""RAG orchestration service with configurable OpenAI and Gemini LLM providers."""

import logging
from typing import Protocol

from app.core.config import Settings
from app.core.exceptions import AppError, LLMError
from app.models.schemas import ChatAskResponse
from app.prompts.qa_prompt import SYSTEM_PROMPT, build_qa_user_prompt
from app.services.retrieval_service import RetrievalService
from app.services.session_service import SessionService

logger = logging.getLogger(__name__)

NO_CONTEXT_MESSAGE = (
    "I could not find enough information in the uploaded documents to answer this question."
)


class LLMProvider(Protocol):
    """Protocol for pluggable LLM chat completion providers."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a response string given system and user prompts."""
        ...


class OpenAILLMProvider:
    """OpenAI Chat Completions provider."""

    def __init__(
        self,
        api_key: str | None,
        model: str,
        temperature: float = 0.1,
        timeout_seconds: int = 30,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._temperature = temperature
        self._timeout = timeout_seconds

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if not self._api_key or self._api_key == "your_openai_api_key_here":
            raise LLMError("OPENAI_API_KEY is not configured.", status_code=503)

        try:
            from openai import APITimeoutError, OpenAI

            client = OpenAI(api_key=self._api_key, timeout=self._timeout)
            response = client.chat.completions.create(
                model=self._model,
                temperature=self._temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = response.choices[0].message.content
            if not content:
                raise LLMError("OpenAI returned an empty response.")
            return content.strip()
        except LLMError:
            raise
        except APITimeoutError as exc:
            logger.warning("OpenAI request timed out")
            raise LLMError("LLM request timed out. Please try again.", status_code=504) from exc
        except Exception as exc:
            logger.exception("OpenAI API request failed")
            raise LLMError("Failed to generate answer from OpenAI provider.") from exc


class GeminiLLMProvider:
    """Google Gemini provider via `google-genai` SDK."""

    def __init__(
        self,
        api_key: str | None,
        model: str,
        temperature: float = 0.1,
        timeout_seconds: int = 30,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._temperature = temperature
        self._timeout = timeout_seconds

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if not self._api_key or self._api_key == "your_gemini_api_key_here":
            raise LLMError("GEMINI_API_KEY is not configured.", status_code=503)

        try:
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=self._api_key,
                http_options={"timeout": self._timeout * 1000},
            )
            response = client.models.generate_content(
                model=self._model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=self._temperature,
                ),
            )
            if not response.text:
                raise LLMError("Gemini returned an empty response.")
            return response.text.strip()
        except LLMError:
            raise
        except TimeoutError as exc:
            logger.warning("Gemini request timed out")
            raise LLMError("LLM request timed out. Please try again.", status_code=504) from exc
        except Exception as exc:
            logger.exception("Gemini API request failed")
            raise LLMError("Failed to generate answer from Gemini provider.") from exc


def create_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate the configured LLM provider from Settings."""
    if settings.llm_provider == "openai":
        return OpenAILLMProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if settings.llm_provider == "gemini":
        return GeminiLLMProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    raise LLMError(f"Unsupported LLM provider: {settings.llm_provider}", status_code=500)


class RAGService:
    """Orchestrates semantic retrieval, prompt construction, LLM generation, and sessions."""

    def __init__(
        self,
        retrieval_service: RetrievalService,
        llm_provider: LLMProvider,
        session_service: SessionService,
    ) -> None:
        self._retrieval_service = retrieval_service
        self._llm_provider = llm_provider
        self._session_service = session_service

    def ask(
        self,
        question: str,
        document_ids: list[str] | None = None,
        session_id: str | None = None,
        top_k: int | None = None,
    ) -> ChatAskResponse:
        """Answer a user question grounded in retrieved document chunks."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise AppError("Question cannot be empty.", status_code=400)

        active_session_id, history = self._session_service.get_turns_or_empty(session_id)
        sources = self._retrieval_service.search(
            query=cleaned_question,
            document_ids=document_ids,
            top_k=top_k,
        )

        if not sources:
            self._session_service.add_turn(
                session_id=active_session_id,
                question=cleaned_question,
                answer=NO_CONTEXT_MESSAGE,
                sources=[],
            )
            return ChatAskResponse(
                session_id=active_session_id,
                question=cleaned_question,
                answer=NO_CONTEXT_MESSAGE,
                sources=[],
                has_sufficient_context=False,
            )

        user_prompt = build_qa_user_prompt(
            question=cleaned_question,
            sources=sources,
            history=history,
        )
        answer = self._llm_provider.generate(SYSTEM_PROMPT, user_prompt)

        self._session_service.add_turn(
            session_id=active_session_id,
            question=cleaned_question,
            answer=answer,
            sources=sources,
        )

        return ChatAskResponse(
            session_id=active_session_id,
            question=cleaned_question,
            answer=answer,
            sources=sources,
            has_sufficient_context=True,
        )
