"""Semantic search, RAG Q&A, and session history endpoints."""

from fastapi import APIRouter, Depends

from app.core.dependencies import AppContainer, get_container
from app.models.schemas import (
    ChatAskRequest,
    ChatAskResponse,
    SearchRequest,
    SearchResponse,
    SessionHistoryResponse,
)

router = APIRouter(prefix="/api/v1", tags=["Search & Q&A"])


@router.post("/search", response_model=SearchResponse)
def semantic_search(
    request: SearchRequest,
    container: AppContainer = Depends(get_container),
) -> SearchResponse:
    """Perform semantic vector search across uploaded documents."""
    results = container.retrieval_service.search(
        query=request.query,
        document_ids=request.document_ids,
        top_k=request.top_k,
    )
    return SearchResponse(query=request.query, results=results, total=len(results))


@router.post("/chat/ask", response_model=ChatAskResponse)
def ask_question(
    request: ChatAskRequest,
    container: AppContainer = Depends(get_container),
) -> ChatAskResponse:
    """Answer a natural language question using retrieved document context."""
    return container.rag_service.ask(
        question=request.question,
        document_ids=request.document_ids,
        session_id=request.session_id,
        top_k=request.top_k,
    )


@router.get("/sessions/{session_id}", response_model=SessionHistoryResponse)
def get_session_history(
    session_id: str,
    container: AppContainer = Depends(get_container),
) -> SessionHistoryResponse:
    """Retrieve Q&A history for a conversation session."""
    turns = container.session_service.get_turns(session_id)
    return SessionHistoryResponse(session_id=session_id, turns=turns)


@router.delete("/sessions/{session_id}")
def delete_session_history(
    session_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, str]:
    """Delete conversation history for a session."""
    container.session_service.delete_session(session_id)
    return {"message": f"Session '{session_id}' deleted."}
