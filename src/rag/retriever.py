import os
from typing import Any

from qdrant_client import QdrantClient, models
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()  # Load environment variables from .env file

TEXT_PAYLOAD_KEYS = ("text", "content", "raw_text", "page_content")

class QdrantRetriever:
    def __init__(
        self,
        collection_name: str,
        model_name: str,
        url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        """Initialize Qdrant client, embedding model, and collection config."""
        ...

    def _build_filter(
        self,
        doc_type: str | None = None,
        chunk_type: str | None = None,
        event: str | None = None,
        pokemon: str | None = None,
        pokemon_field: str = "text",
    ) -> Any:
        """Assemble metadata-first Qdrant filter conditions from optional arguments."""
        ...

    @staticmethod
    def _extract_text(payload: dict[str, Any]) -> str:
        """Resolve and return the text body across known payload key fallbacks."""
        ...

    def retrieve(
        self,
        query: str,
        doc_type: str | None = None,
        chunk_type: str | None = None,
        event: str | None = None,
        pokemon: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Embed the query, run filtered vector search, and return normalized results."""
        ...

