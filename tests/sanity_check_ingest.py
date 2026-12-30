"""Standalone Qdrant sanity check for the ingested VGC RAG collection.

This script connects to the same Qdrant collection that ``src/data/ingest.py``
writes to, using the same settings from ``configs/ragn_config.yaml``. It prints
collection health, point counts per data type, sample payloads, and runs a few
semantic search smoke tests so you can verify the ingestion actually worked.

Run with:
    python tests/sanity_check_ingest.py
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchText,
    MatchValue,
    PayloadSchemaType,
)
from sentence_transformers import SentenceTransformer

# Make `src` importable when running this file directly from the tests folder.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.ingest import DEFAULT_CONFIG_PATH, load_rag_config  # noqa: E402

# Map the config section names (from ragn_config.yaml) to the doc_type strings
# that src/data/ingest.py writes into Qdrant payloads.
DOC_TYPE_BY_SECTION = {
    "pokepastes": "pokepaste",
    "rulebooks": "rulebook",
    "tournaments": "tournament",
    "strategy_guides": "strategy_guides",
}

# Payload fields that can be very long (lists of items/pokemon, full paste
# text, etc.). These get truncated when printing so the output stays readable.
LONG_PAYLOAD_FIELDS = (
    "text", "body_text", "paste", "new_items", "items", "legal_items",
    "legal_pokemon", "pokemon", "all_mega_evolutions", "new_pokemon",
    "new_mega_pokemon", "other_changes", "moves",
)

# The readable text lives under a different payload key depending on the doc
# type. We try these in order when we need a short text snippet for printing.
TEXT_PAYLOAD_KEYS = ("body_text", "text", "paste", "content", "raw_text", "page_content")

# Preferred text key per doc type (tried first before the generic fallbacks).
TEXT_KEYS_BY_DOC_TYPE = {
    "strategy_guides": ("body_text", "text"),
    "pokepaste": ("text", "paste", "raw_text"),
    "rulebook": ("text",),
}

# The chunk_type that rulebook ingestion uses for the full legal Pokemon list.
LEGAL_POKEMON_CHUNK_TYPE = "legal_pokemon"

# Pelipper smoke test settings.
PELIPPER_QUERY = "Pelipper Drizzle rain team"
PELIPPER_NAME = "Pelipper"

# Field on pokepaste points that holds the full Pokepaste text (species, items,
# moves). It is NOT in ragn_config.yaml's payload_indexes, so server-side
# MatchText on it requires a TEXT index to exist first.
POKEPASTE_TEXT_FIELD = "paste"


def truncate(value, max_len: int = 120) -> str:
    """Shorten a value for printing so long lists/text don't flood the screen."""
    if isinstance(value, (list, tuple)):
        value = ", ".join(str(v) for v in value)
    if value is None:
        return ""
    text = str(value)
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


def summarize_payload(payload: dict, max_fields: int = 10) -> str:
    """Build a compact one-line summary of a Qdrant point's payload.

    Long fields are truncated. Useful for quickly scanning sample points.
    """
    parts = []
    for i, (key, value) in enumerate(payload.items()):
        if i >= max_fields:
            remaining = len(payload) - max_fields
            parts.append(f"... ({remaining} more fields)")
            break
        if key in LONG_PAYLOAD_FIELDS:
            parts.append(f"{key}={truncate(value)}")
        else:
            parts.append(f"{key}={value}")
    return " | ".join(parts)


def text_snippet(payload: dict, doc_type=None, max_len: int = 150) -> str:
    """Return a short readable text snippet from a Qdrant payload.

    The text key differs by doc type (rulebook -> text, pokepaste -> text/paste,
    strategy_guides -> body_text), so we try the doc-type-preferred keys first,
    then fall back across all known text keys.
    """
    if not isinstance(payload, dict):
        return ""

    keys = list(TEXT_KEYS_BY_DOC_TYPE.get(doc_type, ()))
    # Add any generic text keys we haven't already tried.
    for key in TEXT_PAYLOAD_KEYS:
        if key not in keys:
            keys.append(key)

    for key in keys:
        value = payload.get(key)
        if value:
            return truncate(value, max_len)
    return ""


def pokepaste_team_roster(payload: dict) -> str:
    """Return a readable Pokemon team roster from a pokepaste payload.

    full_team chunks carry pokemon_species (a list); pokemon chunks carry a
    single species. Returns an empty string if neither is present.
    """
    if not isinstance(payload, dict):
        return ""

    species_list = payload.get("pokemon_species")
    if isinstance(species_list, (list, tuple)) and species_list:
        return ", ".join(str(s) for s in species_list)

    species = payload.get("species")
    if species:
        return str(species)

    return ""


def print_hit(hit, doc_type: str = None, show_roster: bool = False) -> None:
    """Print one search hit: score, doc_type, chunk_type, event, and a snippet.

    If show_roster is True (pokepaste hits), also print the team roster.
    """
    payload = hit.payload or {}
    roster = ""
    moves_str = ""
    if show_roster:
        roster = pokepaste_team_roster(payload)
        moves = payload.get("moves")
        if isinstance(moves, (list, tuple)):
            moves_str = f" | moves: {', '.join(moves)}"

    print(
        f"  score={hit.score:.4f} "
        f"doc_type={payload.get('doc_type')} "
        f"chunk_type={payload.get('chunk_type')} "
        f"event={payload.get('event')} | "
        f"team: {roster}{moves_str} | "
        f"{text_snippet(payload, doc_type)}"
    )


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Load environment and config (same as src/data/ingest.py)
    # ------------------------------------------------------------------
    load_dotenv()
    config = load_rag_config(DEFAULT_CONFIG_PATH)

    vdb_cfg = config["vector_db"]
    collection_name = vdb_cfg["collection_name"]
    payload_indexes = vdb_cfg.get("payload_indexes", [])

    emb_cfg = config["embedding"]
    model_name = emb_cfg["model_name"]
    vector_size = emb_cfg.get("truncate_dim")

    # Which doc_types to check, derived from the config's ingestion sections.
    ingestion_cfg = config.get("ingestion", {})
    doc_types = [
        DOC_TYPE_BY_SECTION[section]
        for section in ingestion_cfg.keys()
        if section in DOC_TYPE_BY_SECTION
    ]

    print(f"Connecting to Qdrant collection '{collection_name}' ...")
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    if not url:
        print("ERROR: QDRANT_URL environment variable is not set.")
        return
    client = QdrantClient(url=url, api_key=api_key)
    model = SentenceTransformer(model_name, truncate_dim=vector_size)

    # ------------------------------------------------------------------
    # 2. Collection health
    # ------------------------------------------------------------------
    if not client.collection_exists(collection_name=collection_name):
        print(f"ERROR: collection '{collection_name}' does not exist.")
        return

    collection_info = client.get_collection(collection_name=collection_name)
    points_count = collection_info.points_count
    payload_schema = collection_info.payload_schema or {}
    indexed_fields = list(payload_schema.keys())

    print(f"\nCollection: {collection_name}")
    print(f"Total points: {points_count}")
    print(f"Indexed payload fields ({len(indexed_fields)}): {indexed_fields}")

    # Warn if commonly filtered fields are missing keyword indexes.
    common_filter_fields = ["doc_type", "chunk_type", "event"]
    missing = [f for f in common_filter_fields if f not in payload_indexes]
    if missing:
        print(f"WARNING: commonly filtered fields missing keyword indexes: {missing}")
    else:
        print("All commonly filtered fields (doc_type, chunk_type, event) are indexed.")

    # ------------------------------------------------------------------
    # 3. Per doc_type counts + one sample each
    # ------------------------------------------------------------------
    print("\n--- Per doc_type counts and samples ---")
    for doc_type in doc_types:
        count_filter = Filter(
            must=[FieldCondition(key="doc_type", match=MatchValue(value=doc_type))]
        )
        count_result = client.count(
            collection_name=collection_name, count_filter=count_filter
        )
        count = count_result.count

        records, _ = client.scroll(
            collection_name=collection_name,
            scroll_filter=count_filter,
            limit=1,
            with_payload=True,
            with_vectors=False,
        )

        print(f"\n[{doc_type}] points: {count}")
        if records:
            sample = records[0].payload
            print(f"  sample payload: {summarize_payload(sample)}")

    # ------------------------------------------------------------------
    # 4. Targeted legal_pokemon rulebook chunk check
    # ------------------------------------------------------------------
    legal_pokemon_filter = Filter(
        must=[
            FieldCondition(key="doc_type", match=MatchValue(value="rulebook")),
            FieldCondition(
                key="chunk_type", match=MatchValue(value=LEGAL_POKEMON_CHUNK_TYPE)
            ),
        ]
    )
    legal_count_result = client.count(
        collection_name=collection_name, count_filter=legal_pokemon_filter
    )
    legal_count = legal_count_result.count
    legal_records, _ = client.scroll(
        collection_name=collection_name,
        scroll_filter=legal_pokemon_filter,
        limit=1,
        with_payload=True,
        with_vectors=False,
    )
    print(f"\n[rulebook / {LEGAL_POKEMON_CHUNK_TYPE}] points: {legal_count}")
    if legal_records:
        sample = legal_records[0].payload
        print(f"  payload keys: {sorted(sample.keys())}")
        print(f"  sample payload: {summarize_payload(sample)}")

    # ------------------------------------------------------------------
    # 5. Semantic search smoke tests
    # ------------------------------------------------------------------
    print("\n--- Semantic search smoke tests (top 3) ---")

    strategy_guides_doc_type = DOC_TYPE_BY_SECTION["strategy_guides"]
    rulebook_doc_type = DOC_TYPE_BY_SECTION["rulebooks"]

    search_cases = [
        (
            "When should I use Protect in a VGC battle?",
            Filter(
                must=[
                    FieldCondition(
                        key="doc_type",
                        match=MatchValue(value=strategy_guides_doc_type),
                    )
                ]
            ),
        ),
        (
            "What Pokemon are legal in Regulation M-B?",
            Filter(
                must=[
                    FieldCondition(
                        key="doc_type", match=MatchValue(value=rulebook_doc_type)
                    ),
                    FieldCondition(
                        key="chunk_type",
                        match=MatchValue(value=LEGAL_POKEMON_CHUNK_TYPE),
                    ),
                ]
            ),
        ),
        (
            PELIPPER_QUERY,
            Filter(
                must=[
                    FieldCondition(
                        key="doc_type", match=MatchValue(value="pokepaste")
                    ),
                    FieldCondition(
                        key="chunk_type", match=MatchValue(value="full_team")
                    ),
                    FieldCondition(
                        key=POKEPASTE_TEXT_FIELD,
                        match=MatchText(text=PELIPPER_NAME),
                    ),
                ]
            ),
        ),
    ]

    for query_text, query_filter in search_cases:
        query_vector = model.encode([query_text])[0].tolist()

        # --- Pelipper test: needs a TEXT index on 'paste' for MatchText ------
        if query_text == PELIPPER_QUERY:
            print(f"\nQuery: {query_text!r} (filtered pokepaste + MatchText '{PELIPPER_NAME}')")

            # 'paste' isn't in payload_indexes, so create a TEXT index on demand.
            if POKEPASTE_TEXT_FIELD not in indexed_fields:
                print(f"  Creating TEXT payload index for '{POKEPASTE_TEXT_FIELD}' ...")
                try:
                    client.create_payload_index(
                        collection_name=collection_name,
                        field_name=POKEPASTE_TEXT_FIELD,
                        field_schema=PayloadSchemaType.TEXT,
                    )
                    indexed_fields.append(POKEPASTE_TEXT_FIELD)
                    print("  Index created.")
                except Exception as exc:  # noqa: BLE001
                    print(f"  WARNING: could not create index: {exc}")

            try:
                response = client.query_points(
                    collection_name=collection_name,
                    query=query_vector,
                    query_filter=query_filter,
                    limit=3,
                    with_payload=True,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"  ERROR: server-side match on '{POKEPASTE_TEXT_FIELD}' failed: {exc}")
                print("  Reminder: create a payload index so full-text matching works:")
                print(
                    f"    client.create_payload_index("
                    f"collection_name='{collection_name}', "
                    f"field_name='{POKEPASTE_TEXT_FIELD}', "
                    f"field_schema=PayloadSchemaType.TEXT)"
                )
                print("    (or index 'pokemon_species'/'species' as KEYWORD and MatchValue instead.)")
                continue

            hits = response.points
            if not hits:
                print("  (no pokepaste points contain Pelipper)")
                continue
            for hit in hits:
                print_hit(hit, doc_type="pokepaste", show_roster=True)
            continue

        # --- General smoke tests (strategy_guides, legal_pokemon, unfiltered) --
        response = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=3,
            with_payload=True,
        )
        hits = response.points

        filter_label = "filtered" if query_filter else "unfiltered"
        print(f"\nQuery: {query_text!r} ({filter_label})")
        if not hits:
            print("  (no hits)")
            continue
        for hit in hits:
            print_hit(hit)


if __name__ == "__main__":
    main()

