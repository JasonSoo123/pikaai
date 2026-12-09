import csv
import os
from pathlib import Path
import re
import uuid
import yaml
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams, PayloadSchemaType
from sentence_transformers import SentenceTransformer

DEFAULT_CONFIG_PATH = Path("configs/ragn_config.yaml")
ID_NAMESPACE = uuid.NAMESPACE_DNS

def load_rag_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict:
    """Load RAG, embedding, and chunking configuration from YAML."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def get_qdrant_client() -> QdrantClient:
    """Get a Qdrant client using environment variables for URL and API key."""
    load_dotenv()
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    if not url:
        raise ValueError("Missing QDRANT_URL environment variable.")
    return QdrantClient(url=url, api_key=api_key)

def get_embedding_model(config: dict) -> SentenceTransformer:
    """Initialize the embedding model from ragn_config.yaml."""
    emb_cfg = config["embedding"]
    return SentenceTransformer(emb_cfg["model_name"], truncate_dim=emb_cfg.get("truncate_dim"))

def make_point_id(source_file: str, row_index: int, chunk_type: str, slot_index: int) -> str:
    """Generate a unique point ID for Qdrant based on source file, row index, chunk type, and slot index."""
    base_id = f"{source_file}:{row_index}:{chunk_type}:{slot_index}"
    return str(uuid.uuid5(ID_NAMESPACE, base_id))

def _parse_pokemon_block(block: str) -> dict:
    """Parse a single Pokepaste Pokemon block into structured fields."""
    lines = [line.strip() for line in block.strip().splitlines() if line.strip()]
    if not lines:
        return {}

    if " @ " in lines[0]:
        species, item = lines[0].split(" @ ", 1)
    else:
        species, item = lines[0], None

    ability = None
    level = None
    evs = None
    nature = None
    moves = []

    for line in lines[1:]:
        if line.startswith("Ability:"):
            ability = line.split("Ability:", 1)[1].strip()
        elif line.startswith("Level:"):
            level = line.split("Level:", 1)[1].strip()
        elif line.startswith("EVs:"):
            evs = line.split("EVs:", 1)[1].strip()
        elif line.endswith("Nature"):
            nature = line.split("Nature")[0].strip()
        elif line.startswith("- "):
            moves.append(line[2:].strip())

    return {
        "species": species.strip(),
        "item": item.strip() if item else None,
        "ability": ability,
        "level": level,
        "evs": evs,
        "nature": nature,
        "moves": moves,
        "raw_text": "\n".join(lines),
    }


def chunk_teams(poke_paste_json: dict, meta: dict) -> list[dict]:
    """Creates one full team chunk + individual pokemon chunks."""
    chunks = []

    if not isinstance(poke_paste_json, dict):
        return chunks

    raw_paste = poke_paste_json.get("paste", "").strip()
    if not raw_paste:
        return chunks

    base_meta = dict(meta) if meta else {}
    author = poke_paste_json.get("author")
    notes = poke_paste_json.get("notes")
    title = poke_paste_json.get("title")

    normalized_paste = raw_paste.replace("\r\n", "\n").strip()
    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n", normalized_paste) if b.strip()]

    parsed_mons = [
        parsed for block in raw_blocks if (parsed := _parse_pokemon_block(block)).get("species")
    ]
    if not parsed_mons:
        return chunks

    species_list = [m["species"] for m in parsed_mons]
    team_header_parts = [p for p in [title, f"Author: {author}" if author else None, notes] if p]
    team_context_prefix = "\n".join(team_header_parts)

    full_team_text = (
        f"{team_context_prefix}\n\n{normalized_paste}"
        if team_context_prefix
        else normalized_paste
    )
    chunks.append({
        "text": full_team_text,
        "payload": {
            **base_meta,
            "doc_type": "pokepaste",
            "chunk_type": "full_team",
            "title": title,
            "author": author,
            "notes": notes,
            "pokemon_species": species_list,
            "paste": normalized_paste,
        },
    })

    for mon in parsed_mons:
        mon_text_lines = []
        if title:
            mon_text_lines.append(f"Team: {title}")
        if notes:
            mon_text_lines.append(notes)
        if mon_text_lines:
            mon_text_lines.append("")
        mon_text_lines.append(mon["raw_text"])

        chunks.append({
            "text": "\n".join(mon_text_lines),
            "payload": {
                **base_meta,
                "doc_type": "pokepaste",
                "chunk_type": "pokemon",
                "title": title,
                "author": author,
                "notes": notes,
                "species": mon["species"],
                "item": mon["item"],
                "ability": mon["ability"],
                "level": mon["level"],
                "evs": mon["evs"],
                "nature": mon["nature"],
                "moves": mon["moves"],
                "paste": mon["raw_text"],
            },
        })

    return chunks

def ensure_payload_indexes(client: QdrantClient, config: dict) -> None:
    """Create keyword payload indexes if they do not already exist."""
    vdb_cfg = config["vector_db"]
    collection_name = vdb_cfg["collection_name"]
    existing_indexes = client.get_payload_indexes(collection_name=collection_name)
    for field in vdb_cfg.get("payload_indexes", []):
        if field not in existing_indexes:
            print(f"Creating payload index for field '{field}' in collection '{collection_name}'...")
            client.create_payload_index(collection_name=collection_name,
                                        field_name=field, field_schema=PayloadSchemaType.KEYWORD,
            )

def ensure_collection(client: QdrantClient, config: dict) -> None:
    """Ensure the Qdrant collection exists with the specified vector parameters."""
    vdb_cfg = config["vector_db"]
    collection_name = vdb_cfg["collection_name"]
    distance_name = vdb_cfg.get("distance", "Cosine").upper()
    vector_size = config["embedding"]["truncate_dim"]
    
    if not client.collection_exists(collection_name=collection_name):
        print(f"Creating Qdrant collection '{collection_name}' with vector size {vector_size} and distance '{distance_name}'...")
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance[distance_name],
            ),
        )

def run_ingest_pokepaste(client: QdrantClient, model: SentenceTransformer) -> None:
    """Run the ingestion of Pokepaste data into Qdrant."""
    print("Ingesting Pokepaste data into Qdrant...")

def run_ingest_rulebooks(client: QdrantClient, model: SentenceTransformer) -> None:
    """Run the ingestion of rulebook data into Qdrant."""
    print("Ingesting rulebook data into Qdrant...")

def run_ingest_tournaments(client: QdrantClient, model: SentenceTransformer) -> None:
    """Run the ingestion of tournament data into Qdrant."""
    print("Ingesting tournament data into Qdrant...")

def run_ingest_all(client: QdrantClient, model: SentenceTransformer) -> None:
    """Run the ingestion of all data sources into Qdrant."""
    run_ingest_pokepaste(client, model)
    run_ingest_rulebooks(client, model)
    run_ingest_tournaments(client, model)
    
if __name__ == "__main__":
    print("Ingesting data into Qdrant...")