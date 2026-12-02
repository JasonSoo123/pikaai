import csv
import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer
import re
import uuid

CSV_FOLDER = "data/raw/*.csv"
COLLECTION_NAME = "vgc_champions"
POKE_PASTE_COLS = "Pokepaste"
NAME_COLS = "Full Name"
EVENT_DESCRIPTION_COLS = "Team Description"
HEADER_ROW_INDEX_CSV = 2

EMBED_BATCH_SIZE = 32
UPSERT_BATCH_SIZE = 128

ID_NAMESPACE = uuid.NAMESPACE_DNS

# Load .env
load_dotenv()

def get_qdrant_client() -> QdrantClient:
    """Get a Qdrant client using environment variables for URL and API key."""
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    if not url:
        raise ValueError("Missing QDRANT_URL environment variable.")
    return QdrantClient(url=url, api_key=api_key)


def get_embedding_model() -> SentenceTransformer:
    """Get the sentence transformer model for embeddings."""
    return SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", truncate_dim=512)

def make_point_id(source_file : str, row_index : int, chunk_type : str, slot_index : int) -> str:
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


def chunk_teams(poke_paste_json, meta):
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

    parsed_mons = []
    for block in raw_blocks:
        parsed = _parse_pokemon_block(block)
        if parsed.get("species"):
            parsed_mons.append(parsed)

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
            "chunk_type": "full_team",
            "title": title,
            "author": author,
            "notes": notes,
            "pokemon_species": species_list,
            "paste": normalized_paste,
        },
    })

    for idx, mon in enumerate(parsed_mons):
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


if __name__ == "__main__":
    print("Running ingestion script...")