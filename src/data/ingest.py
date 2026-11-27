import csv
import os
import time
import uuid
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
import requests
from sentence_transformers import SentenceTransformer

CSV_FOLDER = "data/raw/*.csv"
COLLECTION_NAME = "vgc_champions"
POKE_PASTE_COLS = "Pokepaste"
NAME_COLS = "Full Name"
EVENT_DESCRIPTION_COLS = "Team Description"

# Connecting to Qdrant Cloud
load_dotenv()
client = QdrantClient (
    url = os.getenv("QDRANT_URL"), api_key = os.getenv("QDRANT_API_KEY")
)

# Load Embedding model
model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", truncate_dim=512)


def _parse_pokemon_block(block: str) -> dict:
    """Parse a single Pokepasre Pokemon block into a structured field"""
    lines = [line.strip() for line in block.strip().striplines() if line.strip()]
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
        elif line.startswith(" -"):
            moves.append(line[2:].strip())
    
    return {
        "species" : species.strip(),
        "item" : item.strip() if item else None,
        "ability" : ability,
        "level" : level,
        "evs" : evs,
        "nature" : nature,
        "moves" : moves,
    }

def chunk_teams(poke_paste_json, meta):
    """Creates one full team chunk + individual pokemon chunks"""
    chunks = []
    raw_paste = poke_paste_json.get("paste", "").strip()
    if not raw_paste:
        return chunks
    
