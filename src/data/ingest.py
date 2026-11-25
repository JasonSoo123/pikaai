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

# Creates one full team chunk + individual pokemon chunks
def chunk_teams(poke_paste_json, meta):
    chunks = []
    raw_paste = poke_paste_json.get("paste", "").strip()
    if not raw_paste:
        return chunks
    
