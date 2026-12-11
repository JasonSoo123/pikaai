import csv
import json
import argparse
import requests
import glob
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
INGESTED_FILES_PATH = Path("data/ingested_files.json")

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

def extract_rules(html_content: str) -> str:
    """Extract the rulebook text from HTML content."""
    # Placeholder implementation; actual extraction logic will depend on the HTML structure.
    return html_content
    
def chunk_rules(rules: str, meta: dict) -> list[dict]:
    """Chunk the rulebook text into smaller pieces for ingestion."""
    chunks = []
    return chunks

def ensure_payload_indexes(client: QdrantClient, config: dict) -> None:
    """Create keyword payload indexes if they do not already exist."""
    vdb_cfg = config["vector_db"]
    collection_name = vdb_cfg["collection_name"]
    existing_indexes = client.get_collection(collection_name=collection_name).payload_schema or {}
    for field in vdb_cfg.get("payload_indexes", []):
        if field not in existing_indexes:
            print(f"Creating payload index for field '{field}' in collection '{collection_name}'...")
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field,
                field_schema=PayloadSchemaType.KEYWORD,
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

def run_ingest_pokepaste(client: QdrantClient, model: SentenceTransformer, config: dict) -> None:
    """Run the ingestion of Pokepaste data into Qdrant."""
    print("Ingesting Pokepaste data into Qdrant...")
    csv_files = sorted(glob.glob(config["ingestion"]["pokepastes"]["csv_glob"]))
    if not csv_files:
        print("No Pokepaste CSV files found. Skipping ingestion.")
        return
    
    raw_state = (
        INGESTED_FILES_PATH.read_text(encoding='utf-8').strip()
        if INGESTED_FILES_PATH.exists()
        else ""
    )
    
    ingested_files = set(json.loads(raw_state)) if raw_state else set()
    total_upserted = 0
    
    with requests.Session() as session:
        for file_path in csv_files:
            if Path(file_path).name in ingested_files:
                print(f"Skipping already ingested file: {file_path}")
                continue
            
            file_records: list[dict] = []
            print(f"Processing Pokepaste CSV file: {file_path}")
            with open(file_path, newline='', encoding='utf-8-sig') as csvfile:
                raw_reader = csv.reader(csvfile)
                header_rows = [
                    next(raw_reader, [])
                    for _ in range(config["ingestion"]["pokepastes"]["header_row_index"])
                ]

                cell = header_rows[0][1] if len(header_rows) > 0 and len(header_rows[0]) > 1 else ""
                csv_format = cell.split("(", 1)[1].split(")", 1)[0].strip() if "(" in cell and ")" in cell else None
                format_slug = re.sub(r"\s+", "_", csv_format.lower()) if csv_format else None
                
                reader = csv.DictReader(csvfile)
                for row_index, row in enumerate(reader):
                    url = (row.get(config["ingestion"]["pokepastes"]["columns"]["pokepaste"]) or "").strip()
                    if not url:
                        continue
                    json_url = f"{url}/json"
                    try:
                        response = session.get(json_url, timeout=10)
                        response.raise_for_status()
                        poke_paste_json = response.json()
                    except (requests.RequestException, ValueError) as exc:
                        print(f"[{Path(file_path).name} row {row_index}] Failed '{json_url}': {exc}")
                        continue
                    
                    raw_event = (row.get(config["ingestion"]["pokepastes"]["columns"]["event"]) or "").strip()
                    event_slug = re.sub(r"\s+", "_", raw_event.lower()) if raw_event else None
                    
                    meta = {"source_file": Path(file_path).name,
                            "player_name": (row.get(config["ingestion"]["pokepastes"]["columns"]["full_name"]) or "").strip() or None,
                            "team_description": (row.get(config["ingestion"]["pokepastes"]["columns"]["team_description"]) or "").strip() or None,
                            "event": event_slug,
                            "format" : format_slug,
                        }
                    chunks = chunk_teams(poke_paste_json, meta)
                    for slot_index, chunk in enumerate(chunks):
                        point_id = make_point_id(
                            source_file=meta["source_file"],
                            row_index=row_index,
                            chunk_type=chunk["payload"]["chunk_type"],
                            slot_index=slot_index,
                        )
                        file_records.append({
                            "id": point_id,
                            "text": chunk["text"],
                            "payload": chunk["payload"],
                        })
                        
                if not file_records:
                    print(f"No valid records found in file: {file_path}. not marking as ingested.")
                    continue
                
                embeddings = model.encode(
                    [record["text"] for record in file_records],
                    batch_size = config["embedding"]["batch_size"],
                    normalize_embeddings=config["embedding"].get("normalize_embeddings", True),
                    show_progress_bar=True,
                )
                
                points = [
                    PointStruct(
                        id=record["id"],
                        vector=vec.tolist(),
                        payload=record["payload"],
                    )
                    for record, vec in zip(file_records, embeddings)
                ]
                
                for start in range(0, len(points), config["vector_db"]["upsert_batch_size"]):
                    batch = points[start:start + config["vector_db"]["upsert_batch_size"]]
                    client.upsert(
                        collection_name=config["vector_db"]["collection_name"],
                        points=batch,
                    )
                
                ingested_files.add(Path(file_path).name)
                INGESTED_FILES_PATH.parent.mkdir(parents=True, exist_ok=True)
                INGESTED_FILES_PATH.write_text(json.dumps(sorted(ingested_files), indent=2), encoding='utf-8')
                total_upserted += len(points)
                print(f"Successfully ingested {len(points)} points from file: {Path(file_path).name}")
    
    print(f"Done. Total new chunks upserted: {total_upserted}.")
                    

def run_ingest_rulebooks(client: QdrantClient, model: SentenceTransformer, config: dict) -> None:
    """Run the ingestion of rulebook data into Qdrant."""
    print("Ingesting rulebook data into Qdrant...")

def run_ingest_tournaments(client: QdrantClient, model: SentenceTransformer, config: dict) -> None:
    """Run the ingestion of tournament data into Qdrant."""
    print("Ingesting tournament data into Qdrant...")
    
def run_ingest_strategy_guides(client: QdrantClient, model: SentenceTransformer, config: dict) -> None:
    """Run the ingestion of strategy guide data into Qdrant."""
    print("Ingesting strategy guide data into Qdrant...")

def run_ingest_all(client: QdrantClient, model: SentenceTransformer, config: dict) -> None:
    """Run the ingestion of all data sources into Qdrant."""
    run_ingest_pokepaste(client, model, config)
    run_ingest_rulebooks(client, model, config)
    run_ingest_tournaments(client, model, config)
    run_ingest_strategy_guides(client, model, config)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for selecting ingestion targets."""
    parser = argparse.ArgumentParser(
        description="Ingest VGC RAG data sources into Qdrant."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to YAML config file (default: {DEFAULT_CONFIG_PATH}).",
    )

    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "-p",
        "--pokepaste",
        action="store_const",
        const="pokepaste",
        dest="source",
        help="Ingest Pokepaste CSV data.",
    )
    source_group.add_argument(
        "-r",
        "--rules",
        action="store_const",
        const="rules",
        dest="source",
        help="Ingest rulebook data.",
    )
    source_group.add_argument(
        "-t",
        "--tournaments",
        action="store_const",
        const="tournaments",
        dest="source",
        help="Ingest tournament data.",
    )
    source_group.add_argument(
        "-s",
        "--strategy",
        action="store_const",
        const="strategy",
        dest="source",
        help="Ingest strategy guide data.",
    )

    parser.set_defaults(source="all")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    config = load_rag_config(args.config)
    client = get_qdrant_client()
    model = get_embedding_model(config)

    ensure_collection(client, config)
    ensure_payload_indexes(client, config)

    dispatch = {
        "pokepaste": run_ingest_pokepaste,
        "rules": run_ingest_rulebooks,
        "tournaments": run_ingest_tournaments,
        "strategy": run_ingest_strategy_guides,
        "all": run_ingest_all,
    }

    dispatch[args.source](client, model, config)

if __name__ == "__main__":
    print("Ingesting data into Qdrant...")
    main()
    
    
    