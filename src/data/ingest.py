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
from bs4 import BeautifulSoup
from typing import Optional, List, Dict, Any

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

def _normalize_format(format_str: str) -> str:
    """Normalize format string to lowercase snake_case with champions_ prefix for regulations.

    Maps regulation formats (e.g., "M-A", "Regulation M-A", "regulation_m_a")
    to Pokepaste convention: "champions_m_a", "champions_m_b", "champions_m_c", "champions_m_d".
    Avoids double-prefixing if already champions_...
    """
    normalized = re.sub(r"\s+", "_", format_str.strip().lower())
    # Also normalize dashes to underscores for regulation format matching
    normalized = normalized.replace("-", "_")

    # If already has champions_ prefix, return as-is
    if normalized.startswith("champions_"):
        return normalized

    # Map regulation formats to champions_ prefix
    regulation_mapping = {
        "regulation_m_a": "champions_m-a",
        "regulation_m_b": "champions_m-b",
        "regulation_m_c": "champions_m-c",
        "regulation_m_d": "champions_m-d",
        "m_a": "champions_m-a",
        "m_b": "champions_m-b",
        "m_c": "champions_m-c",
        "m_d": "champions_m-d",
    }

    return regulation_mapping.get(normalized, normalized)

def _normalize_event(value: Optional[str]) -> str:
    """Normalize an event name for consistent Qdrant payload keys across collections.

    Rules:
      - Lowercase, strip, replace spaces/hyphens with underscores
      - Strip trailing _standing / _standings suffixes
      - Regional: <location>_regional_<year> (singular "regional", location first)
      - League: <location>_<pbl|mbl>_<year> (premier_ball_league -> pbl,
        master_ball_league -> mbl)
      - Worlds 2026: worlds_2026_sanfrancisco
    """
    if not value:
        return "unknown"

    text = str(value).strip().lower()

    # Special case: Worlds 2026
    if "worlds" in text and "2026" in text:
        return "worlds_2026_sanfrancisco"

    # Replace spaces and hyphens with underscores, collapse repeats
    text = re.sub(r"[\s\-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")

    # Strip trailing _standing / _standings
    text = re.sub(r"_standings?$", "", text)

    parts = text.split("_")

    # Extract a 4-digit year if present
    year = None
    for p in parts:
        if p.isdigit() and len(p) == 4:
            year = p
            break

    # Regional events: <location>_regional_<year>
    if "regional" in parts or "regionals" in parts:
        parts = [p if p != "regionals" else "regional" for p in parts]
        loc_parts = [p for p in parts if p != "regional" and p != year]
        location = "_".join(loc_parts)
        if year:
            return f"{location}_regional_{year}"
        return f"{location}_regional"

    # League events: <location>_<pbl|mbl>_<year>
    if "premier_ball_league" in text:
        league = "pbl"
        text = text.replace("premier_ball_league", "pbl")
    elif "master_ball_league" in text:
        league = "mbl"
        text = text.replace("master_ball_league", "mbl")
    else:
        league = None

    if league:
        parts = text.split("_")
        loc_parts = [p for p in parts if p != league and p != year]
        location = "_".join(loc_parts)
        if year:
            return f"{location}_{league}_{year}"
        return f"{location}_{league}"

    return text

def extract_rules(html_content: str) -> Dict[str, Any]:
    """Extract structured rulebook data from VGC History regulation page HTML.

    Returns a dict with:
    - format: normalized format identifier (e.g., "regulation_m_a")
    - regulation_window: date range string
    - new_pokemon: list of new Pokemon names
    - new_mega_pokemon: list of new Mega Evolution names
    - new_items: list of new held item names
    - legal_pokemon: list of all legal Pokemon names
    - legal_items: list of all legal held items (from Held Items section)
    - other_changes: list of other changes (move changes, etc.)
    - events: list of event dicts with name, location, date
    """
    soup = BeautifulSoup(html_content, 'html.parser')

    # Extract format from h1
    format_str = "unknown"
    h1 = soup.find('h1')
    if h1:
        h1_text = h1.get_text(strip=True)
        match = re.search(r'Regulation\s+([A-Z]-[A-Z])', h1_text)
        if match:
            format_str = f"regulation_{match.group(1).lower().replace('-', '_')}"

    # Extract regulation window
    regulation_window = None
    for elem in soup.find_all('div'):
        text = elem.get_text(strip=True)
        if text == "Regulation window":
            next_sib = elem.find_next_sibling('div')
            if next_sib:
                regulation_window = next_sib.get_text(strip=True)
            break

    # Extract stats
    pokemon_legal = None
    mega_evolutions_count = None
    held_items_legal = None
    events_in_record = None

    for elem in soup.find_all('div'):
        text = elem.get_text(strip=True)
        next_sib = elem.find_next_sibling('div')
        if not next_sib:
            continue
        value = next_sib.get_text(strip=True)
        if text == "Pokémon legal":
            pokemon_legal = value
        elif text == "Mega Evolutions":
            mega_evolutions_count = value
        elif text == "Held items legal":
            held_items_legal = value
        elif text == "Events in the record":
            events_in_record = value

    # Extract "What Changed" sections (new pokemon, mega, items, move changes)
    new_pokemon = []
    new_mega_pokemon = []
    new_items = []
    other_changes = []

    for heading in soup.find_all(['h1', 'h2', 'h3', 'h4']):
        if 'what changed' in heading.get_text(strip=True).lower():
            for sibling in heading.find_next_siblings():
                if sibling.name in ['h1', 'h2', 'h3', 'h4']:
                    break
                if sibling.name == 'div':
                    span = sibling.find('span')
                    items_elem = sibling.find('div') or sibling.find('ul')
                    if span and items_elem:
                        category = span.get_text(strip=True)
                        links = items_elem.find_all('a')

                        if 'new pokémon' in category.lower() or 'new pokemon' in category.lower():
                            for link in links:
                                name = link.get_text(strip=True)
                                name = re.sub(r'\s*No\.\s*\d+(?:New)?$', '', name)
                                name = name.removesuffix('New').removeprefix('New').strip()
                                if name:
                                    new_pokemon.append(name)
                        elif 'mega evolution' in category.lower():
                            for link in links:
                                name = link.get_text(strip=True)
                                name = name.removesuffix('New').strip()
                                if name:
                                    new_mega_pokemon.append(name)
                        elif 'held item' in category.lower() or 'new held' in category.lower():
                            for link in links:
                                name = link.get_text(strip=True)
                                name = name.removesuffix('New').strip()
                                if name:
                                    new_items.append(name)
                        elif 'move change' in category.lower():
                            items_text = items_elem.get_text(strip=True)
                            changes = []
                            change_keywords = ['can no longer use', 'is now legal', 'drops from']
                            for keyword in change_keywords:
                                for match in re.finditer(re.escape(keyword), items_text, re.IGNORECASE):
                                    start = match.start()
                                    end = match.end()
                                    prev_period = items_text.rfind('.', 0, start)
                                    change_start = prev_period + 1 if prev_period >= 0 else 0
                                    next_period = items_text.find('.', end)
                                    change_end = next_period + 1 if next_period >= 0 else len(items_text)
                                    change_text = items_text[change_start:change_end].strip()
                                    change_text = re.sub(r'([A-Z][a-z]+)(can|is|drops)', r'\1 \2', change_text)
                                    if change_text and change_text not in changes:
                                        changes.append(change_text)
                            if not changes:
                                sentences = re.split(r'(?<=\.)(?=[A-Z])', items_text)
                                for sentence in sentences:
                                    sentence = sentence.strip()
                                    if any(kw in sentence.lower() for kw in ['can no longer', 'is now legal', 'drops from', 'pp to']):
                                        changes.append(sentence)
                            other_changes = changes
            break

    # Extract legal Pokemon from rsgrid
    legal_pokemon = []
    for heading in soup.find_all(['h1', 'h2', 'h3', 'h4']):
        if 'every legal pokémon' in heading.get_text(strip=True).lower():
            for sibling in heading.find_next_siblings():
                if sibling.name in ['h1', 'h2', 'h3', 'h4']:
                    break
                if sibling.name == 'details':
                    div = sibling.find('div')
                    if div and 'rsgrid' in div.get('class', []):
                        for link in div.find_all('a'):
                            name = link.get_text(strip=True)
                            name = re.sub(r'\s*No\.\s*\d+(?:New)?$', '', name)
                            if name:
                                legal_pokemon.append(name)
            break

    # Extract legal held items from rsgrid
    legal_items = []
    for heading in soup.find_all(['h1', 'h2', 'h3', 'h4']):
        if 'held items' in heading.get_text(strip=True).lower():
            for sibling in heading.find_next_siblings():
                if sibling.name in ['h1', 'h2', 'h3', 'h4']:
                    break
                if sibling.name == 'details':
                    div = sibling.find('div')
                    if div and 'rsgrid' in div.get('class', []):
                        for link in div.find_all('a'):
                            name = link.get_text(strip=True)
                            name = name.removesuffix('New').strip()
                            if name:
                                legal_items.append(name)
            break

    # Extract all Mega Evolutions from rsgrid
    all_mega_evolutions = []
    for heading in soup.find_all(['h1', 'h2', 'h3', 'h4']):
        if 'mega evolutions' in heading.get_text(strip=True).lower():
            for sibling in heading.find_next_siblings():
                if sibling.name in ['h1', 'h2', 'h3', 'h4']:
                    break
                if sibling.name == 'details':
                    div = sibling.find('div')
                    if div and 'rsgrid' in div.get('class', []):
                        for link in div.find_all('a'):
                            name = link.get_text(strip=True)
                            if name:
                                all_mega_evolutions.append(name)
            break

    # Extract events
    events = []
    for heading in soup.find_all(['h1', 'h2', 'h3', 'h4']):
        if heading.get_text(strip=True).lower() == 'events':
            for sibling in heading.find_next_siblings():
                if sibling.name in ['h1', 'h2', 'h3', 'h4']:
                    break
                if sibling.name == 'div':
                    a_tag = sibling.find('a')
                    spans = sibling.find_all('span')
                    if a_tag and len(spans) >= 2:
                        events.append({
                            "name": a_tag.get_text(strip=True),
                            "location": spans[0].get_text(strip=True),
                            "date": spans[1].get_text(strip=True),
                        })
            break

    return {
        "format": _normalize_format(format_str),
        "regulation_window": regulation_window,
        "pokemon_legal_count": pokemon_legal,
        "mega_evolutions_count": mega_evolutions_count,
        "held_items_legal_count": held_items_legal,
        "events_in_record_count": events_in_record,
        "new_pokemon": new_pokemon,
        "new_mega_pokemon": new_mega_pokemon,
        "new_items": new_items,
        "legal_pokemon": legal_pokemon,
        "legal_items": legal_items,
        "all_mega_evolutions": all_mega_evolutions,
        "other_changes": other_changes,
        "events": events,
    }

def chunk_rules(extracted_data: Dict[str, Any], meta: Dict[str, Any], config: Optional[dict] = None) -> List[Dict[str, Any]]:
    """Turn extracted regulation data into Qdrant-ready chunks.

    Each chunk carries ``doc_type`` = "rulebook" and a ``chunk_type`` of
    either "summary" or "detail". No ``section`` key is used.

    When ``config`` is provided, only chunk types listed in
    ``config["ingestion"]["rulebooks"]["chunking"]["chunk_type"]`` are
    emitted; otherwise all chunk types are produced.
    """
    chunks: List[Dict[str, Any]] = []
    base_meta = dict(meta) if meta else {}
    format_slug = extracted_data.get("format", "unknown")
    regulation_window = extracted_data.get("regulation_window", "")

    # Determine which chunk types are enabled from config
    enabled_types: Optional[set] = None
    if config is not None:
        rulebook_cfg = config.get("ingestion", {}).get("rulebooks", {})
        chunking_cfg = rulebook_cfg.get("chunking", {})
        enabled_types = set(chunking_cfg.get("chunk_type", []))

    def _chunk(chunk_type: str, text: str, extra: Optional[Dict[str, Any]] = None) -> None:
        payload: Dict[str, Any] = {
            **base_meta,
            "doc_type": "rulebook",
            "chunk_type": chunk_type,
            "format": format_slug,
            "regulation_window": regulation_window,
        }
        if extra:
            payload.update(extra)
        chunks.append({"text": text, "payload": payload})

    # 1. Overview/Summary chunk
    overview_parts = [
        f"Format: {format_slug}",
        f"Regulation Window: {regulation_window}" if regulation_window else None,
        f"Pokémon Legal: {extracted_data.get('pokemon_legal_count', 'Unknown')}",
        f"Mega Evolutions: {extracted_data.get('mega_evolutions_count', 'Unknown')}",
        f"Held Items Legal: {extracted_data.get('held_items_legal_count', 'Unknown')}",
        f"Events in Record: {extracted_data.get('events_in_record_count', 'Unknown')}",
    ]
    _chunk("overview", "\n".join([p for p in overview_parts if p]))

    # 2. Regulation window detail chunk
    if regulation_window:
        _chunk("regulation_window", f"Regulation window for {format_slug}: {regulation_window}")

    # 3. New Pokemon chunk
    if extracted_data.get("new_pokemon"):
        pokemon_list = extracted_data["new_pokemon"]
        _chunk(
            "new_pokemon",
            f"New Pokémon in {format_slug}:\n" + "\n".join(f"- {p}" for p in pokemon_list),
            {
                "pokemon_count": len(pokemon_list),
                "pokemon": pokemon_list,
            },
        )

    # 4. New Mega Evolutions chunk
    if extracted_data.get("new_mega_pokemon"):
        mega_list = extracted_data["new_mega_pokemon"]
        _chunk(
            "new_mega_pokemon",
            f"New Mega Evolutions in {format_slug}:\n"
            + "\n".join(f"- {m}" for m in mega_list),
            {
                "mega_count": len(mega_list),
                "mega_evolutions": mega_list,
            },
        )

    # 5. New Items chunk
    if extracted_data.get("new_items"):
        items_list = extracted_data["new_items"]
        _chunk(
            "new_items",
            f"New Held Items in {format_slug}:\n" + "\n".join(f"- {i}" for i in items_list),
            {
                "item_count": len(items_list),
                "items": items_list,
            },
        )

    # 6. Legal Pokemon chunk (full list in payload, summary in text)
    if extracted_data.get("legal_pokemon"):
        legal_pokemon_list = extracted_data["legal_pokemon"]
        legal_pokemon_text = (
            f"Legal Pokémon in {format_slug} ({extracted_data.get('pokemon_legal_count', 'Unknown')} total):\n"
            + "\n".join(f"- {p}" for p in legal_pokemon_list[:50])
        )
        if len(legal_pokemon_list) > 50:
            legal_pokemon_text += f"\n... and {len(legal_pokemon_list) - 50} more"
        _chunk(
            "legal_pokemon",
            legal_pokemon_text,
            {
                "pokemon_count": len(legal_pokemon_list),
                "pokemon": legal_pokemon_list,
            },
        )

    # 7. Legal Items chunk (full list in payload, summary in text)
    if extracted_data.get("legal_items"):
        legal_items_list = extracted_data["legal_items"]
        legal_items_text = (
            f"Legal Held Items in {format_slug} ({extracted_data.get('held_items_legal_count', 'Unknown')} total):\n"
            + "\n".join(f"- {i}" for i in legal_items_list[:50])
        )
        if len(legal_items_list) > 50:
            legal_items_text += f"\n... and {len(legal_items_list) - 50} more"
        _chunk(
            "legal_items",
            legal_items_text,
            {
                "item_count": len(legal_items_list),
                "items": legal_items_list,
            },
        )

    # 8. Other Changes chunk (move changes, etc.)
    if extracted_data.get("other_changes"):
        changes_list = extracted_data["other_changes"]
        _chunk(
            "other_changes",
            f"Other Changes in {format_slug}:\n" + "\n".join(f"- {c}" for c in changes_list),
        )

    # 9. Events chunks (one per event for granularity)
    for event_data in extracted_data.get("events", []):
        event_name = event_data.get("name") or "Unknown"
        event_text = (
            f"Event: {event_name}\n"
            f"Location: {event_data.get('location', 'Unknown')}\n"
            f"Date: {event_data.get('date', 'Unknown')}\n"
            f"Format: {format_slug}"
        )
        _chunk(
            "events",
            event_text,
            {
                "event": _normalize_event(event_name),
                "event_location": event_data.get("location"),
                "event_date": event_data.get("date"),
            },
        )

    # Filter to config-enabled chunk types, if config restricts them
    if enabled_types is not None:
        chunks = [c for c in chunks if c["payload"]["chunk_type"] in enabled_types]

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

    rulebook_cfg = config["ingestion"].get("rulebooks", {})
    urls = rulebook_cfg.get("urls", [])

    if not urls:
        print("No rulebook URLs configured. Skipping ingestion.")
        return

    raw_state = (
        INGESTED_FILES_PATH.read_text(encoding="utf-8").strip()
        if INGESTED_FILES_PATH.exists()
        else ""
    )
    ingested_files = set(json.loads(raw_state)) if raw_state else set()
    total_upserted = 0

    with requests.Session() as session:
        for url_index, url in enumerate(urls):
            source_file = url

            if source_file in ingested_files:
                print(f"Skipping already ingested URL: {url}")
                continue

            print(f"Processing rulebook URL: {url}")

            try:
                response = session.get(url, timeout=30)
                response.raise_for_status()
                html_content = response.text
            except requests.RequestException as e:
                print(f"HTTP fetch failed for {url}: {e}")
                continue

            extracted_data = extract_rules(html_content)
            meta = {
                "source_file": source_file,
                "url": url,
                "url_index": url_index,
            }

            chunks = chunk_rules(extracted_data, meta, config)
            if not chunks:
                print(f"No chunks generated for {url}. Skipping.")
                continue

            file_records: List[Dict[str, Any]] = []
            for slot_index, chunk in enumerate(chunks):
                point_id = make_point_id(
                    source_file=source_file,
                    row_index=url_index,
                    chunk_type=chunk["payload"]["chunk_type"],
                    slot_index=slot_index,
                )
                file_records.append({
                    "id": point_id,
                    "text": chunk["text"],
                    "payload": chunk["payload"],
                })

            embeddings = model.encode(
                [record["text"] for record in file_records],
                batch_size=config["embedding"]["batch_size"],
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

            ingested_files.add(source_file)
            INGESTED_FILES_PATH.parent.mkdir(parents=True, exist_ok=True)
            INGESTED_FILES_PATH.write_text(json.dumps(sorted(ingested_files), indent=2), encoding="utf-8")

            total_upserted += len(points)
            print(f"Successfully ingested {len(points)} chunks from {url}")

    print(f"Done. Total new rulebook chunks upserted: {total_upserted}.")

def extract_tournaments(
    csv_path: str,
    event: Optional[str] = None,
    columns: Optional[Dict[str, str]] = None,
    header_row_index: int = 0,
) -> List[Dict[str, Any]]:
    """Parse a tournament standings CSV into a list of row dicts.

    ``columns`` maps output field names to CSV header names (matched
    case-insensitively). Defaults to place/player/country/record/team.
    ``header_row_index`` skips that many rows before reading the header.
    Each returned row carries the ``event`` key. Empty / malformed rows
    are skipped.
    """
    if columns is None:
        columns = {
            "place": "Place",
            "player": "Player",
            "country": "Country",
            "record": "Record",
            "team": "Team",
        }

    path = Path(csv_path)
    rows: List[Dict[str, Any]] = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        # Skip rows before the actual header row
        for _ in range(header_row_index):
            next(reader, None)
        header = next(reader, None)
        if not header:
            return rows
        header_lower = [h.strip().lower() for h in header]
        # Map output_field -> column index
        col_indices: Dict[str, int] = {}
        for output_field, csv_header in columns.items():
            lh = csv_header.strip().lower()
            if lh in header_lower:
                col_indices[output_field] = header_lower.index(lh)
        for raw_row in reader:
            if not raw_row or all(not (cell or "").strip() for cell in raw_row):
                continue
            row: Dict[str, Any] = {}
            for output_field, idx in col_indices.items():
                row[output_field] = (raw_row[idx] or "").strip() if idx < len(raw_row) else ""
            if not any(row.values()):
                continue
            row["event"] = _normalize_event(event)
            rows.append(row)
    return rows

def chunk_tournaments(rows: List[Dict[str, Any]], meta: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Build one chunk per tournament row, preserving every row field intact.

    Each chunk carries the normalized ``event`` payload key (never split across
    chunks or dropped).
    """
    chunks: List[Dict[str, Any]] = []
    base_meta = dict(meta) if meta else {}
    event = base_meta.get("event")
    for row in rows:
        row_event = row.get("event") or event
        text = (
            f"Place: {row['place']}\n"
            f"Player: {row['player']}\n"
            f"Country: {row['country']}\n"
            f"Record: {row['record']}\n"
            f"Team: {row['team']}"
        )
        chunks.append({
            "text": text,
            "payload": {
                **base_meta,
                "doc_type": "tournament",
                "chunk_type": "tournament_row",
                "place": row["place"],
                "player": row["player"],
                "country": row["country"],
                "record": row["record"],
                "team": row["team"],
                "event": _normalize_event(row_event) if row_event else "unknown",
            },
        })
    return chunks
    
def run_ingest_tournaments(client: QdrantClient, model: SentenceTransformer, config: dict) -> None:
    """Run the ingestion of tournament CSV data into Qdrant."""
    print("Ingesting tournament data into Qdrant...")
    tournament_cfg = config["ingestion"].get("tournaments", {})
    csv_glob = tournament_cfg.get("csv_glob", "data/raw/tournaments/*.csv")
    csv_files = sorted(glob.glob(csv_glob))
    if not csv_files:
        print("No tournament CSV files found. Skipping ingestion.")
        return

    raw_state = (
        INGESTED_FILES_PATH.read_text(encoding="utf-8").strip()
        if INGESTED_FILES_PATH.exists()
        else ""
    )
    ingested_files = set(json.loads(raw_state)) if raw_state else set()
    total_upserted = 0

    for file_path in csv_files:
        file_name = Path(file_path).name
        if file_name in ingested_files:
            print(f"Skipping already ingested file: {file_path}")
            continue

        print(f"Processing tournament CSV file: {file_path}")
        # Tournament CSVs have no event column, so derive the event key
        # from the filename (e.g. "worlds-2026-standings" -> "worlds-2026-standings").
        event = _normalize_event(Path(file_path).stem)

        # Build column mapping from config (same pattern as pokepaste ingestion)
        columns_cfg = tournament_cfg.get("columns", {})
        columns = {
            "place": columns_cfg.get("player_placement", "Place"),
            "player": columns_cfg.get("player_name", "Player"),
            "country": columns_cfg.get("player_country", "Country"),
            "record": columns_cfg.get("player_record", "Record"),
            "team": columns_cfg.get("team", "Team"),
        }
        header_row_index = tournament_cfg.get("header_row_index", 0)

        rows = extract_tournaments(
            file_path, event=event, columns=columns,
            header_row_index=header_row_index,
        )
        if not rows:
            print(f"No valid rows found in file: {file_path}. not marking as ingested.")
            continue

        meta = {"source_file": file_name, "event": event}
        chunks = chunk_tournaments(rows, meta)

        file_records: List[Dict[str, Any]] = []
        for slot_index, chunk in enumerate(chunks):
            point_id = make_point_id(
                source_file=file_name,
                row_index=slot_index,
                chunk_type=chunk["payload"]["chunk_type"],
                slot_index=slot_index,
            )
            file_records.append({
                "id": point_id,
                "text": chunk["text"],
                "payload": chunk["payload"],
            })

        embeddings = model.encode(
            [record["text"] for record in file_records],
            batch_size=config["embedding"]["batch_size"],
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

        ingested_files.add(file_name)
        INGESTED_FILES_PATH.parent.mkdir(parents=True, exist_ok=True)
        INGESTED_FILES_PATH.write_text(json.dumps(sorted(ingested_files), indent=2), encoding="utf-8")
        total_upserted += len(points)
        print(f"Successfully ingested {len(points)} points from file: {file_name}")

    print(f"Done. Total new tournament chunks upserted: {total_upserted}.")

def _extract_page_title(soup: BeautifulSoup) -> str:
    """Extract the page title from an HTML soup."""
    h1 = soup.find("h1")
    if h1:
        return h1.get_text(strip=True)
    title_tag = soup.find("title")
    if title_tag:
        return title_tag.get_text(strip=True)
    return "Unknown"


def _extract_article_body(soup: BeautifulSoup) -> str:
    """Extract the main article body text, stripping navigation/boilerplate HTML."""
    for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
        tag.decompose()

    main = (
        soup.find("article")
        or soup.find("main")
        or soup.find(class_=re.compile(r"content|article|post|entry", re.I))
    )
    if main:
        text = main.get_text(separator="\n", strip=True)
    else:
        text = soup.get_text(separator="\n", strip=True)

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def extract_strategy_guides(
    config: dict, urls: Optional[List[str]] = None
) -> List[Dict[str, Any]]:
    """Extract strategy guide content from vgcguide.com battling articles.

    Returns a list of dicts, each with:
      - source_url, title, source_type, text

    When ``urls`` is given, only those article URLs are fetched instead of
    the full list from config — used to skip already-ingested articles.
    """
    items: List[Dict[str, Any]] = []
    strategy_cfg = config.get("ingestion", {}).get("strategy_guides", {})
    article_urls = urls if urls is not None else strategy_cfg.get("article_urls", [])

    with requests.Session() as session:
        # vgcguide.com battling articles
        for url in article_urls:
            try:
                response = session.get(url, timeout=30)
                response.raise_for_status()
            except requests.RequestException as exc:
                print(f"Failed to fetch {url}: {exc}")
                continue

            soup = BeautifulSoup(response.text, "html.parser")
            title = _extract_page_title(soup)
            body_text = _extract_article_body(soup)
            if not body_text:
                print(f"No body text extracted from {url}")
                continue

            items.append({
                "source_url": url,
                "title": title,
                "source_type": "article",
                "text": body_text,
            })


    return items


def chunk_strategy_guides(
    extracted_items: List[Dict[str, Any]], meta: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    """Turn extracted strategy guide items into Qdrant-ready chunks.

    Each chunk carries ``doc_type`` = "strategy_guides" with
    ``chunk_type`` = "General Battling Principles". Articles are split
    into paragraph chunks and the paragraph text is stored in the
    ``body_text`` payload key so each Qdrant point contains its body text.
    """
    chunks: List[Dict[str, Any]] = []
    base_meta = dict(meta) if meta else {}

    for item in extracted_items:
        item_meta = {
            **base_meta,
            "source_url": item.get("source_url", ""),
            "title": item.get("title", ""),
            "event": item.get("event", "general"),
        }

        text = item.get("text", "")
        if not text:
            continue

        chunk_type = "General Battling Principles"
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        for para in paragraphs:
            chunks.append({
                "text": para,
                "payload": {
                    **item_meta,
                    "doc_type": "strategy_guides",
                    "chunk_type": chunk_type,
                    "body_text": para,
                },
            })

    return chunks


def run_ingest_strategy_guides(client: QdrantClient, model: SentenceTransformer, config: dict) -> None:
    """Run the ingestion of strategy guide data into Qdrant."""
    print("Ingesting strategy guide data into Qdrant...")

    strategy_cfg = config.get("ingestion", {}).get("strategy_guides", {})
    article_urls = strategy_cfg.get("article_urls", [])

    raw_state = (
        INGESTED_FILES_PATH.read_text(encoding="utf-8").strip()
        if INGESTED_FILES_PATH.exists()
        else ""
    )
    ingested_files = set(json.loads(raw_state)) if raw_state else set()

    new_urls = [url for url in article_urls if url not in ingested_files]
    if not new_urls:
        print("No new strategy guide articles to ingest. Skipping.")
        return

    extracted_items = extract_strategy_guides(config, urls=new_urls)
    if not extracted_items:
        print("No strategy guide content found. Skipping ingestion.")
        return

    chunks = chunk_strategy_guides(extracted_items)
    if not chunks:
        print("No chunks generated for strategy guides. Skipping.")
        return

    file_records: List[Dict[str, Any]] = []
    for slot_index, chunk in enumerate(chunks):
        point_id = make_point_id(
            source_file=str(chunk["payload"].get("source_url", "strategy_guide")),
            row_index=slot_index,
            chunk_type=chunk["payload"]["chunk_type"],
            slot_index=slot_index,
        )
        file_records.append({
            "id": point_id,
            "text": chunk["text"],
            "payload": chunk["payload"],
        })

    embeddings = model.encode(
        [record["text"] for record in file_records],
        batch_size=config["embedding"]["batch_size"],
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

    ingested_files.update(item["source_url"] for item in extracted_items)
    INGESTED_FILES_PATH.parent.mkdir(parents=True, exist_ok=True)
    INGESTED_FILES_PATH.write_text(json.dumps(sorted(ingested_files), indent=2), encoding="utf-8")

    print(f"Successfully ingested {len(points)} strategy guide points.")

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