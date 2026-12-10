import requests
from src.data.ingest import _parse_pokemon_block, chunk_teams

def test_chunk_teams_sample_json():
    with requests.Session() as session:
        json_url = "https://pokepast.es/9d40e2fb846322b9/json"
        try:
            response = session.get(json_url, timeout=10)
            response.raise_for_status()
            data = response.json()
        except (requests.RequestException, ValueError) as exc:
            print(f"Error fetching or parsing JSON from {json_url}: {exc}")
                                    
        meta = {"source_file": "sample.csv", "row_index": 0}
        chunks = chunk_teams(data, meta)

    assert len(chunks) == 7

    full_chunks = [c for c in chunks if c["payload"]["chunk_type"] == "full_team"]
    mon_chunks = [c for c in chunks if c["payload"]["chunk_type"] == "pokemon"]
    assert len(full_chunks) == 1
    assert len(mon_chunks) == 6

    ft_payload = full_chunks[0]["payload"]
    assert ft_payload["author"] == "VGCPastes"
    assert ft_payload["notes"] == "Format: gen9championsvgc2026regmc"
    assert ft_payload["title"] == "paperrr748's Salamence Froslass Team C8PTLS1X3C"
    assert ft_payload["pokemon_species"] == [
        "Froslass (F)",
        "Milotic",
        "Rillaboom",
        "Kingambit",
        "Salamence",
        "Sneasler",
    ]
    assert "\r" not in chunks[0]["text"]

    froslass = mon_chunks[0]
    assert froslass["payload"]["species"] == "Froslass (F)"
    assert froslass["payload"]["item"] == "Froslassite"
    assert froslass["payload"]["ability"] == "Cursed Body"
    assert froslass["payload"]["level"] == "50"
    assert froslass["payload"]["evs"] == "15 HP / 8 Def / 9 SpA / 2 SpD / 32 Spe"
    assert froslass["payload"]["nature"] == "Timid"
    assert froslass["payload"]["moves"] == ["Blizzard", "Shadow Ball", "Aurora Veil", "Protect"]
    assert "Froslass (F) @ Froslassite  " not in froslass["payload"]["paste"]


def test_chunk_teams_empty_and_invalid_inputs():
    meta = {"source_file": "sample.csv", "row_index": 1}
    assert chunk_teams({}, meta) == []
    assert chunk_teams({"paste": "   "}, meta) == []
    assert chunk_teams(None, meta) == []


def test_parse_pokemon_block_empty():
    assert _parse_pokemon_block("   \n  ") == {}