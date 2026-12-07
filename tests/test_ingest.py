import json
from src.data.ingest import _parse_pokemon_block, chunk_teams

SAMPLE_JSON = r"""{"author":"VGCPastes","notes":"Format: gen9championsvgc2026regmc","paste":"Froslass (F) @ Froslassite  \r\nAbility: Cursed Body  \r\nLevel: 50  \r\nEVs: 15 HP / 8 Def / 9 SpA / 2 SpD / 32 Spe  \r\nTimid Nature  \r\n- Blizzard  \r\n- Shadow Ball  \r\n- Aurora Veil  \r\n- Protect  \r\n\r\nMilotic @ Leftovers  \r\nAbility: Competitive  \r\nLevel: 50  \r\nEVs: 29 HP / 30 Def / 7 Spe  \r\nModest Nature  \r\n- Scald  \r\n- Hypnosis  \r\n- Coil  \r\n- Protect  \r\n\r\nRillaboom @ Life Orb  \r\nAbility: Grassy Surge  \r\nLevel: 50  \r\nEVs: 32 HP / 2 Atk / 32 SpD  \r\nAdamant Nature  \r\n- Wood Hammer  \r\n- Low Kick  \r\n- Grassy Glide  \r\n- Fake Out  \r\n\r\nKingambit @ Black Glasses  \r\nAbility: Defiant  \r\nLevel: 50  \r\nEVs: 27 HP / 32 Atk / 7 SpD  \r\nAdamant Nature  \r\n- Kowtow Cleave  \r\n- Sucker Punch  \r\n- Swords Dance  \r\n- Protect  \r\n\r\nSalamence @ Salamencite  \r\nAbility: Moxie  \r\nLevel: 50  \r\nEVs: 2 HP / 32 SpA / 32 Spe  \r\nModest Nature  \r\n- Hyper Voice  \r\n- Flamethrower  \r\n- Tailwind  \r\n- Protect  \r\n\r\nSneasler @ Focus Sash  \r\nAbility: Poison Touch  \r\nLevel: 50  \r\nEVs: 2 HP / 32 Atk / 32 Spe  \r\nAdamant Nature  \r\n- Poison Jab  \r\n- Close Combat  \r\n- Rock Slide  \r\n- Fake Out  \r\n\r\n","title":"paperrr748's Salamence Froslass Team C8PTLS1X3C"}"""


def test_chunk_teams_sample_json():
    data = json.loads(SAMPLE_JSON)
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