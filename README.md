# PikaAI: Pokemon Battle Assistant with RAG + Deep Learning

> A competitive Pokemon VGC doubles battle assistant combining Retrieval-Augmented Generation (RAG) with a PyTorch deep learning model for VGC move reasoning.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        PikaAI Pipeline                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐       │
│  │ Data Sources │───▶│  Ingestion   │───▶│  Vector DB   │       │
│  │  (PokéAPI,   │    │  & Chunking  │    │  (Qdrant)    │       │
│  │   VGC Rules, │    │              │    │              │       │ 
│  │   Battle     │    │              │    │              │       │
│  │   Logs)      │    │              │    │              │       │
│  └──────────────┘    └──────────────┘    └──────┬───────┘       │
│                                                  │              │
│                                                  ▼              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐       │
│  │   Deep       │◀───│  Generator   │◀───│  Retriever   │       │
│  │  Learning    │    │  (LLM +      │    │  (Embedding  │       │
│  │  Model       │    │   Context)   │    │   + Search)  │       │
│  │  (PyTorch)   │    └──────────────┘    └──────────────┘       │
│  └──────────────┘           ▲                │                │
│        ▲                    │                │                │
│        │                    │                │                │
│        └────────────────────┴────────────────┘                │
│                              │                                  │
│                              ▼                                  │
│                    ┌──────────────────┐                         │
│                    │  Chat Interface  │                         │
│                    │  (CLI / API)     │                         │
│                    └──────────────────┘                         │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Components

### 1. Data Ingestion (`src/data/ingest.py`) ✅ **IMPLEMENTED** (Pokepaste CSV only)
- **Pokepaste CSV ingestion** with per-file state tracking (`data/ingested_files.json`)
- Fetches Pokepaste JSON via REST API and parses team/pokemon structure
- **Chunking strategy**: Full team chunk + individual Pokemon chunks
- **Qdrant vector database** integration with:
  - Collection creation with configurable vector size/distance
  - Payload keyword indexes for filtering (`doc_type`, `chunk_type`, `format`, `species`)
  - Batched upserts with configurable batch size
- Configuration-driven via `configs/ragn_config.yaml`
- CSV column mapping for flexible source formats
- **Tests**: Unit tests for `_parse_pokemon_block` and `chunk_teams` in `tests/test_ingest.py`
- **Other sources (rulebooks, tournaments, battle logs, PokéAPI)**: ⏳ **Planned** — stub functions exist but not implemented

### 2. RAG Pipeline (`src/rag/`) 🚧 **STUB ONLY**
- **Retriever** (`retriever.py`): *Empty file — needs implementation*
  - Vector similarity search with Qdrant
  - MMR (Maximal Marginal Relevance) diversification
  - Configurable score thresholds and payload filtering
- **Generator** (`generator.py`): *Empty file — needs implementation*
  - Prompt templates for RAG, chat, and no-context modes
  - Streaming response support
  - Token counting and context window management

### 3. Deep Learning Model (`src/models/`) 🚧 **SKELETON**
- **VGC Move Reasoning Model** (`vgc_move_model.py`): *Skeleton only — PyTorch `nn.Module` that takes an encoded VGC battle state and outputs move/switch/target recommendations.*
  - Replaces the previous LoRA fine-tuning approach with a task-specific deep network.
  - The RAG chatbot can call this model and retrieve its output as part of the generated response.
  - Configurable input dimension, action space, hidden width, layers, and dropout.
- Trained on `data/training/clean_turns.jsonl` (ChatML battle-strategy turns).
- Configuration-driven via `configs/training_config.yaml`.

### 4. Chat Interface (`src/inference/chat_bot.py`) ⏳ **PLANNED**
- *Empty file — needs implementation*
- Interactive CLI with commands (`quit`, `clear`, `stats`, `rag on/off`)
- Streaming and non-streaming response modes
- Chat history management
- RAG toggle for comparison

## Quick Start

### Installation

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
# Or with uv:
uv sync
```

### Configuration

1. Copy `.env.example` to `.env` and fill in your credentials:
   - `QDRANT_URL` — Your Qdrant cluster URL
   - `QDRANT_API_KEY` — Your Qdrant API key
   - `HUGGINGFACE_TOKEN` — For gated models (optional)

2. Adjust `configs/ragn_config.yaml` for your embedding model, chunking, and retrieval settings.

### Data Ingestion

Place Pokepaste CSV files in `data/raw/pokepastes/` (see `configs/ragn_config.yaml` for expected columns), then run:

```bash
python -m src.data.ingest
```

This will:
- Skip already-ingested files (tracked in `data/ingested_files.json`)
- Fetch Pokepaste JSON, parse teams, and chunk into team/pokemon documents
- Embed using the configured model (default: Qwen/Qwen3-Embedding-0.6B @ 512 dims)
- Upsert to Qdrant collection `vgc_champions`

### Build Vector Database

Handled automatically during ingestion — the collection is created on first run.

### Train Deep Learning Model

*Coming soon*

The training entry point for the PyTorch VGC move-reasoning model will live under `src/training/` and will train on `data/training/clean_turns.jsonl` using `configs/training_config.yaml`. The RAG chatbot can then call the trained model and retrieve its output during responses.

### Run Chatbot

*Coming soon*

```bash
# TBD
python -m src.inference.chat_bot
```

## Project Structure

```
pikaai/
│   ├── configs/
│   │   ├── training_config.yaml      # Deep learning training config ✅ configured
│   │   └── ragn_config.yaml          # Vector DB & embedding config ✅ configured
├── data/
│   ├── raw/                      # Raw Pokepaste CSVs ✅ present
│   │   └── pokepastes/
│   │       ├── VGCPastes Repository - Champions M-A.csv
│   │       ├── VGCPastes Repository - Champions M-B.csv
│   │       └── VGCPastes Repository - Champions M-C.csv
│   ├── ingested_files.json       # Ingestion state tracking ✅ auto-generated
│   └── training/                 # Training data for deep model (ChatML turns)
│       └── clean_turns.jsonl
├── notebooks/
│   ├── 01_data_exploration.ipynb # Data exploration and analysis (stub)
│   └── 02_rag_retrieval_test.ipynb # RAG retrieval testing (stub)
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── ingest.py             # ✅ Full Pokepaste CSV ingestion + Qdrant (rulebooks done; tournaments/strategy: stubs)
│   ├── models/
│   │   ├── __init__.py           # 🚧 Skeleton — VGC deep learning move-reasoning model (replaces LoRA)
│   │   └── vgc_move_model.py     # 🚧 Skeleton — PyTorch nn.Module for move/switch/target reasoning
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── retriever.py          # 🚧 Empty — needs implementation
│   │   └── generator.py          # 🚧 Empty — needs implementation
│   ├── training/
│   │   └── __init__.py           # 🚧 Placeholder — deep model training entry point (to be added)
│   └── inference/
│       └── chat_bot.py           # ⏳ Empty — needs implementation
├── tests/                        # Unit tests
│   ├── test_ingest.py            # ✅ Tests for chunking logic
│   └── __pycache__/
├── requirements.txt              # Python dependencies (empty — use uv/pyproject.toml)
└── README.md                     # This file
```

## Configuration Details

### RAG Config (`ragn_config.yaml`) ✅ **CONFIGURED**

Key sections:
- **vector_db**: Provider (qdrant), collection name (`vgc_champions`), distance (Cosine), upsert batch size, payload indexes
- **embedding**: Model (`Qwen/Qwen3-Embedding-0.6B`), truncate_dim (512), batch size, normalization, query prompt name
- **chunking**: Strategy defined in code (team + pokemon chunks)
- **ingestion.pokepastes**: CSV glob pattern, header row index, column mappings

### Training Config (`training_config.yaml`) ✅ **CONFIGURED (Deep Learning)**

Key sections:
- **model**: Base architecture (input_dim, num_actions, hidden_dim, num_layers, dropout)
- **training**: PyTorch training hyperparameters (batch size, epochs, lr, scheduler, device, mixed precision)
- **data**: Dataset paths, train/val split, max_seq_length
- **checkpointing**: Checkpoint directory and retention
- **logging**: Weights & Biases experiment tracking (optional)

This replaces the previous LoRA fine-tuning config with a PyTorch deep learning config for the VGC move-reasoning model.

## Data Sources

| Source | Type | Status | Description |
|--------|------|--------|-------------|
| Pokepaste CSVs | Local CSV + REST API | ✅ **Ingested** | VGC champion teams from VGCPastes repository (3 CSV files, ~1.2MB total) |
| VGC Rules | Text file | ⏳ Planned | Regulation rules, banlists, format specifications |
| Battle Logs | JSONL | ⏳ Planned | Historical battles from `pikabot` (../pikabot/battle_logs/master.json) |
| PokéAPI | REST API | ⏳ Planned | Pokemon, moves, abilities, items, types, natures |

## Development

### Running Notebooks

```bash
jupyter lab notebooks/
```

### Code Style

```bash
# Format
black src/
ruff check --fix src/

# Type check
mypy src/
```

### Testing

```bash
pytest tests/ -v
```

## Current Progress Summary

| Component | Status | Notes |
|-----------|--------|-------|
| Data Ingestion — Pokepaste CSV | ✅ **Done** | Per-file state tracking, Qdrant upsert, chunking, tests |
| Data Ingestion — Rulebooks (M-A/M-B/M-C) | ✅ **Done** | HTML extraction, chunking, Qdrant upsert, tests against fixtures |
| Data Ingestion — Tournaments, Battle Logs, PokéAPI | ⏳ **Planned** | Stub functions only (`run_ingest_tournaments`, etc.) |
| Vector DB Setup (Qdrant) | ✅ **Done** | Collection creation, payload indexes |
| Embedding Model Config | ✅ **Done** | Qwen3-Embedding-0.6B @ 512 dims |
| Retriever (search, MMR, filtering) | 🚧 **Stub** | Empty file — not started |
| Generator (prompt templates, streaming) | 🚧 **Stub** | Empty file — not started |
| Deep Learning Model (PyTorch move reasoning) | 🚧 **Skeleton** | `src/models/vgc_move_model.py` replaces LoRA; training loop not implemented |
| Chat Interface (CLI) | ⏳ **Planned** | Empty file — not started |
| Evaluation / Benchmarks | ⏳ **Planned** | Not started |

## Roadmap

- [x] Complete data ingestion implementation (Pokepaste CSV → Qdrant)
- [x] Complete rulebook ingestion (vgchistory.com regulations → Qdrant)
- [x] Build vector database with Pokemon knowledge (Qdrant collection `vgc_champions`)
- [ ] Implement retrieval with hybrid search (dense + sparse)
- [ ] Implement the PyTorch deep learning move-reasoning model (`src/models/vgc_move_model.py`)
- [ ] Train the deep model on `data/training/clean_turns.jsonl`
- [ ] Wire the trained model into the RAG chatbot so it can call and retrieve model output
- [ ] Create training dataset from battle logs + synthetic QA
- [ ] Evaluate RAG vs. Deep Model vs. RAG+Deep Model performance
- [ ] Add web UI / Discord bot interface
- [ ] Integrate with `pikabot` for real-time battle assistance

## Related Projects

- **[pikabot](../pikabot/)**: Competitive VGC doubles battle bot

## License

MIT