# VERITAS: Autonomous News Provenance & Adversarial Verification Engine

**VERITAS** is an autonomous multi-agent intelligence pipeline built on **LangGraph** and **FastAPI** designed to rigorously fact-check, chronologically map, and verify news provenance. 

Instead of passive semantic search or simple RAG summarization, VERITAS treats claims as investigative hypotheses—running logical sanity gates, deploying web-surfer agents to reconstruct provenance timelines, and hosting an adversarial Red vs. Blue courtroom debate before a Supreme Judge delivers a final verdict.

---

## 🚀 Why VERITAS? (Core Innovations)

Traditional fact-checking and search-augmented engines echo existing consensus—they summarize whatever the top results state. VERITAS challenges the premise:

- **Adversarial Debate Courtroom:** Instantiates opposing AI agents. The **Blue Team (Defense)** gathers corroborating evidence with strict publisher/headline citations, while the **Red Team (Prosecutor)** hunts for retractions, exposes partial-truth omissions, and attacks unverified claims.
- **Dynamic Chronological Provenance:** Traces story evolution across the web using graph nodes and edges to detect if an initial claim was later retracted, amended, or admitted.
- **Plausibility Gate (Sanity Filter & HITL):** Screens claims for severe causal contradictions or physical absurdities before consuming search bandwidth. High-absurdity claims trigger an interactive **Human-in-the-Loop (HITL)** interruption for contextual defense.
- **Weighted Tier-1 & Regional Intelligence:** Profiles and scores sources dynamically, querying Tier-1 international wires (e.g., Reuters, AP) alongside localized regional publishers.

---

## 🧠 Agentic Architecture & Graph Pipeline

The verification engine runs as a compiled `StateGraph` state machine with deterministic routing and interrupt checkpoints:

```mermaid
flowchart TD
    START([Start]) --> Ingestion[1. Ingestion]
    Ingestion --> MediaIntel[2. Media Intelligence]
    MediaIntel --> Plausibility{3. Plausibility Gate}
    
    Plausibility -- Score >= 60 (Implausible) --> HITL[Human-in-the-Loop Defense]
    HITL -- Justified --> Crawler[4. Provenance Crawler]
    HITL -- 'stop' / Unjustified --> EarlyExit[Early Exit / Refusal]
    Plausibility -- Score < 60 (Plausible) --> Crawler
    
    Crawler --> GeoLocal[5. Regional / Local Search]
    GeoLocal --> GlobalWire[6. Tier-1 Global Wire Check]
    GlobalWire --> Courtroom[7. Adversarial Debate: Red vs Blue]
    Courtroom --> Synthesis[8. Supreme Judge Synthesis]
    
    Synthesis --> END([End])
    EarlyExit --> END

```

### Graph Nodes Breakdown

1. **Ingestion Node (`ingestion_node`):** Deconstructs inputs into atomic claims, extracts involved nations, and compiles an English search keyword bank.
2. **Media Intelligence Node (`media_intelligence_node`):** Profiles authoritative global wires and specialized local publishers, assigning trust weight scores.
3. **Plausibility Gate (`plausibility_node`):** Analyzes physical and causal feasibility (0–100 score). Implements `langgraph.types.interrupt` for real-time human intervention.
4. **Provenance Crawler Node (`provenance_crawler_node`):** Employs an autonomous web agent using `agent_web_search` and `read_webpage` to extract actual publication timestamps, origins, and source nodes.
5. **Geolocal Search Node (`geolocal_search_node`):** Targets localized regional domains to check regional sentiment and reporting.
6. **Global Wire Node (`global_wire_node`):** Cross-references against Tier-1 newsrooms for instant verification or debunking alerts.
7. **Adversarial Courtroom Node (`adversarial_courtroom_node`):** Multi-round debate enforcing completeness checks, mandatory publisher citations, and early concessions (`[CONCESSION_FLAG_TRUE]`).
8. **Synthesis Node (`synthesis_node`):** Evaluates arguments, trust scores, and timeline edges to compute the final **Composite Credibility Score (0–100)** and audit summary.

---

## 🛠️ Modularity & Fault Resilience

* **Modular Enterprise Layout:** Decoupled into specialized modules across `graph/`, `tools/`, `templates/`, and `schema.py`.
* **JSON-Driven Dynamic Configuration:** Model selections, API endpoints, gateway URLs, and domain blacklists are decoupled into an external `config.json`.
* **Graceful Multi-Model Fallbacks:** Every critical step supports primary and fallback model routing (e.g., DeepSeek, Qwen, MiniMax, GPT-4o-mini). Built-in execution timeouts prevent hung network sockets.
* **Anti-Hallucination & Blacklist Isolation:** Excludes circular user-generated domains (`wikipedia.org`, `reddit.com`, `quora.com`, etc.) and enforces exact publisher/headline citations instead of arbitrary URLs.
* **Full Streaming (SSE):** Internal reasoning, crawler operations, tool invocations, and graph states stream directly to the web client via Server-Sent Events.

---

## 📁 Project Directory Structure

```text
VERITAS/
├── app/
│   ├── graph/
│   │   ├── __init__.py
│   │   ├── agents.py          # Autonomous search agents, stance classifiers & debate turns
│   │   ├── builder.py         # StateGraph assembly, memory checkpoints & edge routing
│   │   └── nodes.py           # Core graph node implementations
│   ├── templates/
│   │   └── index.html         # Live dashboard (SSE streaming, HITL prompt, dark UI)
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── llm_utils.py       # Resilient JSON LLM invocations with model fallbacks
│   │   ├── scraper.py         # Resilient webpage body extractor
│   │   └── search.py          # DuckDuckGo and Google News RSS search tools
│   ├── __init__.py
│   ├── config.json            # Centralized API endpoints, models & domain blacklist
│   ├── config.py              # Configuration loader with environment overrides
│   ├── main.py                # FastAPI web server, SSE endpoints & route bindings
│   └── schema.py              # LangGraph TypedDict state & Pydantic request models
└── README.md

```

---

## ⚡ Quick Start

### 1. Prerequisites & Installation

Clone the repository and set up a Python virtual environment:

```powershell
# Clone repository
git clone https://github.com/yourusername/VERITAS.git
cd VERITAS

# Create and activate virtual environment
python -m venv myenv
myenv\Scripts\activate      # Windows
# source myenv/bin/activate # Linux / macOS

# Install required packages
pip install fastapi uvicorn langgraph langchain-openai ddgs beautifulsoup4 requests pydantic jinja2

```

### 2. Configuration (`app/config.json`)

Configure your model routes and API credentials in `app/config.json` (or override them using environment variables):

```json
{
  "OPENAI_API_KEY": "your-api-key",
  "OPENAI_BASE_URL": "https://api.your-provider.com/v1",
  "PROXY": null,
  "MODELS": {
    "INGESTION_MODEL": { "primary": "gpt-4o-mini", "fallback": "Gemini-2.5-Flash-lite" },
    "SURFER_MODEL": { "primary": "gpt-5.6-luna", "fallback": "gpt-4o" },
    "BLUE_TEAM_MODEL": { "primary": "gpt-4o", "fallback": "DeepSeek-V3.2" },
    "RED_TEAM_MODEL": { "primary": "DeepSeek-V3.2", "fallback": "gpt-4o" },
    "JUDGE_MODEL": { "primary": "gpt-5", "fallback": "gpt-5.2" }
  },
  "BLACKLISTED_STATIC_DOMAINS": [
    "wikipedia.org", "wikimedia.org", "wiktionary.org",
    "fandom.com", "quora.com"
  ]
}

```

### 3. Launching the Engine

Run the application as a module from the root directory:

```powershell
python -m app.main

```

The application will bind to the configured host/port (default: `http://127.0.0.1:8055`).

---

## 🖥️ User Interface & Visualizer

* **Live Dashboard:** Navigate to `http://127.0.0.1:8055` to submit an article URL or headline, monitor live agent logs, review the debate transcript, and inspect the provenance timeline.
* **Live Mermaid Graph:** Open `http://127.0.0.1:8055/api/architecture` to inspect the underlying LangGraph topology dynamically rendered via Mermaid.js.
