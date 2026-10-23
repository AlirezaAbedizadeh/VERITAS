# VERITAS
**VERITAS** is an advanced intelligence pipeline built on `LangGraph` that moves beyond simple keyword matching. Instead of just retrieving information, it autonomously traces claims to their origin, conducts logical sanity checks, and sets up an adversarial AI debate to aggressively verify or debunk news.

---

## 🚀 Why VERITAS? (Market Differentiation)

Traditional search engines (like Google) and basic RAG pipelines (like Perplexity) primarily echo **consensus**. They summarize what the web is saying but do not actively attempt to *prove* or *disprove* underlying facts. VERITAS introduces a novel approach:

* **Adversarial Reasoning (Red vs. Blue Team):** Instead of generating a single output, VERITAS instantiates a virtual courtroom. The Blue Team (Defense) uses web tools to prove the claim, while the Red Team (Prosecutor) actively hunts for retractions, exploits unverified citations, and attacks the claim's completeness.


* **Temporal Evolution Tracking:** The system deploys an autonomous web surfer to map the chronological timeline of a story, checking if an initial claim was later retracted or debunked.


* **Plausibility Gate (Sanity Check):** Before wasting compute on searches, the system evaluates claims for severe causal paradoxes or physical impossibilities. If the absurdity score hits 60/100, it pauses and asks for Human-in-the-Loop justification.


* **Weighted Source Profiling:** It categorizes targets into Tier-1 Global Wires (e.g., Reuters) and specific Regional Domains, assigning a dynamic "Trust Weight Score" to each before searching.



---

## 🧠 Agentic Workflow & Architecture

The core of VERITAS is a deterministic state machine (`StateGraph`) managing the thought cycles across 8 distinct nodes:

1. **Ingestion:** Parses the input text/URL, extracts atomic claims, identifies involved countries, and builds an English keyword bank.


2. **Media Intelligence:** Dynamically selects top-tier global wires and relevant local domains based on the specific context of the claim.


3. **Plausibility Gate:** Evaluates the physical and logical validity of the claim. Triggers an early exit or human intervention for absurd claims.


4. **Provenance Crawler:** A dedicated web surfer searches the internet to map the story's origin and timeline (nodes and edges).


5. **Geolocal Search:** Scans the previously profiled regional domains to gauge local coverage and stances.


6. **Global Wire Check:** Cross-references the claim against international authorities to check for immediate corroboration or debunking.


7. **Adversarial Courtroom:** The core reasoning loop. Two agents debate the findings over multiple rounds, heavily strictly citing publishers and headlines rather than raw URLs.


8. **Synthesis (Supreme Judge):** A senior LLM reviews the courtroom transcript, coverage data, and timeline to output a final 0-100 credibility score and an audit report.



---

## 🛠️ Technical Highlights & Resilience

* **Multi-Model Routing:** Tasks are routed to specialized models. Claim extraction uses `DeepSeek-V4-Flash`, web surfing uses `Qwen3-30B-A3B`, the Red Team utilizes `MiniMax-M2.7`, and the final Judge relies on `gpt-4o`.


* **Zero-Downtime Fallbacks:** Every single LLM node features a primary and a fallback model. If the primary model fails or produces invalid JSON, the system gracefully degrades to the backup model.


* **Strict Anti-Hallucination Measures:**
* Agents are forced to cite the exact Publisher and Title instead of hallucinating URLs.


* User-generated content domains (Wikipedia, Reddit, Quora, Fandom) are hardcoded into a blacklist to prevent circular reporting.




* **Real-Time Streaming (SSE):** The complex thought processes, agent logs, and state updates are streamed directly to the frontend using Server-Sent Events, providing complete transparency.



---

## 💻 Tech Stack

* **Framework:** Python 3, FastAPI, Uvicorn


* **AI Orchestration:** LangGraph (StateGraph), LangChain Core


* **Search & Scraping:** DuckDuckGo Search (DDGS), BeautifulSoup (BS4), Google News RSS


* **Frontend UI:** HTML5, Tailwind CSS, Server-Sent Events (JS), Mermaid.js (for live architecture visualization)



---

## ⚙️ Installation & Quick Start

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/veritas-news-provenance.git
cd veritas-news-provenance

```


2. **Install dependencies:**
```bash
pip install fastapi uvicorn langgraph langchain-openai duckduckgo-search beautifulsoup4 requests pydantic

```


3. **Set Environment Variables:**
You will need an OpenAI-compatible API key.


```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="your-custom-gateway-if-any"

```


4. **Run the Application:**
```bash
python app_v12.py
# The dashboard will be live at http://127.0.0.1:8000

```



## 📊 Interactive Dashboard

VERITAS features a sleek, dark-mode Tailwind CSS dashboard. It visualizes the step-by-step thinking process, renders the live debate transcript between the Red and Blue teams, maps the provenance timeline, and displays the final Supreme Judge credibility score.

To view the dynamic LangGraph architecture diagram, visit `/api/architecture` while the server is running.
