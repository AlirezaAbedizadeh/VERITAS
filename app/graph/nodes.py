import json
import re
from datetime import datetime
from urllib.parse import urlparse
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.types import interrupt
from langchain_core.messages import ToolMessage
from app.schema import NewsProvenanceState
from app.config import OPENAI_API_KEY, OPENAI_BASE_URL, MODELS
from app.tools.scraper import scrape_article_and_links, read_webpage
from app.tools.llm_utils import call_llm_json, get_tokens
from app.tools.search import call_web_search, agent_web_search
from app.graph.agents import evaluate_stance_and_relevance, run_deep_search_agent, execute_agent_turn

def ingestion_node(state: NewsProvenanceState) -> dict:
    headline = state.get("headline", "").strip()
    raw_text = state.get("raw_text", "").strip()
    input_url = state.get("input_url", "").strip()
    if input_url and not raw_text: 
        raw_text = scrape_article_and_links(input_url)["text"]

    full_content = f"HEADLINE: {headline}\n\nBODY TEXT:\n{raw_text}".strip()
    system_prompt = """You are a senior geopolitical news intelligence analyst.
Analyze the article and extract verifiable atomic claims and involved countries.
Crucially, build a rich "Keyword Bank" for search agents. Extract 6 to 8 highly specific keywords IN ENGLISH. Focus on Proper Nouns, specific technical terms, and core events.
AND if the provided headline is missing or empty, generate a precise, objective headline.
Return ONLY JSON:
{"generated_headline": "...", "user_summary": "...", "atomic_claims": [{"claim_id": "C1", "claim_text": "..."}], "keywords_en": ["Key1", "Key2", "Key3", "Key4", "Key5", "Key6"], "involved_countries": ["Country1"]}"""
    
    fallback = {"user_summary": headline or raw_text[:200], "atomic_claims": [{"claim_id": "C1", "claim_text": headline or raw_text[:120]}], "keywords_en": [headline[:20]] if headline else ["News"], "involved_countries": []}
    
    logs = []
    res, tokens = call_llm_json(system_prompt, full_content, fallback, "INGESTION_MODEL", logs)
    final_headline = headline if headline else res.get("generated_headline", raw_text[:70])

    logs.append(f"[Ingestion] Extracted {len(res.get('atomic_claims', []))} claims.")
    logs.append(f"[Ingestion] Keyword Bank Built: {res.get('keywords_en')}")

    return {
        "headline": final_headline, "raw_text": raw_text, "user_summary": res.get("user_summary", fallback["user_summary"]),
        "atomic_claims": res.get("atomic_claims", fallback["atomic_claims"]), "keywords_en": res.get("keywords_en", fallback["keywords_en"]),
        "involved_countries": res.get("involved_countries", fallback["involved_countries"]),
        "total_tokens": tokens,
        "audit_logs": logs
    }

def media_intelligence_node(state: NewsProvenanceState) -> dict:
    countries = state.get("involved_countries", [])
    primary_claim = state.get("headline", "")
    countries_context = ", ".join(countries) if countries else "Global Context"
    prompt = """You are a Master Media Profiler. Select authoritative media outlets based on the claim's topic. Provide TWO lists:
1. "global_wires": Exactly 4 top-tier global authoritative domains.
2. "local_domains": Maximum 6 regional/specialized domains.
Return ONLY JSON: {"target_global_wires": [{"domain": "...", "bias_profile": "...", "trust_weight_score": 90}], "target_local_domains": [{"domain": "...", "bias_profile": "...", "trust_weight_score": 75}]}"""
    fallback = {"target_global_wires": [{"domain": "cnn.com", "bias_profile": "Mainstream", "trust_weight_score": 85}, {"domain": "reuters.com", "bias_profile": "Neutral Wire", "trust_weight_score": 95}], "target_local_domains": []}
    
    logs = []
    res, tokens = call_llm_json(prompt, f"Claim Topic: {primary_claim}\nRegions: {countries_context}", fallback, "INGESTION_MODEL", logs)
    logs.append("[Media Intelligence] Generated custom Trust Weights for sources.")
    
    return {"target_global_wires": res.get("target_global_wires", fallback["target_global_wires"])[:4], "target_local_domains": res.get("target_local_domains", [])[:6], "total_tokens": tokens, "audit_logs": logs}

def plausibility_node(state: NewsProvenanceState) -> dict:
    claims = state.get("atomic_claims", [])
    total_tokens = 0
    logs = ["[Sanity Gate] Checking claim plausibility (Physics & Causal Logic)..."]
    prompt = """You are a closed-world logic evaluator. Analyze claims purely on intrinsic logical consistency and reality-grounding, without external search.

CORE CONCEPT:
Differentiate between "inherently imaginary/impossible" and "plausible but unverified". The exact score you assign MUST be carefully calibrated based on the following scale. Do not pick random numbers.

CALIBRATED SCORING RUBRIC (0-100):

Score 0-49 (Plausible / Needs Search - is_absurd: false):
- 0-15: Completely mundane, everyday events (e.g., accidents, weather, routine politics).
- 16-35: Notable, historically dependent, or specific claims (e.g., historical deaths, specific geopolitical roles, current events).
- 36-49: Highly unusual, surprising, or fringe claims that are still technically bound by physical reality and strictly require a search engine to verify or debunk.

Score 50-100 (Fictional / Absurd - is_absurd: true):
- 50-70: Logical contradictions or semantic category mistakes (e.g., assigning a physical property to an abstract concept).
- 71-89: Clear violations of fundamental terrestrial physics, biology, or spatial limitations.
- 90-100: Pure surrealism, cosmic impossibilities, or absolute nonsense.

OUTPUT FORMAT: You MUST return ONLY a valid JSON object strictly matching this exact JSON Schema:
{
  "type": "object",
  "properties": {
    "_internal_thought_process": {"type": "string", "description": "Justify the exact score based on the rubric. Explain why it falls into that specific numeric range."},
    "is_absurd": {"type": "boolean", "description": "true if score >= 50, otherwise false"},
    "absurdity_score": {"type": "integer"},
    "doubt_reasons": {"type": "array", "items": {"type": "string"}}
  },
  "required": ["_internal_thought_process", "is_absurd", "absurdity_score", "doubt_reasons"]
}"""
    
    fallback = {"_internal_thought_process": "Fallback logic triggered. Defaulting to safe passage.", "is_absurd": False, "absurdity_score": 0, "doubt_reasons": []}
    
    logs_array = []
    res, t1 = call_llm_json(prompt, f"Headline: {state.get('headline', '')}\nClaims: {json.dumps(claims, ensure_ascii=False)}", fallback, "INGESTION_MODEL", logs_array)
    total_tokens += t1
    
    logs.extend(logs_array)
    logs.append(f"[Sanity Gate] Score: {res.get('absurdity_score', 0)}/100")
    logs.append(f" └─ 🧠 Logic: {res.get('_internal_thought_process', '')}")
    
    updates = {"plausibility": res, "total_tokens": total_tokens, "audit_logs": logs}
    
    if res.get("absurdity_score", 0) >= 60:
        user_defense = interrupt({"type": "plausibility_alert", "absurdity_score": res["absurdity_score"], "reasons": res.get("doubt_reasons", []), "prompt": "Flagged as implausible. Provide justification:"})
        
        defense_text = str(user_defense).strip().lower()
        if defense_text in ["stop", "exit", "quit", "cancel"]:
            updates["early_exit_triggered"] = True
            updates["early_exit_report"] = "Audit halted explicitly by user at defense prompt."
            return updates
            
        eval_logs = []
        defense_eval, t2 = call_llm_json("""Judge if defense reconciles the logical/causal contradiction. Return JSON: {"updated_verdict": "...", "recalculated_absurdity": int}""", f"Defense: {user_defense}", {"recalculated_absurdity": 35, "updated_verdict": "Reviewed."}, "INGESTION_MODEL", eval_logs)
        updates["total_tokens"] += t2
        updates["audit_logs"].extend(eval_logs)
        updates["user_defense_eval"] = defense_eval
        
        user_decision = interrupt({
            "type": "proceed_confirmation", 
            "eval_summary": defense_eval.get("updated_verdict"), 
            "recalculated_absurdity": defense_eval.get("recalculated_absurdity"), 
            "prompt": "Do you want to proceed with web verification or halt the audit?",
            "ui_component": "button_group",
            "options": [
                {"label": "Proceed", "value": "proceed", "variant": "primary"},
                {"label": "Exit", "value": "exit", "variant": "danger"}
            ]
        })
        
        decision_text = str(user_decision).strip().lower()
        if decision_text == "exit":
            updates["early_exit_triggered"] = True
            updates["early_exit_report"] = "Audit halted at sanity gate by user selection."
            
    return updates

def route_after_plausibility(state: NewsProvenanceState): 

    is_halted = state.get("early_exit_triggered")
    if is_halted:
        return "early_exit"
    return "provenance_crawler"
def early_exit_node(state: NewsProvenanceState) -> dict:
    return {"composite_credibility_score": 10, "credibility_verdict": "Terminated at Sanity Gate", "final_audit_report": state.get("early_exit_report", "Halted early.")}

def provenance_crawler_node(state: NewsProvenanceState) -> dict:
    logs = ["[Crawler] Deploying Autonomous Web Surfer to map the chronological evolution..."]
    claim = state.get("headline", "")
    input_url = state.get("input_url", "")
    keywords_en = state.get("keywords_en", [])
    total_tokens = 0
    
    primary_model = MODELS["SURFER_MODEL"]["primary"]
    backup_model = MODELS["SURFER_MODEL"]["fallback"]
    
    def get_llm(model_name):
        return ChatOpenAI(model=model_name, api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL, temperature=0.1).bind_tools([agent_web_search, read_webpage])
        
    llm_with_tools = get_llm(primary_model)
    active_model = primary_model
    
    hint = f"Initial URL: {input_url}" if input_url else f"Start by searching: {', '.join(keywords_en[:3])}"
    
    sys_prompt = """You are an Autonomous Provenance Crawler. Your job is to trace the chronological EVOLUTION of this claim across the web.
CRITICAL INSTRUCTIONS:
1. Do not just find the origin. Find how the story changed over time.
2. Use broad search queries (avoid overly long sentences)."""
    
    messages = [SystemMessage(content=sys_prompt), HumanMessage(content=f"Claim: {claim}\nHint: {hint}")]
    for attempt in range(4):
        logs.append(f"└─ [Crawler Surfer] Exploration Cycle {attempt + 1}/4...")
        try:
            response = llm_with_tools.invoke(messages)
        except Exception as e:
            warn_msg = f"   ⚠️ [Fallback] {active_model} failed. Switching to {backup_model}..."
            logs.append(warn_msg)
            llm_with_tools = get_llm(backup_model)
            active_model = backup_model
            try:
                response = llm_with_tools.invoke(messages)
            except:
                break
                
        total_tokens += get_tokens(response)
        messages.append(response)
        if not hasattr(response, 'tool_calls') or not response.tool_calls:
            logs.append("   └─ Narrative evolution mapped.")
            break
        for tc in response.tool_calls:
            name, args = tc["name"], tc["args"]
            if name == "agent_web_search":
                logs.append(f"   ├─ 🔍 Tool Call (Search): '{args.get('query')}'")
                messages.append(ToolMessage(tool_call_id=tc["id"], content=agent_web_search.invoke({"query": args.get("query")})))
            elif name == "read_webpage":
                logs.append(f"   ├─ 📖 Tool Call (Read): Opening '{args.get('url')[:50]}...'")
                messages.append(ToolMessage(tool_call_id=tc["id"], content=read_webpage.invoke({"url": args.get("url")})))

    eval_prompt = """Based on the ACTUAL web pages and search results you just read above, map the chronological timeline. 
CRITICAL: You MUST use the ACTUAL URLs, Titles, and Publishers you found. Do NOT invent 'example.com' or fake dates. If you found nothing, return empty objects.
Return ONLY JSON: {"nodes": {"<actual_url>": {"url": "<actual_url>", "publisher": "<actual_domain>", "title": "<actual_title>", "publish_timestamp": "YYYY-MM-DD", "tier": "Media", "is_root": bool}}, "edges": [], "root_node_url": "<oldest_url>"}"""
    
    messages.append(HumanMessage(content=eval_prompt))
    
    parser_primary = MODELS["INGESTION_MODEL"]["primary"]
    parser_backup = MODELS["INGESTION_MODEL"]["fallback"]
    
    def extract_timeline(target_model):
        llm = ChatOpenAI(model=target_model, api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL, temperature=0.1)
        try:
            res = llm.bind(response_format={"type": "json_object"}).invoke(messages)
        except:
            res = llm.invoke(messages)
        content = res.content.strip()
        if "<think>" in content and "</think>" in content:
            content = content.split("</think>")[-1].strip()
        content = content.replace("```json", "").replace("```", "").strip()
        match = re.search(r'(\{.*\})', content, re.DOTALL)
        if match: content = match.group(1).strip()
        return json.loads(content), get_tokens(res)

    try:
        res_json, t_tokens = extract_timeline(parser_primary)
    except Exception as e:
        logs.append(f"   ⚠️ [Fallback] {parser_primary} JSON parsing failed. Switching to {parser_backup}...")
        try:
            res_json, t_tokens = extract_timeline(parser_backup)
        except:
            res_json, t_tokens = {"nodes": {}, "edges": [], "root_node_url": None}, 0
            
    total_tokens += t_tokens
    
    nodes, edges, root = res_json.get("nodes", {}), res_json.get("edges", []), res_json.get("root_node_url")
    return {"nodes": nodes, "edges": edges, "root_node_url": root, "total_tokens": total_tokens, "audit_logs": logs}

def geolocal_search_node(state: NewsProvenanceState) -> dict:
    logs = ["[GeoSearch] Deploying Deep Search Agent to scan profiled regional outlets..."]
    targets, claims = state.get("target_local_domains", []), state.get("atomic_claims", [])
    primary_claim = claims[0].get("claim_text", "") if claims else state.get("headline", "")
    local_cov, total_tokens = [], 0

    if targets:
        domains_str = ", ".join([d.get("domain", "") for d in targets])
        keywords_bank = ", ".join(state.get("keywords_en", []))
        hint = f"Include these domain names in your search query to find local coverage: {domains_str}. Keywords: {keywords_bank}"
        agent_res = run_deep_search_agent(primary_claim, hint, max_attempts=3)
        logs.extend(agent_res["agent_logs"])
        total_tokens += agent_res.get("tokens", 0)
        r = agent_res["result"]
        if r.get("verdict") == "SUPPORTS" and r.get("best_matching_url"):
            matched_domain = urlparse(r.get("best_matching_url")).netloc
            matched_trust = next((t.get("trust_weight_score", 50) for t in targets if t.get("domain", "") in matched_domain), 50)
            local_cov.append({"source_name": "Regional Agent", "domain": matched_domain, "url": r.get("best_matching_url"), "headline": r.get("best_matching_title"), "stance": r.get("verdict"), "explanation": r.get("explanation"), "trust_score": matched_trust})
            logs.append(f"[GeoSearch Confirmed] Match found: {r.get('best_matching_url')} (Trust: {matched_trust})")
    return {"local_coverage": local_cov, "total_tokens": total_tokens, "audit_logs": logs}

def global_wire_node(state: NewsProvenanceState) -> dict:
    logs = ["[GlobalWire] Scanning dynamically selected Tier-1 international newsrooms..."]
    claims, kw = state.get("atomic_claims", []), " ".join([k.replace(":", "").replace("-", "") for k in state.get("keywords_en", [])[:3]])
    primary_claim = claims[0].get("claim_text", "") if claims else state.get("headline", "")
    global_targets, wire_coverage, debunked_flag = state.get("target_global_wires", []), [], False
    total_tokens = 0

    for target in global_targets:
        wire = target.get("domain")
        trust_weight = target.get("trust_weight_score", 50)
        if not wire: continue
        search_query = f"{kw} {wire.split('.')[0]}"
        hits, _ = call_web_search(search_query, max_results=2)
        for h in hits:
            stance_res, t_tokens = evaluate_stance_and_relevance(primary_claim, h["title"], h["content"])
            total_tokens += t_tokens
            verdict = stance_res.get("verdict")
            logs.append(f" └─ ⚖️ Stance Logic ({wire}): {stance_res.get('_internal_thought_process', '')[:120]}...")
            if verdict == "UNRELATED": continue
            if verdict == "REFUTES_DEBUNKS":
                debunked_flag = True
                wire_coverage.append({"agency": wire, "title": h["title"], "status": "❌ REFUTED / DEBUNKED AS RUMOR", "trust_score": trust_weight, "explanation": stance_res.get("explanation")})
                logs.append(f"[GlobalWire Alert] 🚨 {wire} (Trust: {trust_weight}) classified this claim as a false rumor!")
                break
            if verdict == "SUPPORTS":
                wire_coverage.append({"agency": wire, "title": h["title"], "status": "✅ VERIFIED & SUPPORTED", "trust_score": trust_weight, "explanation": stance_res.get("explanation")})
                logs.append(f"[GlobalWire Corroborated] ✅ {wire} confirmed the event (Trust: {trust_weight}).")
                
    passed = len([w for w in wire_coverage if "VERIFIED" in w["status"]]) > 0 and not debunked_flag
    logs.append(f"[GlobalWire Gate] Result: {'PASSED' if passed else 'PENDING / DEFICIT'}")
    return {"global_wire_coverage": wire_coverage, "global_gate_passed": passed, "is_debunked_by_wires": debunked_flag, "total_tokens": total_tokens, "audit_logs": logs}

def adversarial_courtroom_node(state: NewsProvenanceState) -> dict:
    claim = state.get("headline", "")
    keywords = ", ".join(state.get("keywords_en", []))
    logs = ["[Courtroom] Initiating Red Team vs Blue Team Adversarial Debate..."]
    transcript = []
    total_tokens_used = 0
    
    current_date = datetime.now().strftime("%B %d, %Y")
    lang_lock = f"CRITICAL REQUIREMENT: You MUST speak and generate output ENTIRELY in ENGLISH. TODAY'S DATE IS {current_date}. Do not claim news is from the future."

    blue_sys = (
        f"You are BLUE TEAM (Defense). PROVE this entire claim TRUE using tools. Keywords: {keywords}. {lang_lock}\n"
        "CRITICAL INSTRUCTION: You MUST cite your sources by providing the PUBLISHER NAME and EXACT HEADLINE/TITLE. Do NOT use URLs as proof."
    )
    
    red_sys = (
        f"You are RED TEAM (Prosecutor). PROVE this claim FALSE/OUTDATED/EXAGGERATED using tools. Search for retractions. Keywords: {keywords}. {lang_lock}\n"
        "CRITICAL INSTRUCTIONS:\n"
        "1. Verify Blue Team's cited Publisher and Title. If unverified, PIVOT IMMEDIATELY to debunking the claim with your own independent evidence.\n"
        "2. COMPLETENESS CHECK: Look closely at the ORIGINAL CLAIM. Did the Blue Team only prove one part of a multi-part claim? If they ignored a specific, highly controversial detail (e.g., specific rules, extreme consequences, exact numbers), attack them relentlessly for failing to prove the full claim. Prove that the unaddressed part is FALSE or unsupported.\n"
        "3. EARLY EXIT RULE: ONLY if you can independently verify that EVERY SINGLE PART of the original claim is undeniably TRUE, you MUST include the exact phrase '[CONCESSION_FLAG_TRUE]' anywhere in your final answer to concede."
    )

    blue_msgs = [SystemMessage(content=blue_sys), HumanMessage(content=f"Original Claim to prove TRUE: {claim}")]
    red_msgs = [SystemMessage(content=red_sys), HumanMessage(content=f"Original Claim to prove FALSE: {claim}")]

    MAX_ROUNDS = 2 
    for round_num in range(1, MAX_ROUNDS + 1):
        logs.append(f"└─ ⚖️ Round {round_num}/{MAX_ROUNDS}")
        logs.append(f"   └─ 🔵 Blue Team is investigating...")
        blue_arg, b_tokens = execute_agent_turn("Blue", blue_msgs, logs)
        total_tokens_used += b_tokens
        transcript.append(f"[ROUND {round_num}] BLUE TEAM (Defense):\n{blue_arg}")
        
        red_msgs.append(HumanMessage(content=f"Blue argued:\n{blue_arg}\n\nINSTRUCTION: Apply the COMPLETENESS CHECK. Did Blue ignore a crucial part of the original claim? If so, attack that missing part. Otherwise, verify their sources or pivot to debunking. {lang_lock}"))
        logs.append(f"   └─ 🔴 Red Team is hunting for retractions and checking Blue's sources...")
        red_arg, r_tokens = execute_agent_turn("Red", red_msgs, logs)
        total_tokens_used += r_tokens
        transcript.append(f"[ROUND {round_num}] RED TEAM (Prosecutor):\n{red_arg}")
        
        if "[CONCESSION_FLAG_TRUE]" in red_arg:
            logs.append("   └─ 🛑 Red Team conceded. Terminating debate early to save tokens.")
            break
            
        blue_msgs.append(HumanMessage(content=f"Red attacked with:\n{red_arg}\n\nDefend your position using Publisher/Title citations, and ensure you address ALL parts of the original claim. {lang_lock}"))

    return {"debate_transcript": transcript, "total_tokens": total_tokens_used, "audit_logs": logs}

def synthesis_node(state: NewsProvenanceState) -> dict:
    is_debunked, wire_cov, local_cov, plaus = state.get("is_debunked_by_wires", False), state.get("global_wire_coverage", []), state.get("local_coverage", []), state.get("plausibility", {})
    transcript = state.get("debate_transcript", [])
    nodes_timeline = state.get("nodes", {})
    logs = ["[Synthesis] Waking up Supreme LLM Judge to review all evidence..."]

    judge_prompt = """You are the Supreme Synthesis Arbitrator. 
Review the Debate Transcript, the Timeline Nodes, and the Local/Global coverage.
CRITICAL RULES:
1. READ THE RED TEAM'S CONCLUSION: If the Red Team (Prosecutor) ADMITS they cannot debunk the claim and explicitly states it is VERIFIED or TRUE, you MUST score the claim very high (e.g., 85-100).
2. OVERRIDE RULE: If the claim was an initial denial, but Red Team or Timeline proved they later admitted to it, the claim is OUTDATED/FALSE. Give score <25.
3. Ignore "REFUTED" flags from Global Wires IF the Red Team's deep investigation successfully proved the claim is actually true.
4. Weigh the evidence and 'trust_score' of domains.

Return ONLY JSON: 
{"_internal_thought_process": "1. Did Red Team admit defeat? 2. Final verdict...", "composite_credibility_score": 85, "credibility_verdict": "Verified & Corroborated" | "Debunked/Outdated" | "Unsubstantiated", "final_audit_report": "Comprehensive paragraph explaining the ruling."}"""
    
    payload = f"Claim: {state.get('headline', '')}\nAbsurdity: {plaus.get('absurdity_score', 10)}\nTimeline Nodes: {json.dumps(nodes_timeline, ensure_ascii=False)}\nLocal Coverage: {local_cov}\nGlobal Wires: {wire_cov}\nDEBATE TRANSCRIPT:\n" + "\n".join(transcript)
    
    judge_res, tokens = call_llm_json(judge_prompt, payload, {"composite_credibility_score": 50, "credibility_verdict": "Fallback Evaluated", "final_audit_report": "System fallback triggered."}, "JUDGE_MODEL", logs)
    logs.append(f" └─ 🧠 Judge Logic: {judge_res.get('_internal_thought_process', '')[:200]}...")
    
    return {"composite_credibility_score": judge_res.get("composite_credibility_score", 50), "credibility_verdict": judge_res.get("credibility_verdict", "Evaluated"), "final_audit_report": judge_res.get("final_audit_report", "Evaluation complete."), "total_tokens": tokens, "audit_logs": logs}