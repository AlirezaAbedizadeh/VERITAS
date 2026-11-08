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
CRITICAL MULTILINGUAL RULE: If the input text is in Persian (Farsi) or any other non-English language, you must process it natively but generate summary, claims, and English keywords STRICTLY IN ENGLISH.

Analyze the article and extract verifiable atomic claims and involved countries.
IMPLICIT GEOGRAPHY DEDUCTION: If the text discusses prominent political figures or state agencies, logically deduce their home country into 'involved_countries'.

Crucially, build a TWO-PART "Keyword Bank" for search agents:
1. "keywords_en": Extract 4 to 6 highly specific keywords IN ENGLISH.
2. "keywords_native": Extract 2 to 3 highly specific keywords IN THE NATIVE LANGUAGE of the primary involved country (e.g., Persian/Farsi for Iran, Arabic for Egypt, Russian for Russia). If it is an English-speaking country, just repeat the English keywords.

Return ONLY JSON:
{"generated_headline": "...", "user_summary": "...", "atomic_claims": [{"claim_id": "C1", "claim_text": "..."}], "keywords_en": ["Key1", "Key2"], "keywords_native": ["کلیدواژه۱", "کلیدواژه۲"], "involved_countries": ["Country1"]}"""
    
    fallback = {
        "user_summary": headline or raw_text[:200], 
        "atomic_claims": [{"claim_id": "C1", "claim_text": headline or raw_text[:120]}], 
        "keywords_en": [headline[:20]] if headline else ["News"], 
        "keywords_native": [headline[:20]] if headline else ["News"],
        "involved_countries": []
    }
    
    logs = []
    res, tokens = call_llm_json(system_prompt, full_content, fallback, "INGESTION_MODEL", logs)
    final_headline = headline if headline else res.get("generated_headline", raw_text[:70])

    logs.append(f"[Ingestion] Extracted {len(res.get('atomic_claims', []))} claims.")
    logs.append(f"[Ingestion] EN Keywords: {res.get('keywords_en')}")
    logs.append(f"[Ingestion] Native Keywords: {res.get('keywords_native')}")

    return {
        "headline": final_headline, 
        "raw_text": raw_text, 
        "user_summary": res.get("user_summary", fallback["user_summary"]),
        "atomic_claims": res.get("atomic_claims", fallback["atomic_claims"]), 
        "keywords_en": res.get("keywords_en", fallback["keywords_en"]),
        "keywords_native": res.get("keywords_native", fallback["keywords_native"]),
        "involved_countries": res.get("involved_countries", fallback["involved_countries"]),
        "total_tokens": tokens,
        "audit_logs": logs
    }




def media_intelligence_node(state: NewsProvenanceState) -> dict:
    countries = state.get("involved_countries", [])
    primary_claim = state.get("headline", "")
    countries_context = ", ".join(countries) if countries else "Global Context"
    
    prompt = """You are a Master Media Profiler. Select authoritative media outlets based on the claim's topic. Provide TWO lists:
1. "global_wires": Exactly 10 top-tier global authoritative domains (e.g., reuters.com, apnews.com, bbc.com, aljazeera.com, cnn.com).
2. "local_domains": Exactly 10 regional/specialized domains corresponding to the provided countries. Distribute these 10 outlets among the regions. Include native/state-run domains when relevant (e.g., farsnews.ir, mehrnews.com, en.irna.ir, tehrantimes.com).

Return ONLY JSON: {"target_global_wires": [{"domain": "...", "bias_profile": "...", "trust_weight_score": 90}], "target_local_domains": [{"domain": "...", "bias_profile": "...", "trust_weight_score": 75}]}"""
    
    fallback = {
        "target_global_wires": [
            {"domain": "cnn.com", "bias_profile": "Mainstream", "trust_weight_score": 85}, 
            {"domain": "reuters.com", "bias_profile": "Neutral Wire", "trust_weight_score": 95}
        ], 
        "target_local_domains": []
    }
    
    logs = []
    res, tokens = call_llm_json(
        prompt, 
        f"Claim Topic: {primary_claim}\nRegions: {countries_context}", 
        fallback, 
        "INGESTION_MODEL", 
        logs
    )
    logs.append("[Media Intelligence] Generated custom Trust Weights for 10 Global and 10 Local sources.")
    
    return {
        "target_global_wires": res.get("target_global_wires", fallback["target_global_wires"])[:10], 
        "target_local_domains": res.get("target_local_domains", [])[:10], 
        "total_tokens": tokens, 
        "audit_logs": logs
    }
    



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
    
    fallback = {
        "_internal_thought_process": "Fallback logic triggered. Defaulting to safe passage.",
        "is_absurd": False,
        "absurdity_score": 0,
        "doubt_reasons": []
    }
    
    logs_array = []
    res, t1 = call_llm_json(prompt, f"Headline: {state.get('headline', '')}\nClaims: {json.dumps(claims, ensure_ascii=False)}", fallback, "INGESTION_MODEL", logs_array)
    total_tokens += t1
    
    logs.extend(logs_array)
    logs.append(f"[Sanity Gate] Score: {res.get('absurdity_score', 0)}/100")
    logs.append(f" └─ 🧠 Logic: {res.get('_internal_thought_process', '')}")
    
    updates = {"plausibility": res, "total_tokens": total_tokens, "audit_logs": logs}
    
    if res.get("absurdity_score", 0) >= 50:
        user_defense = interrupt({
            "type": "plausibility_alert",
            "absurdity_score": res["absurdity_score"],
            "reasons": res.get("doubt_reasons", []),
            "prompt": "Flagged as implausible. Provide justification:"
        })
        
        defense_text = str(user_defense).strip().lower()
        if defense_text in ["stop", "exit", "quit", "cancel", "توقف", "خروج"]:
            updates["early_exit_triggered"] = True
            updates["early_exit_report"] = "Audit halted explicitly by user at defense prompt."
            return updates
            
        eval_logs = []
        defense_eval, t2 = call_llm_json(
            """Judge if defense reconciles the logical/causal contradiction. Return JSON: {"updated_verdict": "...", "recalculated_absurdity": int}""",
            f"Defense: {user_defense}",
            {"recalculated_absurdity": 35, "updated_verdict": "Reviewed."},
            "INGESTION_MODEL",
            eval_logs
        )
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
        if decision_text in ["stop", "توقف", "exit", "quit", "cancel", "no", "نه", "خیر", "خروج"]:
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
    
    hint = f"Initial URL to read first: {input_url}" if input_url else f"Start by searching: {', '.join(keywords_en[:2])}"
    
    
    sys_prompt = """You are an Autonomous Investigative Web Surfer mapping the chronological timeline of a news story.
MANDATORY WORKFLOW:
1. If an initial URL is provided, call 'read_webpage' on it immediately.
2. If searching via 'agent_web_search', you MUST inspect the returned URLs and immediately call 'read_webpage' on the top 1-2 most relevant URLs to read full articles and identify exact reporting dates, credited agencies, and quoted sources.
3. DO NOT just execute search after search. A search MUST be followed by 'read_webpage' to inspect the findings."""
    
    messages = [SystemMessage(content=sys_prompt), HumanMessage(content=f"Claim to investigate: {claim}\nHint: {hint}")]
    
    for attempt in range(5):  
        logs.append(f"└─ [Crawler Surfer] Exploration Cycle {attempt + 1}/5...")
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
                raw_url = args.get("url", "")
                logs.append(f"   ├─ 📖 Tool Call (Read Page): Opening '{raw_url[:60]}...'")
                messages.append(ToolMessage(tool_call_id=tc["id"], content=read_webpage.invoke({"url": raw_url})))
                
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







def base_search_pipeline(state: NewsProvenanceState, target_key: str, coverage_key: str, node_label: str) -> dict:
    """
    تابع یکپارچه برای انجام جستجو بر اساس منطق موفق Global Wire.
    """
    logs = [f"[{node_label}] Scanning assigned domains using optimized global logic..."]
    
    
    claims = state.get("atomic_claims", [])
    kw = " ".join([k.replace(":", "").replace("-", "") for k in state.get("keywords_en", [])[:3]])
    primary_claim = claims[0].get("claim_text", "") if claims else state.get("headline", "")
    
    
    targets = state.get(target_key, [])
    
    coverage = []
    total_tokens = 0
    debunked_flag = False

    for target in targets:
        domain = target.get("domain")
        trust_weight = target.get("trust_weight_score", 50)
        if not domain: continue

        
        domain_name = domain.split('.')[0]
        search_query = f"{kw} {domain_name}"
        hits, _ = call_web_search(search_query, max_results=2)

        for h in hits:
            stance_res, t_tokens = evaluate_stance_and_relevance(primary_claim, h["title"], h["content"])
            total_tokens += t_tokens
            verdict = stance_res.get("verdict")
            logs.append(f" └─ ⚖️ Stance Logic ({domain}): {stance_res.get('_internal_thought_process', '')[:120]}...")
            
            if verdict == "UNRELATED": continue
            
            if verdict == "REFUTES_DEBUNKS":
                debunked_flag = True
                status = "❌ REFUTED / DEBUNKED AS RUMOR"
                logs.append(f"[{node_label} Alert] 🚨 {domain} classified this claim as a false rumor!")
            else:
                status = "✅ VERIFIED & SUPPORTED"
                logs.append(f"[{node_label} Corroborated] ✅ {domain} confirmed the event.")

            
            coverage.append({
                "agency": domain,          
                "domain": domain,          
                "title": h["title"],       
                "headline": h["title"],    
                "status": status,
                "stance": verdict,
                "trust_score": trust_weight,
                "explanation": stance_res.get("explanation")
            })
            
            
            if verdict == "REFUTES_DEBUNKS":
                break

    return {
        coverage_key: coverage,
        "is_debunked_by_wires": debunked_flag,
        "total_tokens": total_tokens,
        "audit_logs": logs
    }


def geolocal_search_node(state: NewsProvenanceState) -> dict:
    
    current_targets = state.get("target_local_domains", [])
    timeline_nodes = state.get("nodes", {})
    existing_domains = [t.get("domain") for t in current_targets]
    
    for url_key, node_data in timeline_nodes.items():
        domain = node_data.get("publisher")
        if domain and domain not in existing_domains:
            current_targets.append({"domain": domain, "bias_profile": "Timeline", "trust_weight_score": 60})
            existing_domains.append(domain)
            
    
    state["target_local_domains"] = current_targets
    
    
    return base_search_pipeline(state, "target_local_domains", "local_coverage", "GeoLocal")


def global_wire_node(state: NewsProvenanceState) -> dict:
    
    result = base_search_pipeline(state, "target_global_wires", "global_wire_coverage", "GlobalWire")
    
    
    wire_coverage = result["global_wire_coverage"]
    passed = len([w for w in wire_coverage if "VERIFIED" in w.get("status", "")]) > 0 and not result["is_debunked_by_wires"]
    result["global_gate_passed"] = passed
    
    return result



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
    is_debunked = state.get("is_debunked_by_wires", False)
    wire_cov = state.get("global_wire_coverage", [])
    local_cov = state.get("local_coverage", [])
    plaus = state.get("plausibility", {})
    transcript = state.get("debate_transcript", [])
    nodes_timeline = state.get("nodes", {})
    logs = state.get("audit_logs", [])
    total_tokens = 0
    
    
    
    
    logs.append("[Synthesis] Pooling all discovered sources for final distribution...")
    all_raw_sources = []
    
    for n in nodes_timeline.values():
        if n.get("publisher"):
            all_raw_sources.append({"publisher": n["publisher"], "title": n.get("title", ""), "origin": "Timeline"})
            
    for w in wire_cov:
        all_raw_sources.append({"publisher": w.get("agency"), "title": w.get("title"), "origin": "Global Search"})
        
    for l in local_cov:
        all_raw_sources.append({"publisher": l.get("domain"), "title": l.get("headline"), "origin": "Local Search"})
        
    import re
    for round_text in transcript:
        mentions = re.findall(r'\[(.*?)\]\s*-\s*\[(.*?)\]', round_text)
        for pub, title in mentions:
            all_raw_sources.append({"publisher": pub, "title": title, "origin": "Courtroom Debate"})

    
    
    
    countries_str = ", ".join(state.get("involved_countries", []))
    class_prompt = f"""You are a Source Router. Review the provided list of raw sources discovered across all agents.
The involved countries in this news are: {countries_str}.
Categorize EVERY source strictly into:
1. "Local": Regional agencies, state-run media, or local papers from the involved countries.
2. "Global": International wires or media outside those countries.

Return ONLY JSON:
{{
  "Local": [{{"publisher": "...", "title": "...", "origin": "..."}}],
  "Global": [{{"publisher": "...", "title": "...", "origin": "..."}}]
}}"""

    class_res, class_tokens = call_llm_json(
        class_prompt, 
        json.dumps(all_raw_sources, ensure_ascii=False), 
        {"Local": [], "Global": []}, 
        "INGESTION_MODEL", 
        logs
    )
    total_tokens += class_tokens
    
    
    
    
    
    updated_local_coverage = []
    for s in class_res.get("Local", []):
        updated_local_coverage.append({
            "domain": s.get("publisher", "Unknown"),
            "headline": s.get("title", "Report referenced"),
            "stance": s.get("stance", "SUPPORTS")  
        })
        
    updated_global_wire = []
    for s in class_res.get("Global", []):
        updated_global_wire.append({
            "agency": s.get("publisher", "Unknown"),
            "title": s.get("title", "Report referenced"),
            "status": s.get("status", "✅ VERIFIED & SUPPORTED")
        })

    
    
    
    logs.append("[Synthesis] Waking up Supreme LLM Judge to review all objective evidence...")
    judge_prompt = """You are the Supreme Synthesis Arbitrator. Review the evidence and provide an objective score (0-100).
Return ONLY JSON: 
{
  "_internal_thought_process": "...", 
  "composite_credibility_score": integer, 
  "credibility_verdict": "...", 
  "final_audit_report": "..."
}"""

    payload = f"Claim: {state.get('headline', '')}\nLocal (Filtered): {json.dumps(updated_local_coverage)}\nGlobal (Filtered): {json.dumps(updated_global_wire)}\nDebate:\n" + "\n".join(transcript)

    judge_res, judge_tokens = call_llm_json(judge_prompt, payload, {"composite_credibility_score": 50, "credibility_verdict": "Evaluated", "final_audit_report": "System evaluated."}, "JUDGE_MODEL", logs)
    total_tokens += judge_tokens

    return {
        "composite_credibility_score": judge_res.get("composite_credibility_score", 50),
        "credibility_verdict": judge_res.get("credibility_verdict", "Evaluated"),
        "final_audit_report": judge_res.get("final_audit_report", "Evaluation complete."),
        "local_coverage": updated_local_coverage,      
        "global_wire_coverage": updated_global_wire,   
        "total_tokens": total_tokens,
        "audit_logs": logs
    }