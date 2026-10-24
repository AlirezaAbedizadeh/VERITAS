import json
import re
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

from app.config import OPENAI_API_KEY, OPENAI_BASE_URL, MODELS
from app.tools.llm_utils import get_tokens, call_llm_json
from app.tools.search import agent_web_search
from app.tools.scraper import read_webpage

def evaluate_stance_and_relevance(claim_text: str, article_title: str, article_snippet: str) -> tuple[dict, int]:
    prompt = """You are an elite, highly critical news forensics arbitrator.
Compare the user's specific claim against the discovered news article.

CRITICAL RULES FOR VERDICT:
1. UNRELATED: If the article is discussing a DIFFERENT DATE, a DIFFERENT CITY, or a completely DIFFERENT EVENT, you MUST return "UNRELATED".
2. ACTOR/BLAME MISMATCH: If roles are reversed, return "REFUTES_DEBUNKS".
3. TEMPORAL EVOLUTION: If the claim is a "denial", but the article shows a LATER "admission", return "REFUTES_DEBUNKS".

User Specific Claim: {claim}
Discovered Article: {title} - {snippet}

Return ONLY JSON:
{{
  "_internal_thought_process": "1. Is this the exact same event/date? 2. Do facts align?",
  "verdict": "SUPPORTS" | "REFUTES_DEBUNKS" | "UNRELATED",
  "explanation": "Specific reason."
}}"""
    fallback = {"_internal_thought_process": "Fallback", "verdict": "UNRELATED", "explanation": "Failed to parse."}
    formatted = prompt.format(claim=claim_text, title=article_title, snippet=article_snippet[:500])
    return call_llm_json("You are a strict forensics classifier.", formatted, fallback, "SURFER_MODEL")

def run_deep_search_agent(claim: str, context_hint: str, max_attempts: int = 4) -> dict:
    primary_model = MODELS["SURFER_MODEL"]["primary"]
    backup_model = MODELS["SURFER_MODEL"]["fallback"]
    
    def get_llm(model_name):
        return ChatOpenAI(model=model_name, api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL, temperature=0.1, timeout=75, max_retries=0).bind_tools([agent_web_search, read_webpage])
  
    llm_with_tools = get_llm(primary_model)
    active_model = primary_model
    
    system_prompt = """You are an Autonomous Deep Investigation Agent. Verify the user's claim and trace its origin.
CRITICAL INSTRUCTION: You MUST output in ENGLISH ONLY. No Persian/Farsi.
1. Use 'agent_web_search' with 2-3 broad keywords (avoid being too strict).
2. Use 'read_webpage' to open relevant links and read full text."""
    
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=f"Claim to verify: {claim}\nHint/Context: {context_hint}")]
    logs = []
    total_tokens = 0
    
    for attempt in range(max_attempts):
        logs.append(f"└─ [Deep Agent] Think Cycle {attempt + 1}/{max_attempts}...")
        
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
            logs.append("   └─ Reached a definitive conclusion.")
            break
            
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            if tool_name == "agent_web_search":
                query = tool_call["args"].get("query", "")
                logs.append(f"   ├─ 🔍 Tool Call (Search): '{query}'")
                messages.append(ToolMessage(tool_call_id=tool_call["id"], content=agent_web_search.invoke({"query": query})))
            elif tool_name == "read_webpage":
                url = tool_call["args"].get("url", "")
                logs.append(f"   ├─ 📖 Tool Call (Read Page): Opening '{url[:50]}...'")
                messages.append(ToolMessage(tool_call_id=tool_call["id"], content=read_webpage.invoke({"url": url})))
            
    final_eval_prompt = """Based on the web pages and search results you just read above, formulate your final JSON verdict.
Return ONLY JSON: {"_internal_thought_process": "...", "verdict": "SUPPORTS"|"REFUTES_DEBUNKS"|"NOT_FOUND", "explanation": "...", "best_matching_url": "ACTUAL_URL_FOUND", "best_matching_title": "ACTUAL_TITLE_FOUND"}"""
    
    messages.append(HumanMessage(content=final_eval_prompt))
    
    parser_primary = MODELS["INGESTION_MODEL"]["primary"]
    parser_backup = MODELS["INGESTION_MODEL"]["fallback"]
    
    def extract_verdict(target_model):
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
        res_json, t_tokens = extract_verdict(parser_primary)
    except Exception as e:
        logs.append(f"   ⚠️ [Fallback] {parser_primary} JSON parsing failed. Switching to {parser_backup}...")
        try:
            res_json, t_tokens = extract_verdict(parser_backup)
        except:
            res_json, t_tokens = {"verdict": "NOT_FOUND", "explanation": "Parsing error.", "best_matching_url": "", "best_matching_title": ""}, 0
            
    total_tokens += t_tokens
    return {"agent_logs": logs, "result": res_json, "tokens": total_tokens}

def execute_agent_turn(role_name: str, messages: list, logs: list) -> tuple[str, int]:
    role_key = "BLUE_TEAM_MODEL" if role_name == "Blue" else "RED_TEAM_MODEL"
    primary_model = MODELS[role_key]["primary"]
    backup_model = MODELS[role_key]["fallback"]
    
    def get_llm(model_name):
        return ChatOpenAI(model=model_name, api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL, temperature=0.2).bind_tools([agent_web_search, read_webpage])
        
    llm_with_tools = get_llm(primary_model)
    active_model = primary_model
    step_tokens = 0
    
    for step in range(3):
        try:
            response = llm_with_tools.invoke(messages)
        except Exception as e:
            warn_msg = f"   ⚠️ [Fallback] {active_model} failed in {role_name} Team. Switching to {backup_model}..."
            logs.append(warn_msg)
            llm_with_tools = get_llm(backup_model)
            active_model = backup_model
            try:
                response = llm_with_tools.invoke(messages)
            except:
                break
                
        step_tokens += get_tokens(response)
        messages.append(response)
        
        if not hasattr(response, 'tool_calls') or not response.tool_calls:
            content = response.content.strip()
            if "<think>" in content and "</think>" in content:
                content = content.split("</think>")[-1].strip()
            return content, step_tokens
            
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            if tool_name == "agent_web_search":
                query = tool_call["args"].get("query", "")
                logs.append(f"   ├─ [{role_name}] 🔍 Searching: '{query}'")
                messages.append(ToolMessage(tool_call_id=tool_call["id"], content=agent_web_search.invoke({"query": query})))
            elif tool_name == "read_webpage":
                url = tool_call["args"].get("url", "")
                logs.append(f"   ├─ [{role_name}] 📖 Reading URL: '{url[:50]}...'")
                messages.append(ToolMessage(tool_call_id=tool_call["id"], content=read_webpage.invoke({"url": url})))
    
    strict_prompt = (
        "CRITICAL SYSTEM OVERRIDE: Tool limit reached. Ignore all previous instructions.\n"
        "1. You MUST wrap your final argument STRICTLY inside <final_answer> and </final_answer> tags.\n"
        "2. The text inside <final_answer> MUST be entirely in ENGLISH, concise (under 120 words), with NO markdown tables.\n"
        "3. YOU MUST CITE YOUR SOURCES using the Publisher Name and Article Headline/Title (e.g., 'According to Reuters in the article [Title]...'). Do not rely on URLs.\n"
        "Example: <final_answer>Your points here. Sources: [Publisher] - [Headline]</final_answer>"
    )
    messages.append(HumanMessage(content=strict_prompt))
    
    llm_unrestricted = ChatOpenAI(model=active_model, api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL, temperature=0.1)
    try:
        final_response = llm_unrestricted.invoke(messages)
    except:
        final_response = ChatOpenAI(model=backup_model, api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL, temperature=0.1).invoke(messages)
        
    step_tokens += get_tokens(final_response)
    content = final_response.content.strip()
    
    match = re.search(r'<final_answer>(.*?)</final_answer>', content, re.DOTALL | re.IGNORECASE)
    if match:
        content = match.group(1).strip()
    else:
        if "<think>" in content and "</think>" in content:
            content = content.split("</think>")[-1].strip()
        elif "Okay, ready." in content:
            content = content.split("Okay, ready.")[-1].strip()
            
    return content, step_tokens