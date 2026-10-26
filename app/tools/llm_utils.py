import json
import re
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from app.config import OPENAI_API_KEY, OPENAI_BASE_URL, MODELS

def get_tokens(response) -> int:
    if hasattr(response, "response_metadata") and "token_usage" in response.response_metadata:
        return response.response_metadata["token_usage"].get("total_tokens", 0)
    return 0

def call_llm_json(system_prompt: str, user_prompt: str, fallback_data: dict, role_key: str, logs: list = None) -> tuple[dict, int]:
    primary_model = MODELS[role_key]["primary"]
    backup_model = MODELS[role_key]["fallback"]
    
    def attempt_generation(target_model: str):
        # Force the instruction into the user message to prevent conversational bypass
        enforced_user_prompt = user_prompt + "\n\n[CRITICAL: You must output ONLY valid JSON matching the system schema. No conversational text or explanations.]"
        
        llm = ChatOpenAI(
            model=target_model, 
            api_key=OPENAI_API_KEY, 
            base_url=OPENAI_BASE_URL, 
            temperature=0.1, 
            timeout=75,  
            max_retries=0
        )
        try:
            response = llm.bind(response_format={"type": "json_object"}).invoke([
                SystemMessage(content=system_prompt), 
                HumanMessage(content=enforced_user_prompt)
            ])
            tokens = get_tokens(response)
        except Exception:
            fallback_prompt = system_prompt + "\n\nIMPORTANT: Return ONLY strictly valid JSON. Do not include markdown, explanations, or <think> tags."
            response = llm.invoke([
                SystemMessage(content=fallback_prompt), 
                HumanMessage(content=enforced_user_prompt)
            ])
            tokens = get_tokens(response)
            
        content = response.content.strip()
        
        # 1. Clean <think> tags
        content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
        if "<think>" in content:
            content = content.split("<think>")[0].strip()
            
        # 2. Strip standard Markdown formats
        content = content.replace("```json", "").replace("```", "").strip()
        
        # 3. Extract JSON strictly
        json_match = re.search(r'(\{.*\}|\[.*\])', content, re.DOTALL)
        if json_match:
            content = json_match.group(1).strip()
            
        if not content:
            raise ValueError("API returned an empty string or pure whitespace.")
            
        try:
            return json.loads(content), tokens
        except json.JSONDecodeError as e:
            raw_snippet = content[:200] + ("..." if len(content) > 200 else "")
            raise ValueError(f"JSON Parse Error: {str(e)} | Raw Content: {raw_snippet}")

    try:
        return attempt_generation(primary_model)
    except Exception as primary_err:
        warn_msg = f"   ⚠️ [Fallback Triggered] {primary_model} failed. Routing to backup ({backup_model})..."
        print(f"{warn_msg} Details: {primary_err}")
        if logs is not None:
            logs.append(warn_msg)
        
        try:
            return attempt_generation(backup_model)
        except Exception as backup_err:
            fatal_msg = f"   ❌ [Fatal] Backup {backup_model} also failed. Forcing default structure."
            print(f"{fatal_msg} Details: {backup_err}")
            if logs is not None:
                logs.append(fatal_msg)
            return fallback_data, 0