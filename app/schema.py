import operator
from typing import Annotated, Dict, List, Optional, Set, Any
from typing_extensions import TypedDict
from pydantic import BaseModel

# =====================================================================
# State Schema (LangGraph)
# =====================================================================

class NewsProvenanceState(TypedDict, total=False):
    input_url: str
    headline: str
    raw_text: str
    early_exit_triggered: bool
    early_exit_report: str
    user_summary: str
    atomic_claims: List[Dict[str, Any]]
    keywords_en: List[str]
    involved_countries: List[str]
    
    target_local_domains: List[Dict[str, Any]]
    target_global_wires: List[Dict[str, Any]]
    
    plausibility: Optional[Dict[str, Any]]
    user_defense_input: Optional[str]
    user_defense_eval: Optional[Dict[str, Any]]
    early_exit_triggered: bool
    early_exit_report: Optional[str]
    
    debate_transcript: Annotated[List[str], operator.add]
    total_tokens: Annotated[int, operator.add] 
    
    visited_urls: Annotated[Set[str], operator.or_]
    nodes: Annotated[Dict[str, Dict[str, Any]], operator.ior]
    edges: Annotated[List[Dict[str, Any]], operator.add]
    root_node_url: Optional[str]
    
    local_coverage: List[Dict[str, Any]]
    state_bias_eval: Optional[Dict[str, Any]]
    global_wire_coverage: List[Dict[str, Any]]
    global_gate_passed: bool
    is_debunked_by_wires: bool
    
    user_source_checked: bool
    composite_credibility_score: int
    credibility_verdict: str
    final_audit_report: str
    
    audit_logs: Annotated[List[str], operator.add]

# =====================================================================
# API Request Models (FastAPI)
# =====================================================================

class StartAuditRequest(BaseModel):
    input_url: Optional[str] = ""
    headline: str
    raw_text: str

class ResumeAuditRequest(BaseModel):
    thread_id: str
    user_response: str