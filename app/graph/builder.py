from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from app.schema import NewsProvenanceState
from app.graph.nodes import (
    ingestion_node,
    media_intelligence_node,
    plausibility_node,
    early_exit_node,
    route_after_plausibility,
    provenance_crawler_node,
    geolocal_search_node,
    global_wire_node,
    adversarial_courtroom_node,
    synthesis_node
)

def build_veritas_graph():
    builder = StateGraph(NewsProvenanceState)
    
    builder.add_node("ingestion", ingestion_node)
    builder.add_node("media_intelligence", media_intelligence_node)
    builder.add_node("plausibility", plausibility_node)
    builder.add_node("early_exit", early_exit_node)
    builder.add_node("provenance_crawler", provenance_crawler_node)
    builder.add_node("geolocal_search", geolocal_search_node)
    builder.add_node("global_wire", global_wire_node)
    builder.add_node("adversarial_courtroom", adversarial_courtroom_node)
    builder.add_node("synthesis", synthesis_node)

    builder.add_edge(START, "ingestion")
    builder.add_edge("ingestion", "media_intelligence")
    builder.add_edge("media_intelligence", "plausibility")
    builder.add_conditional_edges("plausibility", route_after_plausibility, {"early_exit": "early_exit", "provenance_crawler": "provenance_crawler"})
    builder.add_edge("early_exit", END)
    builder.add_edge("provenance_crawler", "geolocal_search")
    builder.add_edge("geolocal_search", "global_wire")
    builder.add_edge("global_wire", "adversarial_courtroom")
    builder.add_edge("adversarial_courtroom", "synthesis")
    builder.add_edge("synthesis", END)

    # Compile the graph with memory for interruption capabilities
    return builder.compile(checkpointer=MemorySaver())

# Create a singleton instance to be imported by the FastAPI app
veritas_graph = build_veritas_graph()