import json
import uuid
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from fastapi import Request
from langgraph.types import Command
import uvicorn

from app.schema import StartAuditRequest, ResumeAuditRequest
from app.graph.builder import veritas_graph

app = FastAPI(title="VERITAS Autonomous Stream")
templates = Jinja2Templates(directory="app/templates")

def safe_serialize(obj, seen=None):
    if seen is None:
        seen = set()
    obj_id = id(obj)
    if obj_id in seen:
        return "[Circular Reference Removed]"
    if isinstance(obj, dict):
        seen.add(obj_id)
        return {str(k): safe_serialize(v, seen.copy()) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple, set)):
        seen.add(obj_id)
        return [safe_serialize(i, seen.copy()) for i in obj]
    elif isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    else:
        return str(obj)

async def generate_stream_events(graph_input, config):
    yield f"data: {json.dumps({'type': 'init', 'thread_id': config['configurable']['thread_id']})}\n\n"
    yield f"data: {json.dumps({'type': 'log', 'message': '[System] Agentic Network Activated (Micro-Agent Routing)...'})}\n\n"
    
    async for output in veritas_graph.astream(graph_input, config=config):
        for node_name, state_update in output.items():
            if "audit_logs" in state_update:
                for log in state_update["audit_logs"]:
                    yield f"data: {json.dumps({'type': 'log', 'node': node_name, 'message': log})}\n\n"
            
            safe_state = safe_serialize(state_update)
            yield f"data: {json.dumps({'type': 'node_complete', 'node': node_name, 'state': safe_state})}\n\n"
            
            next_nodes_map = {
                "ingestion": "[Media Profiler] Selecting global/local sources...",
                "media_intelligence": "[Sanity Gate] Checking absurdities...",
                "plausibility": "[Crawler] Launching Web Surfer to trace timeline...",
                "provenance_crawler": "[GeoSearch] Scanning local targets...",
                "geolocal_search": "[GlobalWire] Cross-referencing global targets...",
                "global_wire": "[Courtroom] Instantiating Red vs Blue Debate...",
                "adversarial_courtroom": "[Synthesis] Waking up Supreme LLM Judge to review all evidence..."
            }
            if node_name in next_nodes_map and not state_update.get("early_exit_triggered"):
                yield f"data: {json.dumps({'type': 'log', 'message': next_nodes_map[node_name]})}\n\n"
    
    snapshot = veritas_graph.get_state(config)
    if snapshot.next:
        interrupt_payload = snapshot.tasks[0].interrupts[0].value
        yield f"data: {json.dumps({'type': 'interrupt', 'interrupt_data': interrupt_payload})}\n\n"
    else:
        safe_final_state = safe_serialize(snapshot.values)
        yield f"data: {json.dumps({'type': 'done', 'state': safe_final_state})}\n\n"

@app.post("/api/start_stream")
async def start_audit_stream(req: StartAuditRequest):
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}
    initial_input = {"input_url": req.input_url or "", "headline": req.headline.strip(), "raw_text": req.raw_text.strip(), "user_source_checked": False, "is_debunked_by_wires": False, "total_tokens": 0}
    return StreamingResponse(generate_stream_events(initial_input, config), media_type="text/event-stream")

@app.post("/api/resume_stream")
async def resume_audit_stream(req: ResumeAuditRequest):
    config = {"configurable": {"thread_id": req.thread_id}, "recursion_limit": 50}
    return StreamingResponse(generate_stream_events(Command(resume=req.user_response), config), media_type="text/event-stream")

@app.get("/api/architecture", response_class=HTMLResponse)
async def get_graph_architecture():
    try:
        mermaid_syntax = veritas_graph.get_graph().draw_mermaid()
        html_content = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <title>VERITAS Hybrid Architecture</title>
            <script type="module">
                import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
                mermaid.initialize({{ startOnLoad: true, theme: 'dark' }});
            </script>
            <style>
                body {{ background-color: #0b0f19; display: flex; justify-content: center; padding: 40px; margin: 0; }}
                .mermaid {{ background-color: #1e293b; padding: 30px; border-radius: 15px; box-shadow: 0 10px 15px -3px rgba(0,0,0,0.3); max-width: 95vw; overflow: auto; }}
            </style>
        </head>
        <body>
            <div class="mermaid">
                {mermaid_syntax}
            </div>
        </body>
        </html>
        """
        return HTMLResponse(content=html_content)
    except Exception as e:
        return HTMLResponse(content=f"<h3 style='color:red;'>Error: {str(e)}</h3>", status_code=500)

@app.get("/", response_class=HTMLResponse)
async def serve_dashboard(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

if __name__ == "__main__":
    print(f"🚀 VERITAS Micro-Agent Engine Live at: http://127.0.0.1:8100")
    uvicorn.run("app.main:app", host="127.0.0.1", port=8055, reload=True)