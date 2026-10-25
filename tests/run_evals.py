import json
import asyncio
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.graph.builder import veritas_graph

async def run_evaluations():
    with open("tests/eval_cases.json", "r", encoding="utf-8") as f:
        test_cases = json.load(f)
    
    passed = 0
    total = len(test_cases)
    print("Starting End-to-End LLM Evaluations...\n")

    for idx, case in enumerate(test_cases, 1):
        claim = case["claim"]
        print(f"[{idx}/{total}] Testing: {claim}")
        
        initial_state = {"headline": claim, "raw_text": "", "input_url": "", "total_tokens": 0}
        config = {"configurable": {"thread_id": f"eval_{idx}"}, "recursion_limit": 50}
        
        try:
            final_state = await veritas_graph.ainvoke(initial_state, config=config)
            
            absurdity = final_state.get("plausibility", {}).get("absurdity_score", 0)
            actual_sanity = "block" if absurdity >= 60 else "pass"
            actual_verdict = final_state.get("credibility_verdict", "Unknown")
            
            sanity_match = actual_sanity == case["expected_sanity"]
            verdict_match = case["expected_verdict"].lower() in actual_verdict.lower()

            if sanity_match and verdict_match:
                print("  ✅ PASS")
                passed += 1
            else:
                print(f"  ❌ FAIL | Expected: {case['expected_sanity']} & {case['expected_verdict']} | Got: {actual_sanity} & {actual_verdict}")
                
        except Exception as e:
            print(f"  ⚠️ ERROR: {str(e)}")

    print(f"\nEvaluation Complete: {passed}/{total} passed.")

if __name__ == "__main__":
    asyncio.run(run_evaluations())