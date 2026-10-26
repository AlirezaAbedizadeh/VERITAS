import json
import os
import sys
from unittest.mock import patch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.graph.nodes import plausibility_node

def run_isolated_evaluations():
    with open("tests/eval_cases.json", "r", encoding="utf-8") as f:
        test_cases = json.load(f)
    
    passed = 0
    total = len(test_cases)
    print("🚀 Starting Isolated Sanity Gate Test (Using Actual System Prompts)...\n" + "-"*50)

    with patch('app.graph.nodes.interrupt', return_value="exit"):
        for idx, case in enumerate(test_cases, 1):
            claim = case["claim"]
            print(f"[{idx}/{total}] Testing: {claim}")
            
            mock_state = {
                "headline": claim,
                "atomic_claims": [{"claim_id": "C1", "claim_text": claim}]
            }
            
            try:
                result = plausibility_node(mock_state)
                
                plaus_data = result.get("plausibility", {})
                score = plaus_data.get("absurdity_score", 0)
                logic = plaus_data.get("_internal_thought_process", "")
                
                actual_sanity = "block" if score >= 50 else "pass"
                sanity_match = (actual_sanity == case["expected_sanity"])

                if sanity_match:
                    print(f"  ✅ PASS | Score: {score}")
                    passed += 1
                else:
                    print(f"  ❌ FAIL | Expected: {case['expected_sanity']} | Got: {actual_sanity} (Score: {score})")
                
                print(f"  └─ Logic: {logic}\n")
                    
            except Exception as e:
                print(f"  ⚠️ ERROR: {str(e)}\n")

    print("-" * 50)
    print(f"Isolated Evaluation Complete: {passed}/{total} passed.")

if __name__ == "__main__":
    run_isolated_evaluations()