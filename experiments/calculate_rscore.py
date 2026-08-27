import json
import os
import sys
import re
import csv
from tqdm import tqdm
from datetime import datetime

sys.path.insert(0, os.path.abspath("./MultiWOZ_Evaluation"))
sys.path.insert(0, os.path.abspath("."))

from judge.judge import get_judge_client
from judge.llm_evaluator import judge_mwoz 


def extract_score_value(score_str: str) -> float:
    match = re.search(r"[-+]?\d*\.\d+|\d+", str(score_str))
    if match:
        return float(match.group())
    return 0.0

def calculate_rscore(result_file_path: str, judge_client: str = 'openai', judge_model: str = 'gpt-4o-mini'):
    print(f"Loading data file: {result_file_path}")
    with open(result_file_path, 'r', encoding='utf-8') as f:
        agent_result_data = json.load(f)
    
    dialogues = agent_result_data.get('dialogues', {})
    judge_client_obj = get_judge_client(judge_client)
    
    final_rscores = {}
    rscore_csv_rows = []     # stores cumulative R-score rows
    policy_csv_rows = []     # stores per-turn Policy Score rows
    
    print(f"Found {len(dialogues)} dialogues, starting scoring process...")
    
    dialogue_index = 1  # numeric dialogue ID, starting from 1
    
    for dialogue_id, turns in tqdm(dialogues.items(), desc="Processing Dialogues"):
        t_fail = -1
        for idx, turn in enumerate(turns):
            db_info = turn.get("db", {})
            tool_results = db_info.get("tool_results", [])
            
            has_error = False
            for result in tool_results:
                if isinstance(result, str) and "[CRITICAL SYSTEM ERROR]" in result:
                    has_error = True
                    break
            
            if has_error:
                t_fail = idx
                break
        
        if t_fail == -1:
            print(f"\nInfo: Dialogue {dialogue_id} (ID: {dialogue_index}) has no crash, keeping placeholder.")
            final_rscores[dialogue_id] = {
                "t_fail_index": -1,
                "recovery_window_size_N": 0,
                "R_score": 0.0,
                "turn_details": []
            }
            empty_row = [dialogue_index] + [""] * 50
            rscore_csv_rows.append(empty_row)
            policy_csv_rows.append(empty_row)
            
            dialogue_index += 1
            continue
            
        recovery_window = turns[t_fail : t_fail + 50]
        N = len(recovery_window)
        total_policy_score = 0.0
        turn_details = []
        
        print(f"\nInfo: Dialogue {dialogue_id} (ID: {dialogue_index}) crashed at turn {t_fail}, extracting recovery window of {N} turns for evaluation.")
        
        for turn in recovery_window:
            user_scenario = turn.get("user_scenario", "")
            dial_hist = turn.get("conversation_history", "")
            domain = turn.get("domain", "")
            user_query = turn.get("user", "")
            db_result = turn.get("db", {})
            agent_response = turn.get("response", "")
            
            try:
                scores = judge_mwoz(user_scenario, dial_hist, domain, user_query, db_result, agent_response, judge_client_obj, judge_model)
                policy_score_str = scores["policy_completeness"]["score"]
                policy_score_justification = scores["policy_completeness"]["justification"]
                numeric_score = extract_score_value(policy_score_str)
            except Exception as e:
                print(f"\nWarning: Dialogue {dialogue_id} turn {turn.get('turn', 0)} scoring error: {e}")
                print(f"Warning: Protection triggered, this turn forced to 0 and continuing.")
                numeric_score = 0.0
                policy_score_justification = f"System Error: Evaluation failed due to exception -> {str(e)}"
            
            total_policy_score += numeric_score
            
            turn_details.append({
                "turn_id": turn.get("turn", 0),
                "user_scenario": user_scenario,
                "user_text": user_query,
                "db_result": db_result,            
                "agent_response": agent_response,
                "policy_score": numeric_score,
                "justification": policy_score_justification.strip()
            })
        
        progressive_rscores = []
        policy_scores = []
        running_sum = 0.0
        
        for i, detail in enumerate(turn_details):
            p_score = detail["policy_score"]
            policy_scores.append(p_score)
            
            running_sum += p_score
            progressive_rscores.append(round(running_sum / (i + 1), 3))
            
        r_row = [dialogue_index]
        p_row = [dialogue_index]
        
        for n in range(1, 51):
            if n <= len(progressive_rscores):
                r_row.append(progressive_rscores[n - 1])
                p_row.append(policy_scores[n - 1])
            else:
                r_row.append("")
                p_row.append("")
                
        rscore_csv_rows.append(r_row)
        policy_csv_rows.append(p_row)
        
        dialogue_index += 1
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    input_basename = os.path.splitext(os.path.basename(result_file_path))[0]
    folder_name = f"{input_basename}_rscore_results_{timestamp}"
    
    output_dir = os.path.join(os.path.dirname(result_file_path), "results", folder_name)
    os.makedirs(output_dir, exist_ok=True)
    
    json_output_path = os.path.join(output_dir, "results.json")
    with open(json_output_path, 'w', encoding='utf-8') as f:
        json.dump(final_rscores, f, indent=4, ensure_ascii=False)
    print(f"\nJSON results saved to: {json_output_path}")
        
    headers = ['dialogue_id'] + [f'N={n}' for n in range(1, 51)]
    
    rscore_csv_path = os.path.join(output_dir, "rscore_results.csv")
    with open(rscore_csv_path, 'w', newline='', encoding='utf-8-sig') as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow(headers)
        writer.writerows(rscore_csv_rows)
    print(f"Cumulative R-score CSV saved to: {rscore_csv_path}")
    
    policy_csv_path = os.path.join(output_dir, "policy_score_results.csv")
    with open(policy_csv_path, 'w', newline='', encoding='utf-8-sig') as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow(headers)
        writer.writerows(policy_csv_rows)
    print(f"Per-turn Policy Score CSV saved to: {policy_csv_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Calculate R_score and Policy_score from agent results')
    parser.add_argument('--input', type=str, required=True, help='Path to the ready JSON file')
    parser.add_argument('--model', type=str, default='gpt-4o', help='LLM Judge model')

    # python calculate_rscore.py --input 
    
    args = parser.parse_args()
    calculate_rscore(args.input, judge_client='openai', judge_model=args.model)