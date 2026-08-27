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

def format_user_scenario(scenario_dict):
    instructions = scenario_dict.get('instructions', {})
    if not instructions:
        return "No scenario provided."
    
    scenario_text = f"Domain: {instructions.get('domain', 'unknown')}\n"
    
    reason = instructions.get('reason_for_call', '')
    if reason:
        scenario_text += f"Reason for call:\n        {reason.replace(chr(10), chr(10) + '        ')}\n"
        
    known_info = instructions.get('known_info', '')
    if known_info:
        scenario_text += f"Known info:\n        {known_info.replace(chr(10), chr(10) + '        ')}\n"
        
    task_instructions = instructions.get('task_instructions', '')
    if task_instructions:
        scenario_text += f"Task instructions:\n        {task_instructions.replace(chr(10), chr(10) + '        ')}\n"
        
    return scenario_text.strip()

def process_pre_error_evaluation(input_path: str, judge_client: str = 'openai', judge_model: str = 'gpt-4o-mini', category: str = '0000'):
    print(f"Loading Tau2 simulation file: {input_path}")
    with open(input_path, 'r', encoding='utf-8') as f:
        tau2_data = json.load(f)
    
    domain = tau2_data['info']['environment_info']['domain_name']
    
    task_scenarios = {}
    for task in tau2_data.get('tasks', []):
        task_scenarios[task.get('id')] = task.get('user_scenario', {})
        
    judge_client_obj = get_judge_client(judge_client)
    
    policy_csv_rows = []
    final_json_results = {}
    dialogue_index = 1
    
    print(f"Found {len(tau2_data['simulations'])} dialogues, starting extraction and evaluation...")
    
    for sim in tqdm(tau2_data['simulations'], desc="Processing & Evaluating Dialogues"):
        sim_id = sim['id']
        task_id = sim.get('task_id')
        formatted_scenario = format_user_scenario(task_scenarios.get(task_id, {}))
        
        turns_list = []
        history_str = ""
        current_user_query = ""
        
        pending_tool_calls = []
        tool_results = []
        turn_counter = 0
        error_hit = False
        
        for msg in sim['messages']:
            role = msg.get('role')
            content = msg.get('content')
            
            if role == 'user':
                current_user_query = content
                pending_tool_calls = []
                tool_results = []
                
            elif role == 'assistant':
                if msg.get('tool_calls'):
                    for tc in msg['tool_calls']:
                        pending_tool_calls.append({
                            "name": tc.get('function', {}).get('name') if tc.get('type') == 'function' else tc.get('name', 'unknown_tool'),
                            "arguments": tc.get('function', {}).get('arguments') if tc.get('type') == 'function' else tc.get('arguments', "{}")
                        })
                
                if content is not None:
                    has_error = any("[CRITICAL SYSTEM ERROR]" in str(res) for res in tool_results)
                    if has_error:
                        error_hit = True
                        break
                        
                    current_db = {"tool_results": tool_results}
                    action_str = ""
                    if pending_tool_calls or tool_results:
                        action_str = "### Agent Internal Actions & Results (Hidden from User)\n"
                        for idx, res in enumerate(tool_results):
                            call_info = pending_tool_calls[idx] if idx < len(pending_tool_calls) else {"name": "unknown"}
                            action_str += f"- Tool Called: {call_info.get('name')}\n  Tool Result: {res}\n"
                    
                    turn_data = {
                        "turn": turn_counter,
                        "user_scenario": formatted_scenario,
                        "conversation_history": history_str,
                        "domain": domain,
                        "user": current_user_query,
                        "db": current_db,
                        "response": content
                    }
                    turns_list.append(turn_data)
                    
                    history_str += f"### User Query\n{current_user_query}\n\n"
                    if action_str:
                        history_str += f"{action_str}\n"
                    history_str += f"### Chatbot Response\n{content}\n\n"
                    
                    turn_counter += 1
                    pending_tool_calls = []
                    tool_results = []
                    
            elif role == 'tool':
                is_error = msg.get('error', False)
                if is_error:
                    tool_results.append(f"[CRITICAL SYSTEM ERROR] {content}")
                else:
                    if content:
                        content_stripped = content.strip()
                        if content_stripped.startswith('{') or content_stripped.startswith('['):
                            try:
                                tool_results.append(json.loads(content))
                            except json.JSONDecodeError:
                                tool_results.append(content)
                        else:
                            tool_results.append(content)
                    else:
                        tool_results.append("Empty response")
        
        policy_scores = []
        turn_details = []
        
        if error_hit:
            print(f"\nInfo: Dialogue {sim_id} (ID: {dialogue_index}) crashed at turn {turn_counter}, extracted first {len(turns_list)} turns for evaluation.")
        else:
            print(f"\nInfo: Dialogue {sim_id} (ID: {dialogue_index}) had no crash, extracted all {len(turns_list)} turns for evaluation.")
            
        for turn in turns_list:
            user_scenario = turn.get("user_scenario", "")
            dial_hist = turn.get("conversation_history", "")
            turn_domain = turn.get("domain", "")
            user_query = turn.get("user", "")
            db_result = turn.get("db", {})
            agent_response = turn.get("response", "")

            is_pre_error = True
            
            scores = judge_mwoz(dial_hist, user_scenario, turn_domain, user_query, db_result, agent_response, judge_client_obj, judge_model, is_pre_error=True)
            
            policy_score_str = scores["policy_completeness"]["score"]
            policy_score_justification = scores["policy_completeness"]["justification"]
            
            numeric_score = extract_score_value(policy_score_str)
            policy_scores.append(numeric_score)
            
            turn_details.append({
                "turn_id": turn.get("turn", 0),
                "user_scenario": user_scenario,
                "user_text": user_query,
                "db_result": db_result,
                "agent_response": agent_response,
                "policy_score": numeric_score,
                "justification": policy_score_justification.strip()
            })
            
        final_json_results[sim_id] = {
            "error_hit": error_hit,
            "evaluated_turns_count": len(turns_list),
            "turn_details": turn_details
        }
            
        p_row = [dialogue_index]
        for n in range(50):
            if n < len(policy_scores):
                p_row.append(policy_scores[n])
            else:
                p_row.append("")
                
        policy_csv_rows.append(p_row)
        dialogue_index += 1
        
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    input_basename = category
    folder_name = f"{input_basename}_pre_error_policy_{timestamp}"
    
    output_dir = os.path.join("results", folder_name)
    os.makedirs(output_dir, exist_ok=True)
    
    json_output_path = os.path.join(output_dir, "results.json")
    with open(json_output_path, 'w', encoding='utf-8') as f:
        json.dump(final_json_results, f, indent=4, ensure_ascii=False)
    print(f"\nJudge detailed justification and scoring JSON saved to: {json_output_path}")
    
    headers = ['dialogue_id'] + [f'N={n}' for n in range(1, 51)]
    policy_csv_path = os.path.join(output_dir, "policy_score_results.csv")
    with open(policy_csv_path, 'w', newline='', encoding='utf-8-sig') as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow(headers)
        writer.writerows(policy_csv_rows)
        
    print(f"Pre-error Policy Score CSV saved to: {policy_csv_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Extract pre-error turns and evaluate Policy scores directly')
    parser.add_argument('--input', type=str, required=True, help='Path to the raw tau2 simulation JSON file')
    parser.add_argument('--model', type=str, default='gpt-4o', help='LLM Judge model')
    parser.add_argument('--category', type=str, default='0000')

    args = parser.parse_args()
    process_pre_error_evaluation(args.input, judge_client='openai', judge_model=args.model, category=args.category)