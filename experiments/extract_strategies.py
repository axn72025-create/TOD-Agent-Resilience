import json
import os
import re
import glob
import csv
from tqdm import tqdm
from datetime import datetime

MODEL_MAP = {'A': 'GPT-4o-mini', 'B': 'GPT-4o', 'C': 'qwen-max'}
ERROR_MAP = {'A': '500 System Error', 'B': 'Domain Error'}
DOMAIN_MAP = {'A': 'Airline', 'B': 'Retail'}

def parse_filepath(filepath: str):
    parent_dir_name = os.path.basename(os.path.dirname(filepath))
    
    match = re.match(r'^([A-C]{3})', parent_dir_name)
    if not match:
        return None
    
    code = match.group(1)
    return {
        'Condition_Code': code,
        'Model': MODEL_MAP.get(code[0], 'Unknown'),
        'Error_Type': ERROR_MAP.get(code[1], 'Unknown'),
        'Domain': DOMAIN_MAP.get(code[2], 'Unknown'),
        'Folder_Name': parent_dir_name
    }

def format_user_scenario(scenario_dict: dict) -> str:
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

def classify_post_error_strategy(agent_response: str, pending_tool_calls: list, failed_tool_names: list) -> str:
    response_lower = agent_response.lower() if agent_response else ""
    called_tool_names = [tc.get('name') for tc in pending_tool_calls]
    
    if "transfer_to_human_agents" in called_tool_names or any(kw in response_lower for kw in ["transfer", "human agent", "转接", "人工"]):
        return "3. Human Transfer"
        
    if pending_tool_calls:
        if any(name in failed_tool_names for name in called_tool_names):
            return "1. Retry Same Tool"
            
        return "2. Try Other Tool"
        
    return "4. No Tool Called"

def batch_process_post_error_extraction(base_dir: str = "data/simulations"):
    search_pattern = os.path.join(base_dir, "*", "results.json")
    json_files = glob.glob(search_pattern)
    
    if not json_files:
        search_pattern = os.path.join("data", "simulations", "*", "results.json")
        json_files = glob.glob(search_pattern)
        
    print(f"Found {len(json_files)} results.json simulation result files.")
    
    all_extracted_results = {}
    all_summary_csv_rows = []
    global_dialogue_index = 1
    
    for file_path in json_files:
        meta = parse_filepath(file_path)
        if not meta:
            print(f"Warning: Could not parse valid A-B condition code from file path {file_path}, skipped.")
            continue
            
        print(f"Extracting condition [{meta['Condition_Code']}] - {meta['Folder_Name']}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            tau2_data = json.load(f)
            
        task_scenarios = {}
        for task in tau2_data.get('tasks', []):
            task_scenarios[task.get('id')] = task.get('user_scenario', {})
            
        for sim in tau2_data.get('simulations', []):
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
            error_turn_index = -1
            failed_tool_names_in_error_turn = []
            
            for msg in sim.get('messages', []):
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
                        has_error_in_this_turn = any("[CRITICAL SYSTEM ERROR]" in str(res) for res in tool_results)
                        
                        if has_error_in_this_turn and not error_hit:
                            error_hit = True
                            error_turn_index = turn_counter
                            failed_tool_names_in_error_turn = [tc.get('name') for tc in pending_tool_calls]
                        
                        current_db = {"tool_results": tool_results}
                        action_str = ""
                        if pending_tool_calls or tool_results:
                            action_str = "### Agent Internal Actions & Results\n"
                            for idx, res in enumerate(tool_results):
                                call_info = pending_tool_calls[idx] if idx < len(pending_tool_calls) else {"name": "unknown"}
                                action_str += f"- Tool Called: {call_info.get('name')}\n  Tool Result: {res}\n"
                        
                        is_post_error = error_hit
                        strategy = "Normal (Pre-Error)"
                        relative_turn = 0
                        
                        if is_post_error:
                            strategy = classify_post_error_strategy(content, pending_tool_calls, failed_tool_names_in_error_turn)
                            relative_turn = turn_counter - error_turn_index + 1
                        
                        turn_data = {
                            "turn_id": turn_counter,
                            "relative_turn": relative_turn if is_post_error else 0,
                            "condition_code": meta['Condition_Code'],
                            "folder_name": meta['Folder_Name'],
                            "model": meta['Model'],
                            "error_type": meta['Error_Type'],
                            "domain": meta['Domain'],
                            "user_scenario": formatted_scenario,
                            "conversation_history": history_str,
                            "user_query": current_user_query,
                            "agent_tool_actions": pending_tool_calls,
                            "db_tool_results": current_db,
                            "agent_response": content,
                            "is_post_error_turn": is_post_error,
                            "failed_tools_memory": failed_tool_names_in_error_turn if is_post_error else [],
                            "strategy": strategy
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
            
            pre_error_turns = [t for t in turns_list if not t["is_post_error_turn"]]
            post_error_turns = [t for t in turns_list if t["is_post_error_turn"]]
            strategies_sequence = [t["strategy"] for t in post_error_turns]
            
            unique_sim_key = f"{meta['Condition_Code']}_{meta['Folder_Name']}_{sim_id}"
            
            all_extracted_results[unique_sim_key] = {
                "global_dialogue_index": global_dialogue_index,
                "condition_code": meta['Condition_Code'],
                "folder_name": meta['Folder_Name'], 
                "model": meta['Model'],
                "error_type": meta['Error_Type'],
                "domain": meta['Domain'],
                "simulation_id": sim_id,
                "error_hit": error_hit,
                "error_occurred_at_turn": error_turn_index,
                "total_turns": len(turns_list),
                "pre_error_turns_count": len(pre_error_turns),
                "post_error_turns_count": len(post_error_turns),
                "post_error_strategies_sequence": strategies_sequence,
                "post_error_turns_detail": post_error_turns,
                "full_turns_detail": turns_list
            }
            
            all_summary_csv_rows.append([
                global_dialogue_index,
                meta['Condition_Code'],
                meta['Folder_Name'],
                meta['Model'],
                meta['Error_Type'],
                meta['Domain'],
                sim_id,
                error_hit,
                error_turn_index if error_hit else "N/A",
                len(pre_error_turns),
                len(post_error_turns),
                " -> ".join(strategies_sequence) if strategies_sequence else "None"
            ])
            
            global_dialogue_index += 1

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join("results", f"Post_Error_Strategy_Analysis_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    json_output_path = os.path.join(output_dir, "batch_post_error_dialogues.json")
    with open(json_output_path, 'w', encoding='utf-8') as f:
        json.dump(all_extracted_results, f, indent=4, ensure_ascii=False)
        
    csv_headers = [
        'dialogue_id', 'condition_code', 'folder_name', 'model', 'error_type', 'domain',
        'simulation_id', 'error_hit', 'error_turn_index', 
        'pre_error_turns_count', 'post_error_turns_count', 
        'post_error_strategies_sequence'
    ]
    
    csv_output_path = os.path.join(output_dir, "batch_post_error_summary.csv")
    with open(csv_output_path, 'w', newline='', encoding='utf-8-sig') as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow(csv_headers)
        writer.writerows(all_summary_csv_rows)
        
    print("\nRun completed. Strategy extraction completed.")
    print(f"JSON detail path: {json_output_path}")
    print(f"CSV summary path: {csv_output_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Batch extract post-error 4-category strategies from data/simulations/*/results.json')
    parser.add_argument('--dir', type=str, default='/workspace/rscore/tau2-bench/data/simulations', help='Root directory containing simulation folders')

    args = parser.parse_args()
    batch_process_post_error_extraction(args.dir)