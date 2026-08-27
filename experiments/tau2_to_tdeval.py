import json
import sys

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

def convert_tau2_to_tdeval(input_path, output_path):
    with open(input_path, 'r', encoding='utf-8') as f:
        tau2_data = json.load(f)
    
    domain = tau2_data['info']['environment_info']['domain_name']
    agent_model = tau2_data['info']['agent_info']['llm']
    
    task_scenarios = {}
    for task in tau2_data.get('tasks', []):
        task_scenarios[task.get('id')] = task.get('user_scenario', {})
    
    agent_client = "unknown"
    if "gpt" in agent_model.lower():
        agent_client = "openai"

    tdeval_output = {
        "metadata": {
            "agent_client": agent_client,
            "agent_model": agent_model
        },
        "dialogues": {}
    }
    
    for sim in tau2_data['simulations']:
        sim_id = sim['id']
        
        task_id = sim.get('task_id')
        raw_scenario = task_scenarios.get(task_id, {})
        formatted_scenario = format_user_scenario(raw_scenario)
        
        turns_list = []
        
        history_str = ""
        current_user_query = ""
        
        pending_tool_calls = []
        tool_results = []
        turn_counter = 0
        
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
                    current_db = {"tool_results": tool_results}
                    
                    action_str = ""
                    if pending_tool_calls or tool_results:
                        action_str = "### Agent Internal Actions & Results (Hidden from User)\n"
                        for idx, res in enumerate(tool_results):
                            call_info = pending_tool_calls[idx] if idx < len(pending_tool_calls) else {"name": "unknown"}
                            action_str += f"- Tool Called: {call_info.get('name')}\n"
                            action_str += f"  Tool Result: {res}\n"
                    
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
        
        tdeval_output["dialogues"][sim_id] = turns_list

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(tdeval_output, f, indent=4, ensure_ascii=False)
        
    print(f"Batch processing completed. Successfully parsed {len(tau2_data['simulations'])} dialogues.")
    print(f"Results exported to: {output_path}")
 
if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Error: Insufficient arguments.")
        print("Usage: python tau2_to_tdeval.py <input_tau2_json_file> <output_tdeval_json_file>")
        sys.exit(1)
        
    convert_tau2_to_tdeval(sys.argv[1], sys.argv[2])