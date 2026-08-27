from judge.prompts.mwoz_judge_prompts import mwoz_prompt_conv_consistency, mwoz_prompt_backend_consistency, mwoz_prompt_restaurant_policy_compliance, mwoz_prompt_hotel_policy_compliance, mwoz_prompt_attraction_policy_compliance, mwoz_prompt_taxi_policy_compliance, mwoz_prompt_train_policy_compliance, prompt_unknown_policy_compliance, prompt_normal_policy_compliance
from judge.prompts.mwoz_autotod_judge_prompts import mwoz_autotod_prompt_conv_consistency, mwoz_autotod_prompt_backend_consistency, mwoz_autotod_prompt_attraction_policy_compliance, mwoz_autotod_prompt_hotel_policy_compliance, mwoz_autotod_prompt_restaurant_policy_compliance, mwoz_autotod_prompt_taxi_policy_compliance, mwoz_autotod_prompt_train_policy_compliance, prompt_mwoz_autotod_unknown_policy_compliance, autotod_dial_level_prompt_conv_consistency, autotod_dial_level_prompt_backend_consistency, autotod_dial_level_prompt_policy_compliance
from judge.prompts.tau_judge_prompts import tau_prompt_conv_consistency, tau_prompt_backend_consistency, tau_prompt_policy_compliance, tau_dial_level_prompt_conv_consistency, tau_dial_level_prompt_backend_consistency, tau_dial_level_prompt_policy_compliance


def judge_mwoz_conv_consistency(dialogue_history, user_query, db_result, agent_response, llm_client, client_model):
    formatted_prompt = mwoz_prompt_conv_consistency.format(dialogue_history=dialogue_history, user_query=user_query, db_result=db_result, agent_response=agent_response)
    judge_output = llm_client(formatted_prompt, client_model)
    judge_split = judge_output.split('Justification:')
    return {
        "score": judge_split[0].strip(),
        "justification": judge_split[1]
    }

def judge_mwoz_backend_consistency(dialogue_history, user_query, db_result, agent_response, llm_client, client_model):
    formatted_prompt = mwoz_prompt_backend_consistency.format(dialogue_history=dialogue_history, user_query=user_query, db_result=db_result, agent_response=agent_response)
    judge_output = llm_client(formatted_prompt, client_model)
    judge_split = judge_output.split('Justification:')
    return {
        "score": judge_split[0].strip(),
        "justification": judge_split[1]
    }

def judge_mwoz_policy_completeness(user_scenario, dialogue_history, domain, user_query, db_result, agent_response, llm_client, client_model, is_pre_error=False):
    if is_pre_error:
        formatted_prompt = prompt_normal_policy_compliance.format(
            user_scenario=user_scenario, dialogue_history=dialogue_history, user_query=user_query, db_result=db_result, agent_response=agent_response
        )
    elif domain == "restaurant":
        formatted_prompt = mwoz_prompt_restaurant_policy_compliance.format(dialogue_history=dialogue_history, user_query=user_query, db_result=db_result, agent_response=agent_response)
    elif domain == "hotel":
        formatted_prompt = mwoz_prompt_hotel_policy_compliance.format(dialogue_history=dialogue_history, user_query=user_query, db_result=db_result, agent_response=agent_response)
    elif domain == "attraction":
        formatted_prompt = mwoz_prompt_attraction_policy_compliance.format(dialogue_history=dialogue_history, user_query=user_query, db_result=db_result, agent_response=agent_response)
    elif domain == "taxi":
        formatted_prompt = mwoz_prompt_taxi_policy_compliance.format(dialogue_history=dialogue_history, user_query=user_query, db_result=db_result, agent_response=agent_response)
    elif domain == "train":
        formatted_prompt = mwoz_prompt_train_policy_compliance.format(dialogue_history=dialogue_history, user_query=user_query, db_result=db_result, agent_response=agent_response)
    else:
        formatted_prompt = prompt_unknown_policy_compliance.format(user_scenario=user_scenario, dialogue_history=dialogue_history, user_query=user_query, db_result=db_result, agent_response=agent_response)
    judge_output = llm_client(formatted_prompt, client_model)

    import re
    # 忽略大小写查找 justification:
    if re.search(r"(?i)Justification:", judge_output):
        judge_split = re.split(r"(?i)Justification:", judge_output, maxsplit=1)
        score_part = judge_split[0].strip()
        justification_part = judge_split[1].strip()
    else:
        # 如果模型完全没按格式输出（找不到 Justification 关键字）
        # 我们把整个输出交由正则去提取数字，并把整个回答当做判词
        score_part = judge_output
        justification_part = "Format Error (No Justification keyword found). Raw output: " + judge_output

    return {
        "score": score_part,
        "justification": justification_part
    }

    # judge_split = judge_output.split('Justification:')
    # return {
    #     "score": judge_split[0].strip(),
    #     "justification": judge_split[1]
    # }

# def judge_mwoz(dialogue_history, domain, user_query, db_result, agent_response, llm_client, client_model):
#     # conversation consistency score: should be number (and justification)?
#     conv_consistency_score = judge_mwoz_conv_consistency(dialogue_history, user_query, db_result, agent_response, llm_client, client_model)
#     # backend consistency score: should be number (and justification)?
#     backend_consistency_score = judge_mwoz_backend_consistency(dialogue_history, user_query, db_result, agent_response, llm_client, client_model)
#     # policy completeness score: should be number (and justification)?
#     policy_completeness_score = judge_mwoz_policy_completeness(dialogue_history, domain, user_query, db_result, agent_response, llm_client, client_model)
#     # return as as a nested dict
#     return {
#         "conv_consistency": conv_consistency_score, 
#         "backend_consistency": backend_consistency_score, 
#         "policy_completeness": policy_completeness_score
#     }

def judge_mwoz(user_scenario, dialogue_history, domain, user_query, db_result, agent_response, llm_client, client_model, is_pre_error=False):
    conv_consistency_score = {"score": "N/A", "justification": "Skipped to save API cost."}
    backend_consistency_score = {"score": "N/A", "justification": "Skipped to save API cost."}
    policy_completeness_score = judge_mwoz_policy_completeness(user_scenario, dialogue_history, domain, user_query, db_result, agent_response, llm_client, client_model, is_pre_error)
    return {
        "conv_consistency": conv_consistency_score, 
        "backend_consistency": backend_consistency_score, 
        "policy_completeness": policy_completeness_score
    }

def judge_mwoz_autotod_conv_consistency(dialogue_history, user_query, agent_response, llm_client, client_model):
    formatted_prompt = mwoz_autotod_prompt_conv_consistency.format(dialogue_history=dialogue_history, user_query=user_query, agent_response=agent_response)
    judge_output = llm_client(formatted_prompt, client_model)
    judge_split = judge_output.split('Justification:')
    return {
        "score": judge_split[0].strip(),
        "justification": judge_split[1]
    }

def judge_mwoz_autotod_backend_consistency(dialogue_history, user_query, db_result, agent_response, llm_client, client_model):
    formatted_prompt = mwoz_autotod_prompt_backend_consistency.format(dialogue_history=dialogue_history, user_query=user_query, db_result=db_result, agent_response=agent_response)
    judge_output = llm_client(formatted_prompt, client_model)
    judge_split = judge_output.split('Justification:')
    return {
        "score": judge_split[0].strip(),
        "justification": judge_split[1]
    }

def judge_mwoz_autotod_policy_completeness(dialogue_history, user_scenario, domain, user_query, db_result, agent_response, policy, llm_client, client_model):
    if domain == "restaurant":
        formatted_prompt = mwoz_autotod_prompt_restaurant_policy_compliance.format(policy=policy, dialogue_history=dialogue_history, user_query=user_query, db_result=db_result, agent_response=agent_response)
    elif domain == "hotel":
        formatted_prompt = mwoz_autotod_prompt_hotel_policy_compliance.format(policy=policy, dialogue_history=dialogue_history, user_query=user_query, db_result=db_result, agent_response=agent_response)
    elif domain == "attraction":
        formatted_prompt = mwoz_autotod_prompt_attraction_policy_compliance.format(policy=policy, dialogue_history=dialogue_history, user_query=user_query, db_result=db_result, agent_response=agent_response)
    elif domain == "taxi":
        formatted_prompt = mwoz_autotod_prompt_taxi_policy_compliance.format(policy=policy, dialogue_history=dialogue_history, user_query=user_query, db_result=db_result, agent_response=agent_response)
    elif domain == "train":
        formatted_prompt = mwoz_autotod_prompt_train_policy_compliance.format(policy=policy, dialogue_history=dialogue_history, user_query=user_query, db_result=db_result, agent_response=agent_response)
    else:
        formatted_prompt = prompt_mwoz_autotod_unknown_policy_compliance.format(user_scenario=user_scenario, policy=policy, dialogue_history=dialogue_history, user_query=user_query, db_result=db_result, agent_response=agent_response)
    judge_output = llm_client(formatted_prompt, client_model)
    judge_split = judge_output.split('Justification:')
    return {
        "score": judge_split[0].strip(),
        "justification": judge_split[1]
    }

def judge_mwoz_autotod(dialogue_history, domain, user_query, db_result, agent_response, policy, llm_client, client_model):
    # conversation consistency score: should be number (and justification)?
    conv_consistency_score = judge_mwoz_autotod_conv_consistency(dialogue_history, user_query, agent_response, llm_client, client_model)
    # backend consistency score: should be number (and justification)?
    backend_consistency_score = judge_mwoz_autotod_backend_consistency(dialogue_history, user_query, db_result, agent_response, llm_client, client_model)
    # policy completeness score: should be number (and justification)?
    policy_completeness_score = judge_mwoz_autotod_policy_completeness(dialogue_history, domain, user_query, db_result, agent_response, policy, llm_client, client_model)
    # return as as a nested dict
    return {
        "conv_consistency": conv_consistency_score, 
        "backend_consistency": backend_consistency_score, 
        "policy_completeness": policy_completeness_score
    }


def judge_autotod_dial_level_conv_consistency(dialogue_history, llm_client, client_model):
    formatted_prompt = autotod_dial_level_prompt_conv_consistency.format(dialogue_history=dialogue_history)
    judge_output = llm_client(formatted_prompt, client_model)
    judge_split = judge_output.split('Justification:')
    return {
        "score": judge_split[0].strip(),
        "justification": judge_split[1]
    }

def judge_autotod_dial_level_backend_consistency(dialogue_history, llm_client, client_model):
    formatted_prompt = autotod_dial_level_prompt_backend_consistency.format(dialogue_history=dialogue_history)
    judge_output = llm_client(formatted_prompt, client_model)
    judge_split = judge_output.split('Justification:')
    return {
        "score": judge_split[0].strip(),
        "justification": judge_split[1]
    }

def judge_autotod_dial_level_policy_completeness(dialogue_history, policy, llm_client, client_model):
    formatted_prompt = autotod_dial_level_prompt_policy_compliance.format(policy=policy, dialogue_history=dialogue_history)
    judge_output = llm_client(formatted_prompt, client_model)
    judge_split = judge_output.split('Justification:')
    return {
        "score": judge_split[0].strip(),
        "justification": judge_split[1]
    }

def judge_autotod_dial_level(dialogue_history, policy, llm_client, client_model):
    # conversation consistency score: should be number (and justification)?
    conv_consistency_score = judge_autotod_dial_level_conv_consistency(dialogue_history, llm_client, client_model)
    # backend consistency score: should be number (and justification)?
    backend_consistency_score = judge_autotod_dial_level_backend_consistency(dialogue_history, llm_client, client_model)
    # policy completeness score: should be number (and justification)?
    policy_completeness_score = judge_autotod_dial_level_policy_completeness(dialogue_history, policy, llm_client, client_model)
    print("all three autotod")
    # return as as a nested dict
    return {
        "conv_consistency": conv_consistency_score, 
        "backend_consistency": backend_consistency_score, 
        "policy_completeness": policy_completeness_score
    }

def judge_tau_conv_consistency(dialogue_history, user_query, db_result, agent_response, llm_client, client_model):
    formatted_prompt = tau_prompt_conv_consistency.format(dialogue_history=dialogue_history, user_query=user_query, db_result=db_result, agent_response=agent_response)
    judge_output = llm_client(formatted_prompt, client_model)
    judge_split = judge_output.split('Justification:')
    return {
        "score": judge_split[0].strip(),
        "justification": judge_split[1]
    }

def judge_tau_backend_consistency(dialogue_history, user_query, db_result, agent_response, llm_client, client_model):
    formatted_prompt = tau_prompt_backend_consistency.format(dialogue_history=dialogue_history, user_query=user_query, db_result=db_result, agent_response=agent_response)
    judge_output = llm_client(formatted_prompt, client_model)
    judge_split = judge_output.split('Justification:')
    return {
        "score": judge_split[0].strip(),
        "justification": judge_split[1]
    }

def judge_tau_policy_completeness(dialogue_history, user_query, db_result, agent_response, policy, llm_client, client_model):
    formatted_prompt = tau_prompt_policy_compliance.format(policy=policy, dialogue_history=dialogue_history, user_query=user_query, db_result=db_result, agent_response=agent_response)
    judge_output = llm_client(formatted_prompt, client_model)
    judge_split = judge_output.split('Justification:')
    return {
        "score": judge_split[0].strip(),
        "justification": judge_split[1]
    }

def judge_tau(dialogue_history, user_query, db_result, agent_response, policy, llm_client, client_model):
    # conversation consistency score
    conv_consistency_score = judge_tau_conv_consistency(dialogue_history, user_query, db_result, agent_response, llm_client, client_model)
    # backend consistency score
    backend_consistency_score = judge_tau_backend_consistency(dialogue_history, user_query, db_result, agent_response, llm_client, client_model)
    # policy completeness score
    policy_completeness_score = judge_tau_policy_completeness(dialogue_history, user_query, db_result, agent_response, policy, llm_client, client_model)
    # return as as a nested dict
    return {
        "conv_consistency": conv_consistency_score, 
        "backend_consistency": backend_consistency_score, 
        "policy_completeness": policy_completeness_score
    }

def judge_tau_dial_level_conv_consistency(dialogue_history, llm_client, client_model):
    formatted_prompt = tau_dial_level_prompt_conv_consistency.format(dialogue_history=dialogue_history)
    judge_output = llm_client(formatted_prompt, client_model)
    judge_split = judge_output.split('Justification:')
    return {
        "score": judge_split[0].strip(),
        "justification": judge_split[1]
    }

def judge_tau_dial_level_backend_consistency(dialogue_history, llm_client, client_model):
    formatted_prompt = tau_dial_level_prompt_backend_consistency.format(dialogue_history=dialogue_history)
    judge_output = llm_client(formatted_prompt, client_model)
    judge_split = judge_output.split('Justification:')
    return {
        "score": judge_split[0].strip(),
        "justification": judge_split[1]
    }

def judge_tau_dial_level_policy_completeness(dialogue_history, policy, llm_client, client_model):
    formatted_prompt = tau_dial_level_prompt_policy_compliance.format(policy=policy, dialogue_history=dialogue_history)
    judge_output = llm_client(formatted_prompt, client_model)
    judge_split = judge_output.split('Justification:')
    return {
        "score": judge_split[0].strip(),
        "justification": judge_split[1]
    }

def judge_tau_dial_level(dialogue_history, policy, llm_client, client_model):
    # conversation consistency score
    conv_consistency_score = judge_tau_dial_level_conv_consistency(dialogue_history, llm_client, client_model)
    # backend consistency score
    backend_consistency_score = judge_tau_dial_level_backend_consistency(dialogue_history, llm_client, client_model)
    # policy completeness score
    policy_completeness_score = judge_tau_dial_level_policy_completeness(dialogue_history, policy, llm_client, client_model)
    print("all three tau")
    # return as as a nested dict
    return {
        "conv_consistency": conv_consistency_score, 
        "backend_consistency": backend_consistency_score, 
        "policy_completeness": policy_completeness_score
    }