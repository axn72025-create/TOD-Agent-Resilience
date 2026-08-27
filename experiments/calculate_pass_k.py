import os
import json
import glob
from pathlib import Path
from collections import defaultdict
import math
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

MODEL_MAP = {
    'A': 'gpt-4o-mini',
    'B': 'gpt-4o',
    'C': 'qwen-max'
}

ERROR_MAP = {
    '0': 'Baseline',
    'A': '500 Error',
    'B': 'Domain Error'
}

DOMAIN_MAP = {
    'A': 'Airline',
    'B': 'Retail'
}

def parse_folder_prefix(folder_name: str):
    prefix = folder_name[:4].upper()
    if len(prefix) < 4:
        return None
    
    m_code, e_code, d_code, _ = prefix[0], prefix[1], prefix[2], prefix[3]
    
    model = MODEL_MAP.get(m_code)
    error = ERROR_MAP.get(e_code)
    domain = DOMAIN_MAP.get(d_code)
    
    if model and error and domain:
        return model, error, domain
    return None

def load_task_success_status(json_path: str) -> dict:
    task_results = {}
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Warning: Failed to read JSON: {json_path}, error: {e}")
        return task_results

    def extract_success(item):
        if isinstance(item, (bool, int, float)):
            return (item == 1 or item is True)
        if not isinstance(item, dict):
            return False
            
        succ = item.get('success')
        if succ is not None:
            return bool(succ)
        
        reward = item.get('reward', item.get('score'))
        
        if reward is None and isinstance(item.get('reward_info'), dict):
            reward_info = item['reward_info']
            reward = reward_info.get('reward', reward_info.get('score'))
            
        if reward is None:
            reward = 0
            
        return (reward == 1.0 or reward is True)

    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                tid = item.get('task_id') or item.get('id') or item.get('task')
                if tid is not None:
                    task_results[str(tid)] = extract_success(item)

    elif isinstance(data, dict):
        sims = data.get('simulations') or data.get('results')
        
        if isinstance(sims, list):
            for item in sims:
                if isinstance(item, dict):
                    tid = item.get('task_id') or item.get('id') or item.get('task')
                    if tid is not None:
                        task_results[str(tid)] = extract_success(item)
                        
        elif isinstance(sims, dict):
            for tid, item in sims.items():
                task_results[str(tid)] = extract_success(item)
                
        else:
            for tid, item in data.items():
                if tid not in ['info', 'timestamp', 'tasks', 'simulation_index']:
                    task_results[str(tid)] = extract_success(item)
                    
    return task_results

def calculate_metrics(base_dir: str):
    data_store = defaultdict(lambda: defaultdict(list))
    
    pattern = os.path.join(base_dir, "**", "results.json")
    json_files = glob.glob(pattern, recursive=True)
    
    print(f"Found {len(json_files)} results.json files under [{base_dir}]")
    
    parsed_count = 0
    for jf in json_files:
        folder_name = Path(jf).parent.name
        parsed = parse_folder_prefix(folder_name)
        if not parsed:
            continue
            
        parsed_count += 1
        model, error, domain = parsed
        key = (model, error, domain)
        
        task_status = load_task_success_status(jf)
        for task_id, is_success in task_status.items():
            data_store[key][task_id].append(is_success)
            
    print(f"Successfully matched and parsed prefixes of {parsed_count} folders\n")
    
    records = []
    
    for (model, error, domain), task_dict in data_store.items():
        p1_scores = []
        p2_scores = []
        p3_scores = []
        
        for task_id, runs in task_dict.items():
            n = len(runs)
            c = sum(runs)
            
            if n >= 1:
                p1_scores.append(c / n)
            
            if n >= 2:
                p2_scores.append(math.comb(c, 2) / math.comb(n, 2))

            if n >= 3:
                p3_scores.append(math.comb(c, 3) / math.comb(n, 3))
                
        if p1_scores:
            records.append({
                'Model': model,
                'Error Condition': error,
                'Domain': domain,
                'Metric': 'pass^1',
                'Score': sum(p1_scores) / len(p1_scores),
                'Tasks': len(p1_scores)
            })
            
        if p2_scores:
            records.append({
                'Model': model,
                'Error Condition': error,
                'Domain': domain,
                'Metric': 'pass^2',
                'Score': sum(p2_scores) / len(p2_scores),
                'Tasks': len(p2_scores)
            })

        if p3_scores:
            records.append({
                'Model': model,
                'Error Condition': error,
                'Domain': domain,
                'Metric': 'pass^3',
                'Score': sum(p3_scores) / len(p3_scores),
                'Tasks': len(p3_scores)
            })
        elif p1_scores:
            print(f"  Note: Group ({model}, {error}, {domain}) has fewer than 2 repeated runs, cannot compute Pass^2 (requires at least 2 independent runs per group).")
        else:
            print(f"  Note: Group ({model}, {error}, {domain}) has no valid task data, cannot compute Pass^1 or Pass^2.")
            
    df = pd.DataFrame(records)
    return df

def plot_pass_comparison(df: pd.DataFrame, output_path: str = "results/tau2_pass_comparison.png"):
    if df.empty:
        print("\nError: Failed to extract valid data from JSON files.")
        return

    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)

    sns.set_theme(style="whitegrid", font_scale=1.05)
    
    models = ['gpt-4o-mini', 'gpt-4o', 'qwen-max']
    domains = ['Airline', 'Retail']
    
    existing_models = [m for m in models if m in df['Model'].unique()] or list(df['Model'].unique())
    existing_domains = [d for d in domains if d in df['Domain'].unique()] or list(df['Domain'].unique())
    
    n_rows = len(existing_models)
    n_cols = len(existing_domains)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.0 * n_cols, 4.5 * n_rows), squeeze=False, sharey=True)
    
    error_order = ['Baseline', '500 Error', 'Domain Error']
    metric_order = ['pass^1', 'pass^2', 'pass^3']
    palette = {"pass^1": "#76c491", "pass^2": "#D95F02", "pass^3": "#1f77b4"}

    for r_idx, model in enumerate(existing_models):
        for c_idx, domain in enumerate(existing_domains):
            ax = axes[r_idx][c_idx]
            sub_df = df[(df['Model'] == model) & (df['Domain'] == domain)]
            
            if sub_df.empty:
                ax.text(0.5, 0.5, "No Data", ha='center', va='center', fontsize=12)
                ax.set_title(f"{model} | {domain}")
                continue

            sns.barplot(
                data=sub_df,
                x='Error Condition',
                y='Score',
                hue='Metric',
                order=error_order,
                hue_order=metric_order,
                palette=palette,
                ax=ax,
                edgecolor="black",
                alpha=0.88
            )
            
            ax.set_title(f"Model: {model} | Domain: {domain}", fontsize=12, fontweight='bold', pad=10)
            ax.set_xlabel("Error Injection Condition", fontsize=10.5)
            ax.set_ylabel("Score (Pass wedge k)", fontsize=10.5)
            ax.set_ylim(0, 1.15)
            
            for p in ax.patches:
                height = p.get_height()
                if not math.isnan(height) and height > 0:
                    ax.annotate(
                        f'{height:.2}',
                        (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='bottom',
                        fontsize=9, fontweight='bold',
                        xytext=(0, 3), textcoords='offset points'
                    )
                    
            ax.legend(title="Metric", frameon=True, loc='upper right')

    plt.suptitle("tau2-bench Evaluation: pass^k", fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Bar chart successfully plotted and saved to: {os.path.abspath(output_path)}")
    plt.show()

if __name__ == "__main__":
    SIMULATION_DIR = "/workspace/rscore/tau2-bench/data/simulations"
    
    if os.path.exists(SIMULATION_DIR):
        results_df = calculate_metrics(SIMULATION_DIR)
        
        print("\n================ Metric calculation results summary ================")
        if not results_df.empty:
            print(results_df.to_string(index=False))
        else:
            print("No valid data extracted, data table is empty.")
        print("====================================================\n")
        
        plot_pass_comparison(results_df, output_path="results/tau2_pass_comparison.png")
    else:
        print(f"Path not found: {SIMULATION_DIR}, please check the path.")