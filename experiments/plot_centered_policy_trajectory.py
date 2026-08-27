import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os
import re

MODEL_MAP = {'A': 'GPT-4o-mini', 'B': 'GPT-4o', 'C': 'Qwen-max'}
ERROR_MAP = {'A': '500 System Error', 'B': 'Domain Error'}
DOMAIN_MAP = {'A': 'Airline', 'B': 'Retail'}

def parse_condition_from_dirname(dirname):
    match = re.match(r'^([A-C]{4})', dirname)
    if not match:
        return None
    
    code = match.group(1)
    return {
        'Condition_Code': code,
        'Model': MODEL_MAP[code[0]],
        'Error_Type': ERROR_MAP[code[1]],
        'Domain': DOMAIN_MAP[code[2]],
    }

def load_and_align_data():
    all_records = []
    
    pre_error_files = glob.glob(os.path.join("results", "*_pre_error_policy_*", "policy_score_results.csv"))
    post_error_files = glob.glob(os.path.join("results", "*_rscore_results_*", "policy_score_results.csv"))
    
    print(f"Found {len(pre_error_files)} pre-error data files.")
    print(f"Found {len(post_error_files)} post-error data files.")
    
    for file in pre_error_files:
        parent_dir = os.path.basename(os.path.dirname(file))
        meta = parse_condition_from_dirname(parent_dir)
        if not meta: continue
            
        df = pd.read_csv(file)
        val_vars = [c for c in df.columns if c.startswith('N=')]
        df_melt = df.melt(id_vars=['dialogue_id'], value_vars=val_vars, var_name='N_str', value_name='Score')
        
        df_melt['Score'] = pd.to_numeric(df_melt['Score'], errors='coerce')
        df_melt = df_melt.dropna(subset=['Score'])
        df_melt['N_int'] = df_melt['N_str'].str.replace('N=', '').astype(int)
        df_melt = df_melt.sort_values(['dialogue_id', 'N_int'])
        
        for did, group in df_melt.groupby('dialogue_id'):
            L = len(group)
            x_vals = range(-L, 0)
            for (_, row), x in zip(group.iterrows(), x_vals):
                rec = meta.copy()
                rec.update({'dialogue_id': did, 'Relative_Turn': x, 'Score': row['Score'], 'Phase': 'Pre-Error'})
                all_records.append(rec)
                
    for file in post_error_files:
        parent_dir = os.path.basename(os.path.dirname(file))
        meta = parse_condition_from_dirname(parent_dir)
        if not meta: continue
            
        df = pd.read_csv(file)
        val_vars = [c for c in df.columns if c.startswith('N=')]
        df_melt = df.melt(id_vars=['dialogue_id'], value_vars=val_vars, var_name='N_str', value_name='Score')
        
        df_melt['Score'] = pd.to_numeric(df_melt['Score'], errors='coerce')
        df_melt = df_melt.dropna(subset=['Score'])
        df_melt['N_int'] = df_melt['N_str'].str.replace('N=', '').astype(int)
        df_melt = df_melt.sort_values(['dialogue_id', 'N_int'])
        
        for did, group in df_melt.groupby('dialogue_id'):
            x_vals = range(0, len(group))
            for (_, row), x in zip(group.iterrows(), x_vals):
                rec = meta.copy()
                rec.update({'dialogue_id': did, 'Relative_Turn': x, 'Score': row['Score'], 'Phase': 'Post-Error'})
                all_records.append(rec)
                
    if not all_records:
        return pd.DataFrame()
        
    return pd.DataFrame(all_records)

def plot_centered_recovery_trajectories(df, output_dir):
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.3)
    plt.rcParams['font.family'] = 'serif'
    
    plt.figure(figsize=(12, 7))
    
    plot_df = df[(df['Relative_Turn'] >= -10) & (df['Relative_Turn'] <= 20)]
    
    ax = sns.lineplot(
        data=plot_df, 
        x='Relative_Turn', 
        y='Score', 
        hue='Model', 
        style='Error_Type',
        markers=False,
        dashes=True, 
        err_style="band", 
        errorbar=('ci', 95), 
        linewidth=2.5,
        palette="Set1"
    )
    
    plt.axvline(x=0, color='black', linestyle='--', linewidth=2, zorder=1)
    
    plt.text(0.5, 1.2, "Error Injection ($x=0$)", color='black', fontsize=12, fontweight='bold', ha='left')
    
    plt.title('Dynamic Impact of Disruption on Turn-Level Policy Scores', fontsize=18, pad=20, fontweight='bold')
    plt.xlabel('Relative Turn ($x=0$ is Disturbance Injection)', fontsize=15, labelpad=10)
    plt.ylabel('Policy Compliance Score ($P$)', fontsize=15, labelpad=10)
    
    plt.xlim(-10, 20)
    plt.ylim(1.0, 5.2)
    
    ax.set_xticks(np.arange(-10, 21, 5))
    
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True, shadow=True, title="Experimental Condition")
    
    plt.tight_layout()
    chart_path = os.path.join(output_dir, 'centered_policy_trajectories.png')
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Centered dynamic recovery trajectory chart generated, saved to: {chart_path}")

if __name__ == "__main__":
    print("Parsing and aligning pre/post-error policy data...")
    master_df = load_and_align_data()
    
    if master_df.empty:
        print("Error: No valid data files found in results directory, please ensure execution directory is in TD-Eval.")
    else:
        print(f"Successfully built integrated data matrix, total {len(master_df)} turn records.")
        
        output_dir = "Resilience_Analysis_Plots"
        os.makedirs(output_dir, exist_ok=True)
        
        plot_centered_recovery_trajectories(master_df, output_dir)