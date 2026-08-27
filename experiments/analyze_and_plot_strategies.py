import os
import glob
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency

MAX_RECOVERY_TURNS = 3 

sns.set_theme(style="white", context="paper", font_scale=1.2)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Helvetica', 'Arial', 'DejaVu Sans']
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

STRATEGY_COLORS = {
    "1. Retry Same Tool": "#3498db",
    "2. Try Other Tool": "#2ecc71",
    "3. Human Transfer": "#e74c3c",
    "4. No Tool Called": "#95a5a6"
}

STANDARD_STRATEGIES = sorted(list(STRATEGY_COLORS.keys()))


def load_extracted_strategy_data():
    csv_files = glob.glob(os.path.join("results", "*", "batch_post_error_summary.csv"))
    json_files = glob.glob(os.path.join("results", "*", "batch_post_error_dialogues.json"))
    
    if json_files:
        latest_json = sorted(json_files)[-1]
        print(f"Reading latest detail JSON: {latest_json}")
        with open(latest_json, 'r', encoding='utf-8') as f:
            raw_json = json.load(f)
            
        turn_records = []
        for sim_key, sim_data in raw_json.items():
            for turn in sim_data.get('post_error_turns_detail', []):
                strat = str(turn['strategy']).strip()
                turn_records.append({
                    'dialogue_id': sim_data['global_dialogue_index'],
                    'simulation_id': sim_data['simulation_id'],
                    'condition_code': turn['condition_code'],
                    'model': turn['model'],
                    'error_type': turn['error_type'],
                    'domain': turn['domain'],
                    'relative_turn': turn['turn_id'] - sim_data['error_occurred_at_turn'] + 1,
                    'strategy': strat
                })
        return pd.DataFrame(turn_records)
        
    elif csv_files:
        latest_csv = sorted(csv_files)[-1]
        print(f"JSON not found, reading latest summary CSV: {latest_csv}")
        df_summary = pd.read_csv(latest_csv)
        turn_records = []
        for _, row in df_summary.iterrows():
            seq_str = str(row['post_error_strategies_sequence'])
            if seq_str and seq_str != 'None':
                strategies = seq_str.split('->')
                for rel_idx, strat in enumerate(strategies, start=1):
                    clean_strat = strat.strip()
                    turn_records.append({
                        'dialogue_id': row['dialogue_id'],
                        'condition_code': row['condition_code'],
                        'model': row['model'],
                        'error_type': row['error_type'],
                        'domain': row['domain'],
                        'relative_turn': rel_idx,
                        'strategy': clean_strat
                    })
        return pd.DataFrame(turn_records)
    else:
        raise FileNotFoundError("No extracted strategy data files found in results/ directory")


def plot_first_action_comparison(df, output_dir):
    df_turn1 = df[df['relative_turn'] == 1]
    
    plt.figure(figsize=(10, 6))
    
    ax = sns.countplot(
        data=df_turn1, 
        x="strategy", 
        hue="model", 
        order=STANDARD_STRATEGIES,
        palette={"GPT-4o": "#2b5c8f", "GPT-4o-mini": "#d95f02", "qwen-max": "#76c491"}
    )
    
    ax.set_xlabel("Immediate Strategy (Turn 1)", fontsize=12)
    ax.set_ylabel("Dialogue Count", fontsize=12)
    plt.xticks(rotation=15, ha='right')
    plt.title('Immediate First-Turn Action after System Perturbation', fontsize=14, pad=15, fontweight='bold')
    
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f'{int(height)}', (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='bottom', fontsize=10, xytext=(0, 3), textcoords='offset points')
                            
    sns.despine()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '1_first_turn_immediate_reaction.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_strategy_dynamics_stacked_bar(df, output_dir, max_turns=MAX_RECOVERY_TURNS):
    subset = df[df['relative_turn'] <= max_turns].copy()
    
    grid = pd.crosstab(
        index=[subset['model'], subset['relative_turn']], 
        columns=subset['strategy'], 
        normalize='index'
    ) 
    
    grid = grid.reindex(columns=STANDARD_STRATEGIES, fill_value=0.0)
    
    custom_index = []
    for model, turn in grid.index:
        custom_index.append(f"{model}\n(Turn {turn})")
    grid.index = custom_index
    
    grid = grid.iloc[::-1]
    
    plt.figure(figsize=(11, 7))
    colors = [STRATEGY_COLORS[c] for c in STANDARD_STRATEGIES]
    
    ax = grid.plot(kind='barh', stacked=True, color=colors, figsize=(11, 6.5), width=0.7)
    
    plt.title(f'Dynamic Strategy Across Recovery Window (Turns N=1 to {max_turns})', fontsize=14, pad=15, fontweight='bold')
    plt.xlabel('Proportion of Strategy Chosen', fontsize=12)
    plt.ylabel('Model & Recovery Turn (N)', fontsize=12)
    
    plt.legend(title='Recovery Strategy', bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True)
    
    for p in ax.patches:
        width, height = p.get_width(), p.get_height()
        if width > 0.05: 
            x, y = p.get_xy() 
            ax.text(x + width/2, y + height/2, f'{width:.2f}', 
                    ha='center', va='center', color='white', fontweight='bold', fontsize=10)
                    
    sns.despine(top=True, right=True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'2_strategy_dynamics_stacked_bar_top{max_turns}.png'), dpi=300, bbox_inches='tight')
    plt.close()


def perform_chi2_statistical_test(df, output_dir):
    df_turn1 = df[df['relative_turn'] == 1]
    
    contingency_table = pd.crosstab(df_turn1['model'], df_turn1['strategy'])
    
    contingency_table_full = contingency_table.reindex(columns=STANDARD_STRATEGIES, fill_value=0)
    
    contingency_table_stat = contingency_table_full.loc[:, (contingency_table_full != 0).any(axis=0)]
    contingency_table_stat = contingency_table_stat.loc[(contingency_table_stat != 0).any(axis=1)]
    
    try:
        chi2, p, dof, expected = chi2_contingency(contingency_table_stat)
        sig_text = f"p < 0.001 (Highly Significant)" if p < 0.001 else f"p = {p:.4f}"
    except ValueError:
        chi2, p, dof = 0.0, 1.0, 0
        sig_text = "N/A (Not enough data)"
    
    stat_summary = {
        "Chi2_Statistic": [chi2],
        "p_value": [p],
        "Degrees_of_Freedom": [dof],
        "Is_Statistically_Significant": [p < 0.05]
    }
    df_stat = pd.DataFrame(stat_summary)
    df_stat.to_csv(os.path.join(output_dir, '3_chi2_stat_results_turn1.csv'), index=False)
    
    plt.figure(figsize=(8, 4.5))
    sns.heatmap(contingency_table_full, annot=True, fmt="d", cmap="Oranges", cbar=False, linewidths=1)
    
    plt.title(f'Turn 1 Strategy Contingency Matrix (Raw Counts)\n(Chi-Square Test: $\chi^2$={chi2:.2f}, {sig_text})', fontsize=13, pad=12, fontweight='bold')
    plt.xlabel('Strategy Category', fontsize=11)
    plt.ylabel('LLM Model', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '3_contingency_chi2_test_turn1.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print("\n" + "="*50)
    print("Turn 1 Chi-Square Hypothesis Test Results")
    print("="*50)
    print(f"  - Chi2 statistic : {chi2:.4f}")
    print(f"  - p-value        : {p:.4e}")
    print(f"  - Conclusion     : {'Significant difference between GPT-4o and GPT-4o-mini in first-turn strategy choice' if p < 0.05 else 'No significant difference'}")
    print("="*50 + "\n")

if __name__ == "__main__":
    print(f"Parsing strategy data (statistical limit: first {MAX_RECOVERY_TURNS} turns after error)...")
    df_strategy = load_extracted_strategy_data()
    print(f"Data integrated successfully, total {len(df_strategy)} strategy turn records.")
    
    output_dir = os.path.join("results", "Strategy_Comparative_Analysis_Plots")
    os.makedirs(output_dir, exist_ok=True)
    
    print("Generating Figure 1: Immediate first-turn strategy comparison...")
    plot_first_action_comparison(df_strategy, output_dir)
    
    print("Generating Figure 2: Strategy evolution stacked bar chart...")
    plot_strategy_dynamics_stacked_bar(df_strategy, output_dir)
    
    print("Calculating chi-square test and plotting contingency matrix...")
    perform_chi2_statistical_test(df_strategy, output_dir)
    
    print("Bug fixes applied, new charts generated successfully.")