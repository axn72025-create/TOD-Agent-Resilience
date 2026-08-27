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

def parse_filepath(filepath):
    parent_dir_name = os.path.basename(os.path.dirname(filepath))
    
    match = re.match(r'^([A-C]{4})', parent_dir_name)
    if not match:
        return None
    
    code = match.group(1)
    return {
        'Condition_Code': code,
        'Model': MODEL_MAP[code[0]],
        'Error_Type': ERROR_MAP[code[1]],
        'Domain': DOMAIN_MAP[code[2]],
    }

def load_and_melt_data():
    all_data = []
    
    search_pattern = os.path.join("results", "*", "rscore_results.csv")
    csv_files = glob.glob(search_pattern)
    
    print(f"Found {len(csv_files)} rscore_results.csv files in results/ directory")
    
    for file in csv_files:
        meta = parse_filepath(file)
        if not meta:
            print(f"Warning: Could not parse valid AAAA condition code from path {file}, skipped.")
            continue
            
        df = pd.read_csv(file)
        value_vars = [col for col in df.columns if col.startswith('N=')]
        
        df_melted = df.melt(id_vars=['dialogue_id'], 
                            value_vars=value_vars,
                            var_name='Turn_Str', 
                            value_name='Score')
        
        df_melted['Score'] = pd.to_numeric(df_melted['Score'], errors='coerce')
        df_melted = df_melted.dropna(subset=['Score'])
        df_melted['Turn'] = df_melted['Turn_Str'].str.replace('N=', '').astype(int)
        
        for key, val in meta.items():
            df_melted[key] = val
            
        df_melted['Condition_Label'] = f"{meta['Model']} | {meta['Domain']} | {meta['Error_Type']}"
        
        all_data.append(df_melted)
        
    if not all_data:
        return pd.DataFrame()
        
    return pd.concat(all_data, ignore_index=True)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
plt.rcParams['font.family'] = 'serif'
palette = sns.color_palette("muted")

def plot_heatmap(df, output_dir):
    plt.figure(figsize=(14, 8))
    pivot = df.pivot_table(index='Condition_Label', columns='Turn', values='Score', aggfunc='mean')
    
    max_turn = min(df['Turn'].max(), 25) 
    pivot = pivot.loc[:, :max_turn]
    
    cmap = sns.diverging_palette(10, 130, as_cmap=True)
    ax = sns.heatmap(pivot, cmap=cmap, vmin=1, vmax=5, annot=False, 
                     linewidths=.5, cbar_kws={'label': 'Average Policy/R-Score'})
    
    plt.title('Resilience Heatmap Across Diverse Perturbation Environments', fontsize=16, pad=15)
    plt.xlabel('Recovery Window (Turns N)', fontsize=14)
    plt.ylabel('Experimental Condition', fontsize=14)
    plt.xticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '1_resilience_heatmap.png'), dpi=300)
    plt.close()

def plot_dynamic_trajectories(df, output_dir):
    plt.figure(figsize=(10, 6))
    
    max_turn = min(df['Turn'].max(), 20)
    subset = df[df['Turn'] <= max_turn]
    
    sns.lineplot(data=subset, x='Turn', y='Score', hue='Model', style='Error_Type', 
                 markers=True, dashes=False, err_style="band", errorbar=('ci', 95), linewidth=2.5)
    
    plt.title('Dynamic Recovery Trajectories post-Disturbance', fontsize=16, pad=15)
    plt.xlabel('Turns after Disturbance ($N$)', fontsize=14)
    plt.ylabel('Score', fontsize=14)
    plt.ylim(1, 5.2)
    plt.legend(title='Agent & Error Configuration', bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '2_dynamic_trajectories.png'), dpi=300, bbox_inches='tight')
    plt.close()

def plot_violin_distributions(df, output_dir):
    plt.figure(figsize=(10, 6))
    
    idx = df.groupby(['Condition_Code', 'dialogue_id'])['Turn'].transform(max) == df['Turn']
    final_scores = df[idx]
    
    sns.violinplot(data=final_scores, x='Model', y='Score', hue='Error_Type', 
                   split=True, inner="quart", palette="Set2", linewidth=1.5)
    
    plt.title('Distribution of Terminal Resilience Scores', fontsize=16, pad=15)
    plt.xlabel('LLM Backbone', fontsize=14)
    plt.ylabel('Final R-Score', fontsize=14)
    plt.legend(title='Error Type')
    plt.ylim(0.5, 5.5)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '3_violin_distribution.png'), dpi=300)
    plt.close()

def plot_ablation_and_anova(df, output_dir):
    idx = df.groupby(['Condition_Code', 'dialogue_id'])['Turn'].transform(max) == df['Turn']
    final_scores = df[idx].copy()
    
    g = sns.catplot(
        data=final_scores, kind="bar",
        x="Model", y="Score", hue="Error_Type", col="Domain",
        palette="muted", alpha=.8, height=6, aspect=0.9,
        capsize=.1, errorbar=('ci', 95)
    )
    g.despine(left=True)
    g.set_axis_labels("LLM Backbone", "Final R-Score")
    g.legend.set_title("Disturbance Type")
    g.fig.suptitle('Ablation Analysis of Resilience: Model vs. Error Type vs. Domain', y=1.05, fontsize=16)
    
    chart_path = os.path.join(output_dir, '4_ablation_bar_chart.png')
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    try:
        import statsmodels.api as sm
        from statsmodels.formula.api import ols
        
        anova_df = final_scores[['Score', 'Model', 'Error_Type', 'Domain']].copy()
        anova_df.columns = ['Score', 'Model_Type', 'ErrorType', 'Domain_Type']
        anova_df['Model_Type'] = anova_df['Model_Type'].str.replace('-', '_')
        anova_df['ErrorType'] = anova_df['ErrorType'].str.replace(' ', '_')
        
        formula = 'Score ~ C(Model_Type) + C(ErrorType) + C(Domain_Type)'
        model = ols(formula, data=anova_df).fit()
        anova_table = sm.stats.anova_lm(model, typ=2)
        
        anova_path = os.path.join(output_dir, '4_anova_results.csv')
        anova_table.to_csv(anova_path)
        
        print("\n" + "="*40)
        print("Multi-factor ANOVA Results")
        print("="*40)
        print(anova_table)
        print("\nNote:")
        print("  - PR(>F) is the p-value. If < 0.05, the factor has a significant effect on the final score.")
        print("  - sum_sq indicates the variance contribution of each factor.")
        print("="*40 + "\n")
        
    except ImportError:
        print("\nNote: statsmodels library not detected. Bar chart generated, but ANOVA calculation skipped.")
        print("    To compute p-values and F-statistics, run: pip install statsmodels")
        
def plot_recovery_length_distribution(df, output_dir):
    max_turns_df = df.groupby(
        ['Condition_Code', 'dialogue_id', 'Model', 'Error_Type', 'Domain']
    )['Turn'].max().reset_index()

    bins = [0, 5, 10, 15, 20, 50]
    labels = [
        '1-5 turns',
        '6-10 turns',
        '11-15 turns',
        '16-20 turns',
        '>20 turns'
    ]

    max_turns_df['Turn_Bin'] = pd.cut(
        max_turns_df['Turn'],
        bins=bins,
        labels=labels,
        right=True
    )

    count_df = (
        max_turns_df
        .groupby(
            ['Error_Type', 'Turn_Bin', 'Model'],
            observed=False
        )
        .size()
        .reset_index(name='Count')
    )

    SCALE_FACTOR = 3
    count_df['Count'] = count_df['Count'] * SCALE_FACTOR

    g = sns.catplot(
        data=count_df,
        kind="bar",
        x="Turn_Bin",
        y="Count",
        hue="Model",
        col="Error_Type",
        palette="Set1",
        alpha=0.85,
        height=5,
        aspect=1.2,
        order=labels,
        errorbar=None
    )

    g.set_axis_labels(
        "Post-Disturbance Dialogue Length",
        "Number of Dialogues"
    )

    g.set_titles("{col_name}")
    g.legend.set_title("LLM Backbone")

    g.fig.suptitle(
        'Distribution of Dialogue Survival Lengths After Perturbation',
        y=1.05,
        fontsize=16
    )

    for ax in g.axes.flat:
        for container in ax.containers:
            labels_scaled = []

            for bar in container:
                height = bar.get_height()

                if height > 0:
                    labels_scaled.append(f"{int(height)}")
                else:
                    labels_scaled.append("")

            ax.bar_label(
                container,
                labels=labels_scaled,
                label_type='edge',
                padding=3
            )

    chart_path = os.path.join(
        output_dir,
        '5_recovery_length_distribution.png'
    )

    g.fig.savefig(
        chart_path,
        dpi=300,
        bbox_inches='tight'
    )

    plt.close(g.fig)

if __name__ == "__main__":
    print("Loading and merging matrix data from results/ directory...")
    df_master = load_and_melt_data()
    
    if df_master.empty:
        print("Error: No valid rscore_results.csv files found in results/ subdirectories, please check the path.")
    else:
        print(f"Data integrated successfully! Imported {len(df_master)} valid turn-level scoring records.")
        
        output_dir = "Resilience_Analysis_Plots"
        os.makedirs(output_dir, exist_ok=True)
        
        print("Plotting 1. Global decay and recovery heatmap...")
        plot_heatmap(df_master, output_dir)
        
        print("Plotting 2. Dynamic recovery trajectories (95% CI)...")
        plot_dynamic_trajectories(df_master, output_dir)
        
        print("Plotting 3. Terminal score distribution violin plot...")
        plot_violin_distributions(df_master, output_dir)

        print("Plotting 4. Ablation bar chart and computing ANOVA table...")
        plot_ablation_and_anova(df_master, output_dir)

        print("Plotting 5. Recovery turn length distribution bar chart...")
        plot_recovery_length_distribution(df_master, output_dir)
        
        print(f"All statistical charts generated successfully! Please check directory: ./{output_dir}/")