"""
Standalone plotting script: read existing data and generate four separate plots
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.font_manager as fm
# fm.fontManager.addfont()   # Font loading code here, if needed
# fm.fontManager.addfont()

FONT_SIMSUN = 'SimSun'
FONT_TIMES = 'Times New Roman'

TAU = 52

def set_academic_style():
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        'font.family': 'Times New Roman',
        'mathtext.fontset': 'stix',
        'axes.labelsize': 20,
        'xtick.labelsize': 20,
        'ytick.labelsize': 20,
        'legend.fontsize': 18,
        'figure.titlesize': 18,
        'figure.dpi': 600,
        'lines.linewidth': 2.0,
        'lines.markersize': 10,
        'axes.grid': True,
        'grid.linestyle': '--',
        'grid.alpha': 0.6
    })

def compute_mape(df):
    """Compute MAPE by segment"""
    def mape(actual, pred):
        return np.mean(np.abs((actual - pred) / actual)) * 100

    results = []

    # Overall
    mape_naive_all = mape(df['Latency'].values, df['T_pred_naive'].values)
    mape_seg_all = mape(df['Latency'].values, df['T_pred_seg'].values)

    results.append({
        'Region': 'Overall',
        'MAPE_Naive': mape_naive_all,
        'MAPE_Segmented': mape_seg_all,
        'Improvement': (mape_naive_all - mape_seg_all) / mape_naive_all * 100
    })

    # Before threshold
    df_low = df[df['Region'] == 'low']
    if len(df_low) > 0:
        mape_naive_low = mape(df_low['Latency'].values, df_low['T_pred_naive'].values)
        mape_seg_low = mape(df_low['Latency'].values, df_low['T_pred_seg'].values)
        results.append({
            'Region': 'B ≤ τ (Low)',
            'MAPE_Naive': mape_naive_low,
            'MAPE_Segmented': mape_seg_low,
            'Improvement': (mape_naive_low - mape_seg_low) / mape_naive_low * 100
        })

    # After threshold
    df_high = df[df['Region'] == 'high']
    if len(df_high) > 0:
        mape_naive_high = mape(df_high['Latency'].values, df_high['T_pred_naive'].values)
        mape_seg_high = mape(df_high['Latency'].values, df_high['T_pred_seg'].values)
        results.append({
            'Region': 'B > τ (High)',
            'MAPE_Naive': mape_naive_high,
            'MAPE_Segmented': mape_seg_high,
            'Improvement': (mape_naive_high - mape_seg_high) / mape_naive_high * 100
        })

    mape_df = pd.DataFrame(results)

    print("\n" + "="*60)
    print("MAPE Comparison:")
    print("="*60)
    print(mape_df.to_string(index=False))
    print("="*60)

    return mape_df

def plot_results(df_phase2):
    """Generate four separate plots"""
    set_academic_style()

    df_low = df_phase2[df_phase2['Region'] == 'low']
    df_high = df_phase2[df_phase2['Region'] == 'high']

    # Sample to reduce the number of points
    df_low_sample = df_low.sample(n=60, random_state=42) if len(df_low) > 60 else df_low
    df_high_sample = df_high.sample(n=60, random_state=42) if len(df_high) > 60 else df_high

    max_val_low = max(df_low['Latency'].max(),
                      df_low['T_pred_naive'].max(),
                      df_low['T_pred_seg'].max()) * 1.1

    max_val_high = max(df_high['Latency'].max(),
                       df_high['T_pred_naive'].max(),
                       df_high['T_pred_seg'].max()) * 1.1

    # Compute MAPEValue
    mape_df = compute_mape(df_phase2)
    mape_low_baseline = mape_df[mape_df['Region'] == 'B ≤ τ (Low)']['MAPE_Naive'].values[0]
    mape_low_seg = mape_df[mape_df['Region'] == 'B ≤ τ (Low)']['MAPE_Segmented'].values[0]
    mape_high_baseline = mape_df[mape_df['Region'] == 'B > τ (High)']['MAPE_Naive'].values[0]
    mape_high_seg = mape_df[mape_df['Region'] == 'B > τ (High)']['MAPE_Segmented'].values[0]

    # ==================== Figure 1: low-concurrency region - linear model ====================
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(df_low_sample['Latency'], df_low_sample['T_pred_naive'],
               c='#289c8e', s=60, alpha=0.7, edgecolors='black', linewidth=0.5)
    ax.plot([0, max_val_low], [0, max_val_low], 'k--', linewidth=1.5)
    ax.set_xlabel('Measured latency (ms)', fontfamily=FONT_SIMSUN, fontsize=18)
    ax.set_ylabel('Predicted latency (ms)', fontfamily=FONT_SIMSUN, fontsize=18)
    ax.set_xlim(0, max_val_low)
    ax.set_ylim(0, max_val_low)
    ax.set_aspect('equal')
    ax.text(0.05, 0.95, f'MAPE = {mape_low_baseline:.2f}%', transform=ax.transAxes,
            fontfamily=FONT_TIMES, fontsize=20, verticalalignment='top')
    plt.tight_layout()
    plt.savefig('lab5_low_baseline_A800_new.png', dpi=600, bbox_inches='tight')
    plt.savefig('lab5_low_baseline_A800_new.svg', bbox_inches='tight')
    print("Figure 1 saved: lab5_low_baseline_A800_new.png/svg")
    plt.close()

    # ==================== Figure 2: low-concurrency region - segmented model ====================
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(df_low_sample['Latency'], df_low_sample['T_pred_seg'],
               c='#289c8e', s=60, alpha=0.7, edgecolors='black', linewidth=0.5)
    ax.plot([0, max_val_low], [0, max_val_low], 'k--', linewidth=1.5)
    ax.set_xlabel('Measured latency (ms)', fontfamily=FONT_SIMSUN, fontsize=18)
    ax.set_ylabel('Predicted latency (ms)', fontfamily=FONT_SIMSUN, fontsize=18)
    ax.set_xlim(0, max_val_low)
    ax.set_ylim(0, max_val_low)
    ax.set_aspect('equal')
    ax.text(0.05, 0.95, f'MAPE = {mape_low_seg:.2f}%', transform=ax.transAxes,
            fontfamily=FONT_TIMES, fontsize=20, verticalalignment='top')
    plt.tight_layout()
    plt.savefig('lab5_low_segmented_A800_new.png', dpi=600, bbox_inches='tight')
    plt.savefig('lab5_low_segmented_A800_new.svg', bbox_inches='tight')
    print("Figure 2 saved: lab5_low_segmented_A800_new.png/svg")
    plt.close()

    # ==================== Figure 3: high-concurrency region - linear model ====================
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(df_high_sample['Latency'], df_high_sample['T_pred_naive'],
               c='#ea8279', s=60, alpha=0.7, edgecolors='black', linewidth=0.5)
    ax.plot([0, max_val_high], [0, max_val_high], 'k--', linewidth=1.5)
    ax.set_xlabel('Measured latency (ms)', fontfamily=FONT_SIMSUN, fontsize=18)
    ax.set_ylabel('Predicted latency (ms)', fontfamily=FONT_SIMSUN, fontsize=18)
    ax.set_xlim(0, max_val_high)
    ax.set_ylim(0, max_val_high)
    ax.set_aspect('equal')
    ax.text(0.05, 0.95, f'MAPE = {mape_high_baseline:.2f}%', transform=ax.transAxes,
            fontfamily=FONT_TIMES, fontsize=20, verticalalignment='top')
    plt.tight_layout()
    plt.savefig('lab5_high_baseline_A800_new.png', dpi=600, bbox_inches='tight')
    plt.savefig('lab5_high_baseline_A800_new.svg', bbox_inches='tight')
    print("Figure 3 saved: lab5_high_baseline_A800_new.png/svg")
    plt.close()

    # ==================== Figure 4: high-concurrency region - segmented model ====================
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(df_high_sample['Latency'], df_high_sample['T_pred_seg'],
               c='#ea8279', s=60, alpha=0.7, edgecolors='black', linewidth=0.5)
    ax.plot([0, max_val_high], [0, max_val_high], 'k--', linewidth=1.5)
    ax.set_xlabel('Measured latency (ms)', fontfamily=FONT_SIMSUN, fontsize=18)
    ax.set_ylabel('Predicted latency (ms)', fontfamily=FONT_SIMSUN, fontsize=18)
    ax.set_xlim(0, max_val_high)
    ax.set_ylim(0, max_val_high)
    ax.set_aspect('equal')
    ax.text(0.05, 0.95, f'MAPE = {mape_high_seg:.2f}%', transform=ax.transAxes,
            fontfamily=FONT_TIMES, fontsize=20, verticalalignment='top')
    plt.tight_layout()
    plt.savefig('lab5_high_segmented_A800_new.png', dpi=600, bbox_inches='tight')
    plt.savefig('lab5_high_segmented_A800_new.svg', bbox_inches='tight')
    print("Figure 4 saved: lab5_high_segmented_A800_new.png/svg")
    plt.close()

if __name__ == "__main__":
    # Read existing validation data
    df_phase2 = pd.read_csv("lab5_phase2_data.csv")
    print(f"Loaded {len(df_phase2)} samples from lab5_phase2_data.csv")

    # Plotting
    plot_results(df_phase2)

    print("\n" + "="*60)
    print("PLOTTING COMPLETE")
    print("="*60)
