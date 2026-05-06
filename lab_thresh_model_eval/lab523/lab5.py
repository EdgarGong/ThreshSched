import numpy as np
import torch
import flashinfer
from flashinfer.testing.utils import bench_gpu_time
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from scipy import optimize
import matplotlib.font_manager as fm
fm.fontManager.addfont('/home/zwx/fonts/simsun.ttc')
fm.fontManager.addfont('/home/zwx/fonts/times.ttf')

FONT_SIMSUN = 'SimSun'
FONT_TIMES = 'Times New Roman'

# --- 全局配置 ---
PAGE_BLOCK_SIZE = 16
NUM_KV_HEADS = 4
NUM_QO_HEADS = 32
HEAD_DIM = 128
DTYPE = torch.bfloat16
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

def run_decode_kernel(batch_size, seq_lens_tensor):
    seq_lens = seq_lens_tensor.to("cpu").int()
    seq_lens_blocks = torch.ceil(seq_lens / PAGE_BLOCK_SIZE).int()
    kv_indptr = torch.cat([torch.tensor([0]), torch.cumsum(seq_lens_blocks, 0)], dim=0).int()
    last_page_len = (seq_lens - (seq_lens_blocks - 1) * PAGE_BLOCK_SIZE).int()
    num_blocks = kv_indptr[-1].item()

    q = torch.rand(batch_size, NUM_QO_HEADS, HEAD_DIM, dtype=DTYPE, device="cuda:0")
    kv_data = torch.randn(
        num_blocks, 2, PAGE_BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, device="cuda:0"
    ).to(DTYPE)
    workspace_buffer = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda:0")

    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace_buffer, kv_layout="NHD", use_tensor_cores=True
    )
    wrapper.plan(
        kv_indptr.to(0), torch.arange(num_blocks).int().to(0), last_page_len.to(0),
        NUM_QO_HEADS, NUM_KV_HEADS, HEAD_DIM, PAGE_BLOCK_SIZE,
        data_type=DTYPE, q_data_type=DTYPE,
    )

    for _ in range(5): wrapper.run(q, kv_data)
    measurements = bench_gpu_time(lambda: wrapper.run(q, kv_data))
    return np.median(measurements)

def generate_seq_lens_from_IF(batch_size, total_tokens, IF):
    """
    给定 batch_size, total_tokens, IF 构造序列长度
    IF = (L_max / L_mean) - 1

    策略：1个长请求，其余为短请求
    这样可以在较大的IF范围内保持合理的序列长度
    """
    if IF == 0:
        # uniform 分布
        avg_len = total_tokens // batch_size
        seq_lens = torch.full((batch_size,), avg_len, dtype=torch.long)
        diff = total_tokens - seq_lens.sum().item()
        seq_lens[0] += diff
    else:
        L_mean = total_tokens / batch_size
        L_max = int(L_mean * (1 + IF))

        # 1个长请求，其余短请求
        n_max = 1
        n_short = batch_size - 1

        # 计算短请求长度，确保非负
        remaining = total_tokens - L_max
        if remaining < n_short:
            # 如果剩余tokens不够均分，减小L_max
            L_max = total_tokens - n_short
            remaining = n_short

        L_short = remaining // n_short
        L_short = max(1, L_short)

        seq_lens = torch.zeros(batch_size, dtype=torch.long)
        seq_lens[0] = L_max
        seq_lens[1:] = L_short

        # 处理余数
        diff = total_tokens - seq_lens.sum().item()
        if diff != 0:
            seq_lens[-1] += diff

        # 重新计算实际IF（因为可能有调整）
        # 这里不返回IF，只返回序列长度

    return seq_lens

# ==================== 阶段1：参数拟合 ====================

def run_phase1_fitting():
    """
    收集拟合数据，拟合参数 α, α_pre, α_post, β
    使用随机采样
    """
    np.random.seed(42)
    results = []

    # --- 低并发区（用于拟合 α_pre，包含不同IF）---
    # BS: 20~46, IF: 0~10
    N_SAMPLES_LOW = 120

    print("=== Phase 1: Low Concurrency (BS 20~46) ===")
    for i in range(N_SAMPLES_LOW):
        bs = np.random.randint(20, 47)  # 20~46
        total_tokens = np.random.randint(80_000, 250_000)  # 80k~250k
        target_IF = np.random.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 10])

        print(f"[{i+1}/{N_SAMPLES_LOW}] BS={bs}, Tokens={total_tokens//1000}k, IF={target_IF}...")
        seq_lens = generate_seq_lens_from_IF(bs, total_tokens, target_IF)
        latency = run_decode_kernel(bs, seq_lens)

        L_max = seq_lens.max().item()
        L_mean = seq_lens.float().mean().item()
        actual_IF = (L_max / L_mean) - 1

        results.append({
            'Phase': 1,
            'Batch_Size': bs,
            'Total_Tokens': total_tokens,
            'L_sum': total_tokens,
            'L_max': L_max,
            'L_mean': L_mean,
            'IF': actual_IF,
            'Region': 'low',
            'Latency': latency
        })

    # --- 高并发区 uniform（用于拟合 α_post）---
    # BS: 56~80
    N_SAMPLES_HIGH_UNIFORM = 60

    print("\n=== Phase 1: High Concurrency Uniform (BS 56~80) ===")
    for i in range(N_SAMPLES_HIGH_UNIFORM):
        bs = np.random.randint(56, 81)  # 56~80
        total_tokens = np.random.randint(100_000, 260_000)

        print(f"[{i+1}/{N_SAMPLES_HIGH_UNIFORM}] BS={bs}, Tokens={total_tokens//1000}k...")
        seq_lens = generate_seq_lens_from_IF(bs, total_tokens, IF=0)
        latency = run_decode_kernel(bs, seq_lens)

        L_max = seq_lens.max().item()
        L_mean = seq_lens.float().mean().item()
        actual_IF = (L_max / L_mean) - 1

        results.append({
            'Phase': 1,
            'Batch_Size': bs,
            'Total_Tokens': total_tokens,
            'L_sum': total_tokens,
            'L_max': L_max,
            'L_mean': L_mean,
            'IF': actual_IF,
            'Region': 'high',
            'Latency': latency
        })

    # --- 高并发区 skewed（用于拟合 β）---
    N_SAMPLES_HIGH_SKEWED = 120

    print("\n=== Phase 1: High Concurrency Skewed (BS 56~80) ===")
    for i in range(N_SAMPLES_HIGH_SKEWED):
        bs = np.random.randint(56, 81)
        total_tokens = np.random.randint(120_000, 260_000)
        target_IF = np.random.choice([2, 3, 4, 5, 6, 7, 8, 10, 12])

        print(f"[{i+1}/{N_SAMPLES_HIGH_SKEWED}] BS={bs}, Tokens={total_tokens//1000}k, IF={target_IF}...")
        seq_lens = generate_seq_lens_from_IF(bs, total_tokens, target_IF)
        latency = run_decode_kernel(bs, seq_lens)

        L_max = seq_lens.max().item()
        L_mean = seq_lens.float().mean().item()
        actual_IF = (L_max / L_mean) - 1

        results.append({
            'Phase': 1,
            'Batch_Size': bs,
            'Total_Tokens': total_tokens,
            'L_sum': total_tokens,
            'L_max': L_max,
            'L_mean': L_mean,
            'IF': actual_IF,
            'Region': 'high',
            'Latency': latency
        })

    df = pd.DataFrame(results)
    df.to_csv("lab5_phase1_data.csv", index=False)
    print(f"\nPhase 1 data saved: {len(df)} samples")
    return df

def fit_parameters(df):
    """
    拟合参数：
    - α: baseline模型，用全部数据
    - α_pre: 低并发区
    - α_post: 高并发区 uniform
    - β: 高并发区 skewed
    """
    # --- α: baseline（全部数据）---
    L_sum = df['L_sum'].values.astype(float)
    T = df['Latency'].values
    alpha = np.sum(T * L_sum) / np.sum(L_sum ** 2)

    # --- α_pre: 低并发区 ---
    df_low = df[df['Region'] == 'low']
    L_sum_low = df_low['L_sum'].values.astype(float)
    T_low = df_low['Latency'].values
    alpha_pre = np.sum(T_low * L_sum_low) / np.sum(L_sum_low ** 2)

    # --- α_post: 高并发区 uniform ---
    df_high_uniform = df[(df['Region'] == 'high') & (df['IF'] == 0)]
    L_sum_high_u = df_high_uniform['L_sum'].values.astype(float)
    T_high_u = df_high_uniform['Latency'].values
    alpha_post = np.sum(T_high_u * L_sum_high_u) / np.sum(L_sum_high_u ** 2)

    # --- β: 高并发区 skewed ---
    df_high_skewed = df[(df['Region'] == 'high') & (df['IF'] > 0)]
    IF_skewed = df_high_skewed['IF'].values
    T_skewed = df_high_skewed['Latency'].values
    L_sum_skewed = df_high_skewed['L_sum'].values.astype(float)

    # T = α_post × L_sum × (1 + β × IF)
    # => y = T / (α_post × L_sum) - 1 = β × IF
    y = T_skewed / (alpha_post * L_sum_skewed) - 1
    beta = np.sum(y * IF_skewed) / np.sum(IF_skewed ** 2)

    params = {
        'alpha': alpha,
        'alpha_pre': alpha_pre,
        'alpha_post': alpha_post,
        'beta': beta,
        'tau': TAU
    }

    print("\n" + "="*50)
    print("Fitted Parameters:")
    print("="*50)
    print(f"α (baseline):     {alpha:.10f}")
    print(f"α_pre:            {alpha_pre:.10f}")
    print(f"α_post:           {alpha_post:.10f}")
    print(f"β:                {beta:.6f}")
    print(f"τ (threshold):    {TAU}")
    print("="*50)

    return params

# ==================== 阶段2：验证 ====================

def run_phase2_validation(params):
    """
    分开测试低并发区和高并发区
    """
    np.random.seed(123)
    results = []

    # ==================== 低并发区验证 ====================
    # 测试 baseline vs 分段模型前半段 (α_pre × L_sum)
    N_SAMPLES_LOW = 150

    print("\n=== Phase 2: Low Concurrency Validation (BS 20~46) ===")
    print("测试: Baseline (α×L_sum) vs 分段模型前半段 (α_pre×L_sum)")
    for i in range(N_SAMPLES_LOW):
        bs = np.random.randint(20, 47)
        total_tokens = np.random.randint(80_000, 260_000)
        target_IF = np.random.choice([0, 1, 2, 3, 4, 5, 6, 8, 10, 12])

        print(f"[{i+1}/{N_SAMPLES_LOW}] BS={bs}, Tokens={total_tokens//1000}k, IF={target_IF}...")

        seq_lens = generate_seq_lens_from_IF(bs, total_tokens, target_IF)
        latency = run_decode_kernel(bs, seq_lens)

        L_max = seq_lens.max().item()
        L_mean = seq_lens.float().mean().item()
        actual_IF = (L_max / L_mean) - 1

        L_sum = float(total_tokens)
        T_pred_naive = params['alpha'] * L_sum
        T_pred_seg = params['alpha_pre'] * L_sum  # 分段模型前半段

        results.append({
            'Batch_Size': bs,
            'Total_Tokens': total_tokens,
            'L_sum': L_sum,
            'L_max': L_max,
            'L_mean': L_mean,
            'IF': actual_IF,
            'Region': 'low',
            'Latency': latency,
            'T_pred_naive': T_pred_naive,
            'T_pred_seg': T_pred_seg
        })

    # ==================== 高并发区验证 ====================
    # 测试 baseline vs 分段模型后半段 (α_post × L_sum × (1 + β × IF))
    N_SAMPLES_HIGH = 150

    print("\n=== Phase 2: High Concurrency Validation (BS 56~80) ===")
    print("测试: Baseline (α×L_sum) vs 分段模型后半段 (α_post×L_sum×(1+β×IF))")
    for i in range(N_SAMPLES_HIGH):
        bs = np.random.randint(56, 81)
        total_tokens = np.random.randint(100_000, 260_000)
        target_IF = np.random.choice([0, 1, 2, 3, 4, 5, 6, 8, 10, 12])

        print(f"[{i+1}/{N_SAMPLES_HIGH}] BS={bs}, Tokens={total_tokens//1000}k, IF={target_IF}...")

        seq_lens = generate_seq_lens_from_IF(bs, total_tokens, target_IF)
        latency = run_decode_kernel(bs, seq_lens)

        L_max = seq_lens.max().item()
        L_mean = seq_lens.float().mean().item()
        actual_IF = (L_max / L_mean) - 1

        L_sum = float(total_tokens)
        T_pred_naive = params['alpha'] * L_sum
        T_pred_seg = params['alpha_post'] * L_sum * (1 + params['beta'] * actual_IF)  # 分段模型后半段

        results.append({
            'Batch_Size': bs,
            'Total_Tokens': total_tokens,
            'L_sum': L_sum,
            'L_max': L_max,
            'L_mean': L_mean,
            'IF': actual_IF,
            'Region': 'high',
            'Latency': latency,
            'T_pred_naive': T_pred_naive,
            'T_pred_seg': T_pred_seg
        })

    df = pd.DataFrame(results)
    df.to_csv("lab5_phase2_data.csv", index=False)
    print(f"\nPhase 2 data saved: {len(df)} samples")
    return df

def compute_mape(df):
    """
    分段计算 MAPE
    """
    def mape(actual, pred):
        return np.mean(np.abs((actual - pred) / actual)) * 100

    results = []

    # 整体
    mape_naive_all = mape(df['Latency'].values, df['T_pred_naive'].values)
    mape_seg_all = mape(df['Latency'].values, df['T_pred_seg'].values)

    results.append({
        'Region': 'Overall',
        'MAPE_Naive': mape_naive_all,
        'MAPE_Segmented': mape_seg_all,
        'Improvement': (mape_naive_all - mape_seg_all) / mape_naive_all * 100
    })

    # 阈值前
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

    # 阈值后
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

    mape_df.to_csv("lab5_mape_results.csv", index=False)
    return mape_df

# ==================== 绘图 ====================

def plot_results(df_phase2, params, mape_df):
    """生成4个独立的图：低并发区-线性模型、低并发区-分段模型、高并发区-线性模型、高并发区-分段模型"""
    set_academic_style()

    df_low = df_phase2[df_phase2['Region'] == 'low']
    df_high = df_phase2[df_phase2['Region'] == 'high']

    # 采样，减少点的数量
    df_low_sample = df_low.sample(n=60, random_state=42) if len(df_low) > 60 else df_low
    df_high_sample = df_high.sample(n=60, random_state=42) if len(df_high) > 60 else df_high

    max_val_low = max(df_low['Latency'].max(),
                      df_low['T_pred_naive'].max(),
                      df_low['T_pred_seg'].max()) * 1.1

    max_val_high = max(df_high['Latency'].max(),
                       df_high['T_pred_naive'].max(),
                       df_high['T_pred_seg'].max()) * 1.1

    # 获取MAPE值
    mape_low_baseline = mape_df[mape_df['Region'] == 'B ≤ τ (Low)']['MAPE_Naive'].values[0]
    mape_low_seg = mape_df[mape_df['Region'] == 'B ≤ τ (Low)']['MAPE_Segmented'].values[0]
    mape_high_baseline = mape_df[mape_df['Region'] == 'B > τ (High)']['MAPE_Naive'].values[0]
    mape_high_seg = mape_df[mape_df['Region'] == 'B > τ (High)']['MAPE_Segmented'].values[0]

    # ==================== 图1: 低并发区 - 线性模型 ====================
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(df_low_sample['Latency'], df_low_sample['T_pred_naive'],
               c='#289c8e', s=60, alpha=0.7, edgecolors='black', linewidth=0.5)
    ax.plot([0, max_val_low], [0, max_val_low], 'k--', linewidth=1.5)
    ax.set_xlabel('实测耗时 (ms)', fontfamily=FONT_SIMSUN, fontsize=18)
    ax.set_ylabel('预测耗时 (ms)', fontfamily=FONT_SIMSUN, fontsize=18)
    ax.set_xlim(0, max_val_low)
    ax.set_ylim(0, max_val_low)
    ax.set_aspect('equal')
    ax.text(0.05, 0.95, '线性负载模型', transform=ax.transAxes,
            fontfamily=FONT_SIMSUN, fontsize=20, verticalalignment='top')
    ax.text(0.05, 0.87, f'MAPE = {mape_low_baseline:.2f}%', transform=ax.transAxes,
            fontfamily=FONT_TIMES, fontsize=20, verticalalignment='top')
    plt.tight_layout()
    plt.savefig('lab5_low_baseline_A800.png', dpi=600, bbox_inches='tight')
    plt.savefig('lab5_low_baseline_A800.svg', bbox_inches='tight')
    print("图1 saved: lab5_low_baseline_A800.png/svg")
    plt.close()

    # ==================== 图2: 低并发区 - 分段模型 ====================
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(df_low_sample['Latency'], df_low_sample['T_pred_seg'],
               c='#289c8e', s=60, alpha=0.7, edgecolors='black', linewidth=0.5)
    ax.plot([0, max_val_low], [0, max_val_low], 'k--', linewidth=1.5)
    ax.set_xlabel('实测耗时 (ms)', fontfamily=FONT_SIMSUN, fontsize=18)
    ax.set_ylabel('预测耗时 (ms)', fontfamily=FONT_SIMSUN, fontsize=18)
    ax.set_xlim(0, max_val_low)
    ax.set_ylim(0, max_val_low)
    ax.set_aspect('equal')
    ax.text(0.05, 0.95, '分段负载模型', transform=ax.transAxes,
            fontfamily=FONT_SIMSUN, fontsize=20, verticalalignment='top')
    ax.text(0.05, 0.87, f'MAPE = {mape_low_seg:.2f}%', transform=ax.transAxes,
            fontfamily=FONT_TIMES, fontsize=20, verticalalignment='top')
    plt.tight_layout()
    plt.savefig('lab5_low_segmented_A800.png', dpi=600, bbox_inches='tight')
    plt.savefig('lab5_low_segmented_A800.svg', bbox_inches='tight')
    print("图2 saved: lab5_low_segmented_A800.png/svg")
    plt.close()

    # ==================== 图3: 高并发区 - 线性模型 ====================
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(df_high_sample['Latency'], df_high_sample['T_pred_naive'],
               c='#ea8279', s=60, alpha=0.7, edgecolors='black', linewidth=0.5)
    ax.plot([0, max_val_high], [0, max_val_high], 'k--', linewidth=1.5)
    ax.set_xlabel('实测耗时 (ms)', fontfamily=FONT_SIMSUN, fontsize=18)
    ax.set_ylabel('预测耗时 (ms)', fontfamily=FONT_SIMSUN, fontsize=18)
    ax.set_xlim(0, max_val_high)
    ax.set_ylim(0, max_val_high)
    ax.set_aspect('equal')
    ax.text(0.05, 0.95, '线性负载模型', transform=ax.transAxes,
            fontfamily=FONT_SIMSUN, fontsize=20, verticalalignment='top')
    ax.text(0.05, 0.87, f'MAPE = {mape_high_baseline:.2f}%', transform=ax.transAxes,
            fontfamily=FONT_TIMES, fontsize=20, verticalalignment='top')
    plt.tight_layout()
    plt.savefig('lab5_high_baseline_A800.png', dpi=600, bbox_inches='tight')
    plt.savefig('lab5_high_baseline_A800.svg', bbox_inches='tight')
    print("图3 saved: lab5_high_baseline_A800.png/svg")
    plt.close()

    # ==================== 图4: 高并发区 - 分段模型 ====================
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(df_high_sample['Latency'], df_high_sample['T_pred_seg'],
               c='#ea8279', s=60, alpha=0.7, edgecolors='black', linewidth=0.5)
    ax.plot([0, max_val_high], [0, max_val_high], 'k--', linewidth=1.5)
    ax.set_xlabel('实测耗时 (ms)', fontfamily=FONT_SIMSUN, fontsize=18)
    ax.set_ylabel('预测耗时 (ms)', fontfamily=FONT_SIMSUN, fontsize=18)
    ax.set_xlim(0, max_val_high)
    ax.set_ylim(0, max_val_high)
    ax.set_aspect('equal')
    ax.text(0.05, 0.95, '分段负载模型', transform=ax.transAxes,
            fontfamily=FONT_SIMSUN, fontsize=20, verticalalignment='top')
    ax.text(0.05, 0.87, f'MAPE = {mape_high_seg:.2f}%', transform=ax.transAxes,
            fontfamily=FONT_TIMES, fontsize=20, verticalalignment='top')
    plt.tight_layout()
    plt.savefig('lab5_high_segmented_A800.png', dpi=600, bbox_inches='tight')
    plt.savefig('lab5_high_segmented_A800.svg', bbox_inches='tight')
    print("图4 saved: lab5_high_segmented_A800.png/svg")
    plt.close()

if __name__ == "__main__":
    # 阶段1：拟合参数
    print("="*60)
    print("PHASE 1: Parameter Fitting")
    print("="*60)
    df_phase1 = run_phase1_fitting()
    params = fit_parameters(df_phase1)

    # 阶段2：验证
    print("\n" + "="*60)
    print("PHASE 2: Validation")
    print("="*60)
    df_phase2 = run_phase2_validation(params)

    # 计算MAPE
    mape_df = compute_mape(df_phase2)

    # 绘图
    plot_results(df_phase2, params, mape_df)

    print("\n" + "="*60)
    print("EXPERIMENT COMPLETE")
    print("="*60)
