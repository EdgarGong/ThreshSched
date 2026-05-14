import numpy as np
import torch
import flashinfer
from flashinfer.testing.utils import bench_gpu_time
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import matplotlib.font_manager as fm
import os


def _load_font(font_paths, fallback_name):
    for font_path in font_paths:
        if not os.path.isfile(font_path) or not os.access(font_path, os.R_OK):
            continue
        try:
            fm.fontManager.addfont(font_path)
            return fm.FontProperties(fname=font_path).get_name()
        except (OSError, RuntimeError):
            continue
    return fallback_name


# 字体常量
FONT_SIMSUN = _load_font(
    [
        "/home/gpy/Huawei/Huawei-KVcache/ppt/wqy-microhei-lite.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/home/zwx/fonts/simsun.ttc",
    ],
    "DejaVu Sans",
)
FONT_TIMES = _load_font(
    [
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
        "/home/zwx/fonts/times.ttf",
    ],
    "Times New Roman",
)


# --- 全局配置 ---
PAGE_BLOCK_SIZE = 16
NUM_KV_HEADS = 4
NUM_QO_HEADS = 32
HEAD_DIM = 128
DTYPE = torch.bfloat16

def set_academic_style():
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        'font.family': [FONT_TIMES, FONT_SIMSUN, 'DejaVu Sans'],
        'mathtext.fontset': 'stix',
        'axes.labelsize': 20,
        'xtick.labelsize': 20,
        'ytick.labelsize': 20,
        'legend.fontsize': 20,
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

    for _ in range(5): wrapper.run(q, kv_data) # Warmup
    measurements = bench_gpu_time(lambda: wrapper.run(q, kv_data))
    return np.median(measurements)

def generate_random_seq_lens(batch_size, L_mean, L_max, seed=None):
    """
    生成随机分布的序列长度，满足:
    - 总和 ≈ batch_size * L_mean
    - 最大值 = L_max
    - 分布较为随机
    """
    if seed is not None:
        np.random.seed(seed)

    # 生成随机序列长度
    # 使用截断的正态分布或均匀分布
    # 范围：[L_min, L_max]，均值约 L_mean

    # 方法：先生成随机数，然后缩放到满足约束
    # 生成 [0.3, 1.0] 范围的随机比例，然后有一个最大的 L_max

    n_long = 2  # 保持2个长请求为 L_max
    n_rest = batch_size - n_long

    # 其余请求的长度随机分布在 [L_min, L_max * 0.8] 范围内
    L_min = 500
    L_max_rest = int(L_max * 0.7)  # 其他请求不超过 L_max 的 70%

    # 生成随机长度
    random_lens = np.random.uniform(L_min, L_max_rest, n_rest).astype(int)

    # 计算剩余需要分配的 tokens
    remaining_target = batch_size * L_mean - n_long * L_max
    current_sum = random_lens.sum()

    # 缩放以接近目标
    if current_sum > 0:
        scale = remaining_target / current_sum
        random_lens = np.clip((random_lens * scale).astype(int), L_min, None)

    # 组合序列长度
    seq_lens = np.concatenate([[L_max] * n_long, random_lens])

    # 微调以精确达到目标总和
    target_total = batch_size * L_mean
    current_total = seq_lens.sum()
    diff = target_total - current_total

    # 将差值均匀分配
    if diff != 0:
        adjust_per_req = int(diff / n_rest)
        seq_lens[n_long:] += adjust_per_req
        # 处理余数
        remainder = int(diff - adjust_per_req * n_rest)
        for i in range(abs(remainder)):
            idx = n_long + i
            if idx < len(seq_lens):
                seq_lens[idx] += 1 if remainder > 0 else -1
                seq_lens[idx] = max(L_min, seq_lens[idx])

    return torch.tensor(seq_lens, dtype=torch.long)

def run_experiment_sweep_mean():
    """
    探究最大长度固定时、L_mean变化时是否有变化
    IF = (L_max / L_mean) - 1
    batch_size = 80
    L_max 最大 100k
    """
    BATCH_SIZE = 80
    # L_MEAN = 2500  # 200k / 80 = 2500
    L_MAX = 6000 # 固定最大长度
    L_MAX_LIMIT = 100000  # 单请求最大长度限制

    # IF_values = [0, 2, 4, 8, 16]
    L_MEAN_values = [1000, 2000, 3000, 4000]

    results = []

    print(f"BATCH_SIZE = {BATCH_SIZE}, L_MAX = {L_MAX}")
    print()

    for L_mean in L_MEAN_values:
        print(f">>> Testing L_mean = {L_mean}")
        
        seq_lens = generate_random_seq_lens(BATCH_SIZE, L_mean, L_MAX, seed=L_mean*42)

        # 计算统计信息
        actual_mean = seq_lens.sum().item() / BATCH_SIZE
        total_tokens = seq_lens.sum().item()
        actual_max = seq_lens.max().item()
        actual_min = seq_lens.min().item()
        std_dev = seq_lens.float().std().item()

        latency = run_decode_kernel(BATCH_SIZE, seq_lens)

        results.append({
            "L_mean": L_mean,
            "L_max": L_MAX,
            "L_min_actual": actual_min,
            "L_mean_actual": actual_mean,
            "Std_dev": std_dev,
            "Total_tokens": total_tokens,
            "Latency": latency
        })

        print(f"    L_max={L_MAX}, L_min={actual_min}, L_mean={actual_mean:.1f}, "
              f"Std={std_dev:.1f}, Total={total_tokens}, Latency={latency:.4f} ms")

    df = pd.DataFrame(results)
    df.to_csv("sweep_mean.csv", index=False)
    print("\nData saved to sweep_mean.csv")
    return df

def run_experiment():
    """
    探究随机分布下 IF 对耗时的影响
    IF = (L_max / L_mean) - 1
    batch_size = 80, L_mean = 2500 (总tokens=200k)
    L_max 最大 100k
    """
    BATCH_SIZE = 80
    L_MEAN = 2500  # 200k / 80 = 2500
    L_MAX_LIMIT = 100000  # 单请求最大长度限制

    IF_values = [0, 2, 4, 8, 16]

    results = []

    print(f"BATCH_SIZE = {BATCH_SIZE}, L_MEAN = {L_MEAN}")
    print()

    for IF in IF_values:
        print(f">>> Testing IF = {IF}")

        # 计算 L_max，受 L_MAX_LIMIT 约束
        L_max = min(int((IF + 1) * L_MEAN), L_MAX_LIMIT)

        # 生成随机分布的序列长度
        seq_lens = generate_random_seq_lens(BATCH_SIZE, L_MEAN, L_max, seed=IF*42)

        # 计算统计信息
        actual_mean = seq_lens.sum().item() / BATCH_SIZE
        total_tokens = seq_lens.sum().item()
        actual_max = seq_lens.max().item()
        actual_min = seq_lens.min().item()
        std_dev = seq_lens.float().std().item()

        # 运行测试
        latency = run_decode_kernel(BATCH_SIZE, seq_lens)

        results.append({
            "IF": IF,
            "L_max": L_max,
            "L_min_actual": actual_min,
            "L_mean_actual": actual_mean,
            "Std_dev": std_dev,
            "Total_tokens": total_tokens,
            "Latency": latency
        })

        print(f"    L_max={L_max}, L_min={actual_min}, L_mean={actual_mean:.1f}, "
              f"Std={std_dev:.1f}, Total={total_tokens}, Latency={latency:.4f} ms")

    df = pd.DataFrame(results)
    df.to_csv("lab4_new_qwen3_A800.csv", index=False)
    print("\nData saved to lab4_new_qwen3_A800.csv")
    return df

def plot_lab4_new(df):
    set_academic_style()
    fig, ax = plt.subplots(figsize=(8, 6))

    # --- 颜色配置（参照 plot_531.py） ---
    C_FILL = '#69a8d8'   # 蓝色填充
    C_HATCH = 'white'    # 白色纹理/边框

    # --- 绘制柱状图 ---
    x = np.arange(len(df["IF"]))
    bars = ax.bar(x, df["Latency"], width=0.5,
                  color=C_FILL,          # 颜色实心填充
                  edgecolor=C_HATCH,     # 白色边框
                  linewidth=1.5)

    # --- 设置左斜线纹理 ---
    for bar in bars:
        bar.set_hatch('///')

    # --- 在柱子上方标注耗时数字 ---
    for bar, latency in zip(bars, df["Latency"]):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{latency:.2f}',
                ha='center', va='bottom', fontsize=20, fontfamily=FONT_TIMES)

    # --- 坐标轴标签 ---
    ax.set_xlabel("不平衡因子", fontfamily=FONT_SIMSUN, fontsize=20)
    ax.set_ylabel("注意力操作耗时(ms)", fontfamily=FONT_SIMSUN, fontsize=20)

    # --- X轴刻度 ---
    ax.set_xticks(x)
    ax.set_xticklabels([f"IF={i}" for i in df["IF"]], fontsize=18)

    # --- Y轴格式 ---
    ax.set_ylim(0, 1.2)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    sns.despine()
    plt.tight_layout()

    plt.savefig('lab4_new_qwen3_A800_new.png', dpi=600, bbox_inches='tight')
    plt.savefig('lab4_new_qwen3_A800_new.svg', bbox_inches='tight')
    print("Plot saved as lab4_new_qwen3_A800_new.png and lab4_new_qwen3_A800_new.svg")

if __name__ == "__main__":
    # # 检查是否有现有数据文件
    # csv_file = "lab4_new_qwen3_A800.csv"
    # if os.path.exists(csv_file):
    #     print(f"Loading existing data from {csv_file}...")
    #     df = pd.read_csv(csv_file)
    # else:
    #     print("No existing data found, running experiment...")
    #     df = run_experiment()
    df = run_experiment_sweep_mean()
    # plot_lab4_new(df)
