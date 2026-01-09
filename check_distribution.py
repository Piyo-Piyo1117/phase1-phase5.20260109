"""
最大ジャンプ幅の分布を確認して、P95外れ値抽出の妥当性を検証
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import os

# 日本語フォント設定
plt.rcParams['font.family'] = 'MS Gothic'
plt.rcParams['axes.unicode_minus'] = False  # マイナス記号の文字化け対策

OUT_DIR = r"C:\Users\chibi\卒論＆学会発表\output"
FIG_DIR2 = os.path.join(OUT_DIR, "figs2")
os.makedirs(FIG_DIR2, exist_ok=True)

# データ読込
p2 = pd.read_csv(os.path.join(OUT_DIR, "phase2_drug_step_metrics.csv"))

# 先発・後発それぞれで分析
for label, col in [("先発", "|最大ジャンプ幅|_先発"), ("後発", "|最大ジャンプ幅|_後発")]:
    data = p2[col].dropna()
    data_nonzero = data[data > 0]  # 0を除外（段差なし薬剤）
    
    print(f"{'='*60}")
    print(f"【{label}医薬品】最大ジャンプ幅の分布分析")
    print(f"{'='*60}")
    print(f"データ数: {len(data)}点")
    print(f"非ゼロデータ数: {len(data_nonzero)}点")
    print(f"\n【基本統計量】")
    print(f"  平均: {data_nonzero.mean():,.2f}円")
    print(f"  中央値: {data_nonzero.median():,.2f}円")
    print(f"  標準偏差: {data_nonzero.std():,.2f}円")
    print(f"  最小値: {data_nonzero.min():,.2f}円")
    print(f"  最大値: {data_nonzero.max():,.2f}円")
    print(f"  Q1 (25%): {data_nonzero.quantile(0.25):,.2f}円")
    print(f"  Q3 (75%): {data_nonzero.quantile(0.75):,.2f}円")
    print(f"  P95 (95%): {data_nonzero.quantile(0.95):,.2f}円")
    print(f"  P99 (99%): {data_nonzero.quantile(0.99):,.2f}円")
    
    # 歪度と尖度
    skewness = stats.skew(data_nonzero)
    kurtosis = stats.kurtosis(data_nonzero)
    print(f"\n【分布の形状】")
    print(f"  歪度 (Skewness): {skewness:.3f}")
    if skewness > 1:
        print(f"    → 強い右裾（高額側への偏り）")
    elif skewness > 0.5:
        print(f"    → 中程度の右裾")
    else:
        print(f"    → ほぼ対称")
    
    print(f"  尖度 (Kurtosis): {kurtosis:.3f}")
    if kurtosis > 3:
        print(f"    → 重い裾（極端な値が多い）")
    elif kurtosis > 0:
        print(f"    → やや重い裾")
    else:
        print(f"    → 正規分布より軽い裾")
    
    # 正規性検定（Shapiro-Wilk検定）
    if len(data_nonzero) <= 5000:  # サンプルサイズ制限
        stat, p_value = stats.shapiro(data_nonzero)
        print(f"\n【正規性検定 (Shapiro-Wilk)】")
        print(f"  統計量: {stat:.6f}")
        print(f"  p値: {p_value:.6f}")
        if p_value < 0.01:
            print(f"  → 正規分布ではない（p < 0.01）")
        elif p_value < 0.05:
            print(f"  → 正規分布ではない（p < 0.05）")
        else:
            print(f"  → 正規分布と矛盾しない")
    
    # 対数変換後の正規性
    data_log = np.log10(data_nonzero + 1)  # +1はゼロ対策
    skewness_log = stats.skew(data_log)
    print(f"\n【対数変換後】")
    print(f"  歪度: {skewness_log:.3f}")
    if abs(skewness_log) < abs(skewness):
        print(f"  → 対数正規分布の可能性あり")
    
    # 可視化
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # (1) ヒストグラム（元データ）
    ax1 = axes[0, 0]
    ax1.hist(data_nonzero, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
    ax1.axvline(data_nonzero.quantile(0.95), color='red', linestyle='--', linewidth=2, label=f'P95 = {data_nonzero.quantile(0.95):,.0f}円')
    ax1.set_xlabel("最大ジャンプ幅（円）", fontsize=11)
    ax1.set_ylabel("度数", fontsize=11)
    ax1.set_title(f"(a) ヒストグラム（元スケール）[{label}]", fontsize=12)
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # (2) ヒストグラム（対数スケール）
    ax2 = axes[0, 1]
    ax2.hist(data_nonzero, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
    ax2.axvline(data_nonzero.quantile(0.95), color='red', linestyle='--', linewidth=2, label=f'P95')
    ax2.set_xlabel("最大ジャンプ幅（円）", fontsize=11)
    ax2.set_ylabel("度数", fontsize=11)
    ax2.set_yscale('log')
    ax2.set_title(f"(b) ヒストグラム（対数Y軸）[{label}]", fontsize=12)
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    # (3) Q-Qプロット（正規分布との比較）
    ax3 = axes[1, 0]
    stats.probplot(data_nonzero, dist="norm", plot=ax3)
    ax3.set_title(f"(c) Q-Qプロット vs 正規分布 [{label}]", fontsize=12)
    ax3.grid(alpha=0.3)
    
    # (4) 箱ひげ図
    ax4 = axes[1, 1]
    bp = ax4.boxplot([data_nonzero], vert=True, patch_artist=True, widths=0.5)
    bp['boxes'][0].set_facecolor('lightblue')
    ax4.axhline(data_nonzero.quantile(0.95), color='red', linestyle='--', linewidth=2, label='P95')
    ax4.set_ylabel("最大ジャンプ幅（円）", fontsize=11)
    ax4.set_title(f"(d) 箱ひげ図 [{label}]", fontsize=12)
    ax4.set_xticklabels([label])
    ax4.legend()
    ax4.grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR2, f"distribution_check_{label}.png"), dpi=300)
    print(f"\n図を保存: distribution_check_{label}.png")
    plt.show()

print(f"\n{'='*60}")
print("【結論】")
print("P95による外れ値定義は、分布の形に依存しないため、")
print("正規性の有無に関わらず使用可能です。")
print("ただし、データが右裾分布（高額側に偏る）の場合、")
print("P95は「極端な高額薬剤」を適切に抽出します。")
print(f"{'='*60}")
