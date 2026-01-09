import matplotlib.pyplot as plt
import pandas as pd
import os

OUT_DIR = r"C:\Users\chibi\卒論＆学会発表\output"
FIG_DIR2 = os.path.join(OUT_DIR, "figs2")
os.makedirs(FIG_DIR2, exist_ok=True)

P2_CSV = os.path.join(OUT_DIR, "phase2_drug_step_metrics.csv")
p2 = pd.read_csv(P2_CSV, encoding="utf-8-sig")

try:
    plt.style.use('seaborn-v0_8-whitegrid')
except:
    plt.style.use('seaborn-whitegrid')  # フォールバック

# ==========================================
# 図①：BSA × 最大ジャンプ幅（核心図）
# ==========================================
# NaN除外
p2_fig1_sen = p2[["最大ジャンプ_BSA_先発", "|最大ジャンプ幅|_先発"]].dropna()
p2_fig1_ko = p2[["最大ジャンプ_BSA_後発", "|最大ジャンプ幅|_後発"]].dropna()

plt.figure(figsize=(8, 6))

plt.scatter(
    p2_fig1_sen["最大ジャンプ_BSA_先発"],
    p2_fig1_sen["|最大ジャンプ幅|_先発"],
    c='red', alpha=0.6, label=f'Originator (n={len(p2_fig1_sen)})', edgecolors='w', s=60
)

plt.scatter(
    p2_fig1_ko["最大ジャンプ_BSA_後発"],
    p2_fig1_ko["|最大ジャンプ幅|_後発"],
    c='blue', alpha=0.6, label=f'Generic (n={len(p2_fig1_ko)})', edgecolors='w', s=60, marker='^'
)

# 解析で使っているBSA範囲を強調（あなたの設定：1.516–1.806）
plt.axvspan(1.516, 1.806, color='gray', alpha=0.08, label='Analyzed BSA Range')

plt.xlabel("BSA at Max Jump ($m^2$)", fontsize=12)
plt.ylabel("Max Cost Jump (Yen/Month)", fontsize=12)
plt.title("Phase2: Where do the largest cost jumps occur?", fontsize=14)
plt.legend(loc='upper right')

path1 = os.path.join(FIG_DIR2, "phase2_bsa_vs_maxjump_compare.png")
plt.tight_layout()
plt.savefig(path1, dpi=300)
print("Saved:", path1)
plt.show()

# ==========================================
# 図②：段差数 × 最大ジャンプ幅（補助図）
# ==========================================
# NaN除外
p2_fig2_sen = p2[["段差数_先発", "|最大ジャンプ幅|_先発"]].dropna()
p2_fig2_ko = p2[["段差数_後発", "|最大ジャンプ幅|_後発"]].dropna()

# 相関係数を計算
corr_sen = p2_fig2_sen.corr().iloc[0, 1] if len(p2_fig2_sen) > 1 else 0
corr_ko = p2_fig2_ko.corr().iloc[0, 1] if len(p2_fig2_ko) > 1 else 0

plt.figure(figsize=(8, 6))

plt.scatter(
    p2_fig2_sen["段差数_先発"],
    p2_fig2_sen["|最大ジャンプ幅|_先発"],
    c='red', alpha=0.5, label=f'Originator (n={len(p2_fig2_sen)}, r={corr_sen:.2f})', edgecolors='w'
)

plt.scatter(
    p2_fig2_ko["段差数_後発"],
    p2_fig2_ko["|最大ジャンプ幅|_後発"],
    c='blue', alpha=0.5, label=f'Generic (n={len(p2_fig2_ko)}, r={corr_ko:.2f})', edgecolors='w', marker='^'
)

plt.xlabel("Step Count (Granularity)", fontsize=12)
plt.ylabel("Max Cost Jump (Yen/Month)", fontsize=12)
plt.title("Phase2: Trade-off (Step Count vs Max Jump)", fontsize=14)
plt.legend()

path2 = os.path.join(FIG_DIR2, "phase2_stepcount_vs_maxjump_compare.png")
plt.tight_layout()
plt.savefig(path2, dpi=300)
print("Saved:", path2)
plt.show()
