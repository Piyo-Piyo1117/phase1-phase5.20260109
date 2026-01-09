"""
レジメンRMC計算の確認スクリプト
PE療法（B01）などで問題がないかチェック
"""

import pandas as pd
import numpy as np

# データ読み込み
drug_wide = pd.read_csv("drug_wide.csv")
regimen_stats = pd.read_csv("regimen_rmc_stats.csv")

print("=" * 80)
print("レジメンRMC計算の検証")
print("=" * 80)

# B01 (PE療法) を確認
target_regimen = "B01"

print(f"\n【1】drug_wide.csv での {target_regimen} のデータ:")
pe_data = drug_wide[drug_wide["regimen_id"] == target_regimen]
print(f"  - 行数: {len(pe_data)}")
print(f"  - ユニークな薬剤数: {pe_data['abbr'].nunique()}")
print(f"  - 薬剤リスト: {pe_data['abbr'].unique().tolist()}")
print(f"  - ユニークなBSA数: {pe_data['BSA'].nunique()}")
print(f"  - がん種: {pe_data['がん種'].unique().tolist()}")
print(f"  - サブタイプ: {pe_data['サブタイプ'].unique().tolist()}")
print(f"  - regimen_name: {pe_data['regimen_name'].unique().tolist()}")

# 同じregimen_idで複数のレジメン名がある場合
if pe_data['regimen_name'].nunique() > 1:
    print("\n  ⚠️ 警告: 同じregimen_idで複数のregimen_nameがあります！")
    for name in pe_data['regimen_name'].unique():
        count = len(pe_data[pe_data['regimen_name'] == name])
        print(f"    - {name}: {count}行")

print(f"\n【2】BSA=1.6での月額金額（各薬剤）:")
bsa_160 = pe_data[pe_data["BSA"].round(3) == 1.600]
if len(bsa_160) > 0:
    for _, row in bsa_160.iterrows():
        print(f"  - {row['abbr']}: 先発={row['月額金額_先発']:,.0f}円, 後発={row['月額金額_後発']:,.0f}円")
    total_o = bsa_160['月額金額_先発'].sum()
    total_g = bsa_160['月額金額_後発'].sum()
    print(f"  【合計】先発={total_o:,.0f}円, 後発={total_g:,.0f}円")

print(f"\n【3】レジメン全体での集計（全BSA）:")
# 手動で集計（regimen_nameで分けない）
regimen_totals = pe_data.groupby(["regimen_id", "がん種", "サブタイプ", "BSA"]).agg({
    "月額金額_先発": "sum",
    "月額金額_後発": "sum",
    "月額金額_差額": "sum",
    "regimen_name": lambda x: " / ".join(sorted(x.unique()))
}).reset_index()

print(f"  - 集計後の行数: {len(regimen_totals)} (BSAポイント数)")
print(f"  - グループ数: {regimen_totals[['regimen_id', 'がん種', 'サブタイプ']].drop_duplicates().shape[0]}")

# 複数グループに分かれているかチェック
groups = regimen_totals.groupby(["regimen_id", "がん種", "サブタイプ"])
print(f"  - groupby後のグループ数: {groups.ngroups}")

if groups.ngroups > 1:
    print("\n  ⚠️ 問題発見: 同じregimen_idが複数のグループに分かれています！")
    for name, group in groups:
        print(f"    グループ: {name}")
        print(f"      行数: {len(group)}, BSA範囲: {group['BSA'].min():.3f}~{group['BSA'].max():.3f}")
else:
    print(f"\n  ✓ OK: regimen_id毎に正しく集計されています")

print(f"\n【4】RMC計算:")
# 台形積分によるRMC
def rmc_trapezoid(bsa, y):
    bsa = np.asarray(bsa, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(bsa) & np.isfinite(y)
    bsa, y = bsa[m], y[m]
    if bsa.size < 2:
        return np.nan
    idx = np.argsort(bsa)
    bsa, y = bsa[idx], y[idx]
    width = bsa[-1] - bsa[0]
    if width <= 0:
        return np.nan
    return float(np.trapz(y, bsa) / width)

for name, group in groups:
    group = group.sort_values("BSA")
    bsa = group["BSA"].to_numpy()
    yO = group["月額金額_先発"].to_numpy()
    yG = group["月額金額_後発"].to_numpy()
    
    rmc_o = rmc_trapezoid(bsa, yO)
    rmc_g = rmc_trapezoid(bsa, yG)
    
    print(f"  グループ: {name}")
    print(f"    RMC_先発: {rmc_o:,.0f}円")
    print(f"    RMC_後発: {rmc_g:,.0f}円")
    print(f"    差額: {rmc_o - rmc_g:,.0f}円 ({(rmc_o-rmc_g)/rmc_o*100:.1f}%)")

print(f"\n【5】regimen_rmc_stats.csv での {target_regimen}:")
pe_stats = regimen_stats[regimen_stats["regimen_id"] == target_regimen]
print(f"  - 行数: {len(pe_stats)}")
if len(pe_stats) > 0:
    for _, row in pe_stats.iterrows():
        print(f"\n  レジメン名: {row['regimen_name']}")
        print(f"    がん種: {row['がん種']}, サブタイプ: {row['サブタイプ']}")
        print(f"    RMC_先発: {row['RMC_先発']:,.0f}円")
        print(f"    RMC_後発: {row['RMC_後発']:,.0f}円")
        print(f"    RMC_差額: {row['RMC_差額']:,.0f}円")

print("\n" + "=" * 80)
print("確認完了")
print("=" * 80)
