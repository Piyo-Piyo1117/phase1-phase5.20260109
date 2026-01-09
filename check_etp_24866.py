"""
ETP RMC先発24866円の確認
"""

import pandas as pd
import numpy as np

# データ読み込み
drug_wide = pd.read_csv("drug_wide.csv")
drug_stats = pd.read_csv("drug_stats.csv")

print("=" * 80)
print("ETP RMC 24866円の調査")
print("=" * 80)

# L01 (PE療法) の確認
print("\n【1】L01 (PE療法) の薬剤:")
l01 = drug_wide[drug_wide['regimen_id'] == 'L01']
print(f"  薬剤リスト: {sorted(l01['abbr'].unique().tolist())}")

print("\n【2】各薬剤の月額金額 (BSA=1.6):")
for abbr in sorted(l01['abbr'].unique()):
    d = l01[(l01['abbr'] == abbr) & (l01['BSA'].round(3) == 1.600)]
    if len(d) > 0:
        print(f"  {abbr}: 先発={d['月額金額_先発'].iloc[0]:,.0f}円, 後発={d['月額金額_後発'].iloc[0]:,.0f}円")

print("\n【3】drug_stats.csv での L01:")
l01_stats = drug_stats[drug_stats['regimen_id'] == 'L01']
for _, row in l01_stats.iterrows():
    print(f"  {row['abbr']}: RMC_先発={row['RMC_先発']:,.2f}円, RMC_後発={row['RMC_後発']:,.2f}円")

# 全レジメンでETPのRMC先発が24866に近いものを探す
print("\n【4】RMC_先発が24866円に近いETPのレジメン:")
etp_stats = drug_stats[drug_stats['abbr'] == 'ETP'].copy()
etp_stats['diff'] = abs(etp_stats['RMC_先発'] - 24866)
close_ones = etp_stats[etp_stats['diff'] < 1000].sort_values('diff')
if len(close_ones) > 0:
    print(close_ones[['regimen_id', 'RMC_先発', 'RMC_後発', 'diff']].to_string(index=False))
else:
    print("  該当なし")
    print("\n  参考: 全ETPのRMC_先発:")
    print(etp_stats[['regimen_id', 'RMC_先発', 'RMC_後発']].sort_values('RMC_先発').to_string(index=False))

# HTMLと一致する可能性: L01のレジメン全体のRMCかもしれない
print("\n【5】L01レジメン全体のRMC (regimen_rmc_stats.csv):")
regimen_stats = pd.read_csv("regimen_rmc_stats.csv")
l01_regimen = regimen_stats[regimen_stats['regimen_id'] == 'L01']
if len(l01_regimen) > 0:
    for _, row in l01_regimen.iterrows():
        print(f"  regimen_name: {row['regimen_name']}")
        print(f"  RMC_先発: {row['RMC_先発']:,.0f}円")
        print(f"  RMC_後発: {row['RMC_後発']:,.0f}円")

# ETPとCDDPの合計を計算してみる
print("\n【6】L01でETP+CDDPのRMC合計:")
l01_stats = drug_stats[drug_stats['regimen_id'] == 'L01']
total_o = l01_stats['RMC_先発'].sum()
total_g = l01_stats['RMC_後発'].sum()
print(f"  全薬剤合計: RMC_先発={total_o:,.2f}円, RMC_後発={total_g:,.2f}円")

# 個別確認
etp_rmc = l01_stats[l01_stats['abbr'] == 'ETP']['RMC_先発'].iloc[0] if len(l01_stats[l01_stats['abbr'] == 'ETP']) > 0 else 0
cddp_rmc = l01_stats[l01_stats['abbr'] == 'CDDP']['RMC_先発'].iloc[0] if len(l01_stats[l01_stats['abbr'] == 'CDDP']) > 0 else 0
print(f"  ETP: {etp_rmc:,.2f}円")
print(f"  CDDP: {cddp_rmc:,.2f}円")

print("\n" + "=" * 80)
