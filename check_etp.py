"""
ETP薬剤のRMC計算を詳細に確認
"""

import pandas as pd
import numpy as np

# データ読み込み
drug_wide = pd.read_csv("drug_wide.csv")
drug_stats = pd.read_csv("drug_stats.csv")

print("=" * 80)
print("ETP薬剤のRMC計算検証")
print("=" * 80)

# drug_statsでETPのデータを取得
etp_stats = drug_stats[drug_stats['abbr'] == 'ETP'].copy()
print(f"\n【1】drug_stats.csv での ETP:")
print(f"  - レジメン数: {len(etp_stats)}")

# drug_wideでETPのデータを取得
etp_wide = drug_wide[drug_wide['abbr'] == 'ETP'].copy()
print(f"\n【2】drug_wide.csv での ETP:")
print(f"  - 総行数: {len(etp_wide)}")
print(f"  - ユニークなregimen_id数: {etp_wide['regimen_id'].nunique()}")
print(f"  - regimen_idリスト: {sorted(etp_wide['regimen_id'].unique().tolist())}")

# 各regimen_idごとに確認
print(f"\n【3】各レジメンでのETP計算:")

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

# いくつかのレジメンIDでサンプル確認
sample_regimens = ['H46', 'L01', 'Gyn-25']

for reg_id in sample_regimens:
    if reg_id not in etp_wide['regimen_id'].values:
        continue
        
    print(f"\n  === {reg_id} ===")
    
    # drug_wideから該当データ取得
    reg_data = etp_wide[etp_wide['regimen_id'] == reg_id].sort_values('BSA')
    
    print(f"    行数: {len(reg_data)}")
    print(f"    BSA範囲: {reg_data['BSA'].min():.3f} ~ {reg_data['BSA'].max():.3f}")
    print(f"    がん種: {reg_data['がん種'].unique().tolist()}")
    print(f"    regimen_name: {reg_data['regimen_name'].unique().tolist()}")
    
    # 手動でRMC計算
    bsa = reg_data['BSA'].to_numpy()
    yO = reg_data['月額金額_先発'].to_numpy()
    yG = reg_data['月額金額_後発'].to_numpy()
    
    rmc_o = rmc_trapezoid(bsa, yO)
    rmc_g = rmc_trapezoid(bsa, yG)
    
    print(f"    手動計算 RMC_先発: {rmc_o:,.2f}円")
    print(f"    手動計算 RMC_後発: {rmc_g:,.2f}円")
    
    # drug_statsの値と比較
    stats_row = etp_stats[etp_stats['regimen_id'] == reg_id]
    if len(stats_row) > 0:
        print(f"    drug_stats RMC_先発: {stats_row['RMC_先発'].iloc[0]:,.2f}円")
        print(f"    drug_stats RMC_後発: {stats_row['RMC_後発'].iloc[0]:,.2f}円")
        
        diff_o = abs(rmc_o - stats_row['RMC_先発'].iloc[0])
        diff_g = abs(rmc_g - stats_row['RMC_後発'].iloc[0])
        
        if diff_o > 0.01:
            print(f"    ⚠️ 先発の差: {diff_o:,.2f}円")
        if diff_g > 0.01:
            print(f"    ⚠️ 後発の差: {diff_g:,.2f}円")
    
    # BSA=1.6での値を確認
    bsa_160 = reg_data[reg_data['BSA'].round(3) == 1.600]
    if len(bsa_160) > 0:
        print(f"    BSA=1.6での月額: 先発={bsa_160['月額金額_先発'].iloc[0]:,.0f}円, 後発={bsa_160['月額金額_後発'].iloc[0]:,.0f}円")

print("\n" + "=" * 80)
print("確認完了")
print("=" * 80)
