import pandas as pd
import numpy as np

print('=' * 80)
print('L01 PE療法 ETP の詳細計算')
print('=' * 80)

# データ読み込み
regimen = pd.read_csv('regimen_master.csv')
prices = pd.read_csv('drugs_prices.csv')
drug_wide = pd.read_csv('drug_wide.csv')

# L01 ETPの設定取得
l01_etp_def = regimen[(regimen['regimen_id'] == 'L01') & (regimen['abbr'] == 'ETP')].iloc[0]
print(f'\n【1】レジメン設定:')
print(f'  regimen_name: {l01_etp_def["regimen_name"]}')
print(f'  dose_value: {l01_etp_def["dose_value"]} {l01_etp_def["dose_unit"]}')
print(f'  times (サイクル内投与回数): {l01_etp_def["times"]}回')
print(f'  cycle_days (サイクル日数): {l01_etp_def["cycle_days"]}日')

# ETPの薬価リスト
etp_prices = prices[prices['abbr'] == 'ETP'].copy()
etp_orig = etp_prices[etp_prices['brand_or_generic'] == 'originator'][['strength', 'price_yen', 'brand_name']].drop_duplicates()
etp_gen = etp_prices[etp_prices['brand_or_generic'] == 'generic'][['strength', 'price_yen', 'brand_name']].drop_duplicates()

print(f'\n【2】利用可能なバイアル:')
print(f'  先発品（originator）:')
for _, row in etp_orig.sort_values('strength').iterrows():
    print(f'    {row["strength"]:>6}mg: {row["price_yen"]:>5}円 ({row["brand_name"]})')
    
print(f'  後発品（generic）:')
for _, row in etp_gen.sort_values('strength').iterrows():
    print(f'    {row["strength"]:>6}mg: {row["price_yen"]:>5}円 ({row["brand_name"]})')

# BSA=1.596での計算例
bsa = 1.596
dose_per_m2 = l01_etp_def["dose_value"]
dose_needed = dose_per_m2 * bsa

print(f'\n【3】BSA={bsa} での投与量計算:')
print(f'  計算式: {dose_per_m2} mg/m² × {bsa} m²')
print(f'  必要量: {dose_needed:.1f} mg')

# drug_wideから実際の計算結果を取得
l01_etp_calc = drug_wide[(drug_wide['regimen_id'] == 'L01') & 
                          (drug_wide['abbr'] == 'ETP') & 
                          (drug_wide['BSA'].round(3) == round(bsa, 3))].iloc[0]

print(f'\n【4】最適バイアル組み合わせ（Pythonスクリプトの結果）:')
print(f'  先発: {l01_etp_calc["combo_先発"]}')
print(f'    → 総量: {l01_etp_calc["combo_先発"]}')
print(f'    → 費用: {l01_etp_calc["1回_先発"]:.0f}円')
print(f'    → 余剰: {l01_etp_calc["waste_先発"]:.1f}mg')
print(f'    → バイアル数: {l01_etp_calc["vials_先発"]:.0f}個')

print(f'\n  後発: {l01_etp_calc["combo_後発"]}')
print(f'    → 総量: {l01_etp_calc["combo_後発"]}')
print(f'    → 費用: {l01_etp_calc["1回_後発"]:.0f}円')
print(f'    → 余剰: {l01_etp_calc["waste_後発"]:.1f}mg')
print(f'    → バイアル数: {l01_etp_calc["vials_後発"]:.0f}個')

times = l01_etp_calc["times"]
cycle_days = l01_etp_calc["cycle_days"]

print(f'\n【5】1サイクルあたりの費用:')
print(f'  計算式: 1回費用 × 投与回数')
print(f'  先発: {l01_etp_calc["1回_先発"]:.0f}円 × {times:.0f}回 = {l01_etp_calc["1回_先発"] * times:.0f}円')
print(f'  後発: {l01_etp_calc["1回_後発"]:.0f}円 × {times:.0f}回 = {l01_etp_calc["1回_後発"] * times:.0f}円')

print(f'\n【6】月額換算（30日あたり）:')
print(f'  計算式: 1サイクル費用 × (30日 ÷ サイクル日数)')
factor = 30.0 / cycle_days
print(f'  換算係数: 30 ÷ {cycle_days:.0f} = {factor:.6f}')
monthly_o = l01_etp_calc["1回_先発"] * times * factor
monthly_g = l01_etp_calc["1回_後発"] * times * factor
print(f'  先発: {l01_etp_calc["1回_先発"]:.0f} × {times:.0f} × {factor:.6f} = {monthly_o:.2f}円')
print(f'  後発: {l01_etp_calc["1回_後発"]:.0f} × {times:.0f} × {factor:.6f} = {monthly_g:.2f}円')

print(f'\n【7】drug_wide.csv の値との照合:')
print(f'  計算結果 先発: {monthly_o:.2f}円')
print(f'  CSV記載値 先発: {l01_etp_calc["月額金額_先発"]:.2f}円')
print(f'  差分: {abs(monthly_o - l01_etp_calc["月額金額_先発"]):.2f}円')
print(f'  一致: {"✓" if abs(monthly_o - l01_etp_calc["月額金額_先発"]) < 0.01 else "✗"}')

print(f'\n  計算結果 後発: {monthly_g:.2f}円')
print(f'  CSV記載値 後発: {l01_etp_calc["月額金額_後発"]:.2f}円')
print(f'  差分: {abs(monthly_g - l01_etp_calc["月額金額_後発"]):.2f}円')
print(f'  一致: {"✓" if abs(monthly_g - l01_etp_calc["月額金額_後発"]) < 0.01 else "✗"}')

print(f'\n【8】RMC計算（全BSAポイントの平均）:')
l01_etp_all = drug_wide[(drug_wide['regimen_id'] == 'L01') & (drug_wide['abbr'] == 'ETP')].sort_values('BSA')
bsa_array = l01_etp_all['BSA'].values
monthly_o_array = l01_etp_all['月額金額_先発'].values
monthly_g_array = l01_etp_all['月額金額_後発'].values

print(f'  BSA範囲: {bsa_array.min():.3f} ~ {bsa_array.max():.3f} ({len(bsa_array)}ポイント)')
print(f'  月額金額（先発）範囲: {monthly_o_array.min():.2f} ~ {monthly_o_array.max():.2f}円')
print(f'  月額金額（後発）範囲: {monthly_g_array.min():.2f} ~ {monthly_g_array.max():.2f}円')

# 台形積分
rmc_o = np.trapz(monthly_o_array, bsa_array) / (bsa_array[-1] - bsa_array[0])
rmc_g = np.trapz(monthly_g_array, bsa_array) / (bsa_array[-1] - bsa_array[0])

print(f'\n  RMC計算式: ∫[月額金額 d(BSA)] / (BSA_max - BSA_min)')
print(f'  RMC 先発: {rmc_o:.2f}円')
print(f'  RMC 後発: {rmc_g:.2f}円')

# drug_statsとの照合
drug_stats = pd.read_csv('drug_stats.csv')
l01_etp_stats = drug_stats[(drug_stats['regimen_id'] == 'L01') & (drug_stats['abbr'] == 'ETP')].iloc[0]
print(f'\n【9】drug_stats.csv との照合:')
print(f'  計算結果 RMC_先発: {rmc_o:.2f}円')
print(f'  CSV記載値 RMC_先発: {l01_etp_stats["RMC_先発"]:.2f}円')
print(f'  一致: {"✓" if abs(rmc_o - l01_etp_stats["RMC_先発"]) < 0.01 else "✗"}')

print(f'\n【10】HTMLで24,866円になるための逆算:')
html_value = 24866
print(f'  HTMLの値: {html_value}円')
print(f'  必要な1サイクル費用: {html_value} ÷ {factor:.6f} = {html_value / factor:.0f}円')
print(f'  必要な1回費用: {html_value / factor:.0f} ÷ {times:.0f} = {html_value / factor / times:.0f}円')
print(f'  実際の1回費用（先発）: {l01_etp_calc["1回_先発"]:.0f}円')
print(f'  実際の1回費用（後発）: {l01_etp_calc["1回_後発"]:.0f}円')
print(f'  倍率: {html_value / monthly_o:.2f}倍（先発比）')
print(f'  倍率: {html_value / monthly_g:.2f}倍（後発比）')

print('\n' + '=' * 80)
print('結論:')
print('  Pythonの計算: 先発 13,616円 / 後発 12,531円')
print('  HTMLの表示: 先発 24,866円 / 後発 12,531円（あなたの報告）')
print('  → HTMLの「先発」値が約1.8倍になっている')
print('  → 可能性1: HTMLのSupabaseで先発/後発の区分が一部逆になっている')
print('  → 可能性2: HTMLで別のレジメンまたは別の設定を見ていた')
print('  → 確認方法: HTMLでダウンロードしたCSVを見せていただくか、')
print('             Supabaseのbrand_or_generic値を確認')
print('=' * 80)
