import pandas as pd

print('=' * 80)
print('ETP 先発品の計算フロー詳細（実例：L01 PE療法、BSA=1.596）')
print('=' * 80)

# データ読み込み
regimen = pd.read_csv('regimen_master.csv')
prices = pd.read_csv('drugs_prices.csv')

# ステップ1: レジメン定義の取得
l01_etp = regimen[(regimen['regimen_id'] == 'L01') & (regimen['abbr'] == 'ETP')].iloc[0]

print('\n' + '=' * 80)
print('【ステップ1】レジメン定義の取得')
print('=' * 80)
print(f'  レジメンID: {l01_etp["regimen_id"]}')
print(f'  レジメン名: {l01_etp["regimen_name"]}')
print(f'  薬剤略称: {l01_etp["abbr"]}')
print(f'  投与量: {l01_etp["dose_value"]} {l01_etp["dose_unit"]}')
print(f'  サイクル内投与回数: {l01_etp["times"]}回')
print(f'  サイクル日数: {l01_etp["cycle_days"]}日')

# ステップ2: BSAを決定
bsa = 1.596
print('\n' + '=' * 80)
print('【ステップ2】患者のBSA設定')
print('=' * 80)
print(f'  BSA（体表面積）: {bsa} m²')
print(f'  ※ 身長164.25cm、体重56.46kgから計算')

# ステップ3: 1回あたりの必要投与量を計算
dose_value = l01_etp["dose_value"]  # 100
dose_unit = l01_etp["dose_unit"]    # mg/m^2

print('\n' + '=' * 80)
print('【ステップ3】1回あたりの必要投与量を計算')
print('=' * 80)
print(f'  dose_unit = "{dose_unit}"')
if 'm^2' in dose_unit.lower() or 'm²' in dose_unit:
    dose_needed = dose_value * bsa
    print(f'  → 体表面積あたりの投与なので BSA を掛ける')
    print(f'  計算式: {dose_value} mg/m² × {bsa} m²')
    print(f'  1回あたり必要量: {dose_needed:.1f} mg')

# ステップ4: 先発品の利用可能なバイアルを取得
print('\n' + '=' * 80)
print('【ステップ4】先発品の利用可能なバイアルを取得')
print('=' * 80)
etp_prices = prices[prices['abbr'] == 'ETP']
etp_orig = etp_prices[etp_prices['brand_or_generic'] == 'originator'].copy()

# 重複削除（strength, price_yenのペアでユニーク化）
etp_orig_unique = etp_orig[['strength', 'price_yen', 'brand_name']].drop_duplicates(subset=['strength', 'price_yen'])
etp_orig_sorted = etp_orig_unique.sort_values('strength')

print(f'  drugs_prices.csv から originator のみ抽出')
print(f'  利用可能なバイアル:')
vials_list = []
for _, row in etp_orig_sorted.iterrows():
    print(f'    {row["strength"]:>6}mg: {row["price_yen"]:>5}円 ({row["brand_name"]})')
    vials_list.append((row["strength"], row["price_yen"]))

# ステップ5: 最適なバイアル組み合わせを決定
print('\n' + '=' * 80)
print('【ステップ5】最適なバイアル組み合わせを決定（動的計画法/貪欲法）')
print('=' * 80)
print(f'  目標: {dose_needed:.1f}mg を満たす最安の組み合わせ')
print(f'  制約: 投与量以上になること（余剰が出てもOK）')
print(f'  優先順位: ①費用最小 ②余剰最小 ③バイアル数最小')

# 簡易的な貪欲法で計算（実際のスクリプトではDPを使用）
print(f'\n  【貪欲法による計算】')
remaining = dose_needed
used = {}
total_cost = 0

# 大きいバイアルから使う
for strength, price in sorted(vials_list, key=lambda x: -x[0]):
    count = int(remaining // strength)
    if count > 0:
        used[strength] = count
        total_cost += count * price
        remaining -= count * strength
        print(f'    {strength}mg × {count}個 = {count * strength}mg, 費用 {price}円 × {count} = {count * price}円')
        print(f'      残り: {remaining:.1f}mg, 累計費用: {total_cost}円')

# 端数処理
if remaining > 0:
    # 最小のバイアルを1個追加
    smallest = min(vials_list, key=lambda x: x[0])
    used[smallest[0]] = used.get(smallest[0], 0) + 1
    total_cost += smallest[1]
    remaining -= smallest[0]
    print(f'    端数処理: {smallest[0]}mg × 1個 追加')
    print(f'      残り: {remaining:.1f}mg, 累計費用: {total_cost}円')

# 実際の組み合わせ
combo_parts = [f'{s}mg×{n}' for s, n in sorted(used.items(), key=lambda x: -x[0])]
combo = ' + '.join(combo_parts)
actual_total = sum(s * n for s, n in used.items())
waste = actual_total - dose_needed
total_vials = sum(used.values())

print(f'\n  【最適解】')
print(f'    組み合わせ: {combo}')
print(f'    総投与量: {actual_total:.1f}mg')
print(f'    必要量: {dose_needed:.1f}mg')
print(f'    余剰: {waste:.1f}mg')
print(f'    費用: {total_cost}円')
print(f'    バイアル数: {total_vials}個')

# ステップ6: 1サイクルあたりの費用
times = l01_etp["times"]
cost_per_cycle = total_cost * times

print('\n' + '=' * 80)
print('【ステップ6】1サイクルあたりの費用を計算')
print('=' * 80)
print(f'  サイクル内で{times:.0f}回投与')
print(f'  計算式: 1回費用 × 投与回数')
print(f'  1サイクル費用 = {total_cost}円 × {times:.0f}回 = {cost_per_cycle:.0f}円')

# ステップ7: 月額換算
cycle_days = l01_etp["cycle_days"]
monthly_cost = cost_per_cycle * (30.0 / cycle_days)

print('\n' + '=' * 80)
print('【ステップ7】月額（30日あたり）に換算')
print('=' * 80)
print(f'  1サイクル = {cycle_days:.0f}日')
print(f'  月額 = 30日分に換算')
print(f'  計算式: 1サイクル費用 × (30 ÷ サイクル日数)')
print(f'  月額費用 = {cost_per_cycle:.0f}円 × (30 ÷ {cycle_days:.0f}) = {cost_per_cycle:.0f} × {30.0 / cycle_days:.6f}')
print(f'  月額費用 = {monthly_cost:.2f}円')

# drug_wide.csvとの照合
drug_wide = pd.read_csv('drug_wide.csv')
l01_etp_calc = drug_wide[(drug_wide['regimen_id'] == 'L01') & 
                          (drug_wide['abbr'] == 'ETP') & 
                          (drug_wide['BSA'].round(3) == round(bsa, 3))].iloc[0]

print('\n' + '=' * 80)
print('【検証】drug_wide.csv の値と比較')
print('=' * 80)
print(f'  手計算の月額: {monthly_cost:.2f}円')
print(f'  CSV記載値: {l01_etp_calc["月額金額_先発"]:.2f}円')
print(f'  差分: {abs(monthly_cost - l01_etp_calc["月額金額_先発"]):.2f}円')
if abs(monthly_cost - l01_etp_calc["月額金額_先発"]) < 1.0:
    print(f'  ✓ 一致しています')
else:
    print(f'  ✗ 差異があります')
    print(f'\n  CSVの実際の組み合わせ: {l01_etp_calc["combo_先発"]}')
    print(f'  CSVの1回費用: {l01_etp_calc["1回_先発"]:.0f}円')

print('\n' + '=' * 80)
print('【まとめ】ETP先発品の計算フロー')
print('=' * 80)
print(f'  ① 投与量: {dose_value} mg/m² × BSA {bsa} = {dose_needed:.1f}mg')
print(f'  ② 最適バイアル: {combo} (費用: {total_cost}円)')
print(f'  ③ 1サイクル: {total_cost}円 × {times:.0f}回 = {cost_per_cycle:.0f}円')
print(f'  ④ 月額換算: {cost_per_cycle:.0f}円 × {30.0/cycle_days:.4f} = {monthly_cost:.2f}円')
print('=' * 80)
