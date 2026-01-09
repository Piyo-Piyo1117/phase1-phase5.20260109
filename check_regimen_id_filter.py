import pandas as pd

dp = pd.read_csv('drugs_prices.csv')
print('drugs_prices.csv のカラム:')
print(dp.columns.tolist())

if 'regimen_id' in dp.columns:
    print('\n✓ regimen_id 列が存在します')
    
    # L01 ETPの規格を確認
    l01_etp = dp[(dp['regimen_id'] == 'L01') & (dp['abbr'] == 'ETP')]
    print(f'\nL01 ETPのレコード数: {len(l01_etp)}')
    
    print('\nL01 ETPで利用可能な規格（先発品）:')
    l01_etp_orig = l01_etp[l01_etp['brand_or_generic'] == 'originator']
    for strength in sorted(l01_etp_orig['strength'].unique()):
        prices = l01_etp_orig[l01_etp_orig['strength'] == strength]['price_yen'].unique()
        print(f'  {strength}mg: {prices}円')
    
    print('\nL01 ETPで利用可能な規格（後発品）:')
    l01_etp_gen = l01_etp[l01_etp['brand_or_generic'] == 'generic']
    for strength in sorted(l01_etp_gen['strength'].unique()):
        prices = l01_etp_gen[l01_etp_gen['strength'] == strength]['price_yen'].unique()
        print(f'  {strength}mg: {prices}円')
else:
    print('\n✗ regimen_id 列が存在しません')
    print('→ すべてのレジメンで全規格が使われています（これが問題の原因）')
