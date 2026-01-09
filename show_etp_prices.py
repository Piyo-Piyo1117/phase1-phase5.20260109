import pandas as pd

dp = pd.read_csv('drugs_prices.csv')
etp = dp[dp['abbr'] == 'ETP'].copy()

print('=' * 80)
print('ETP 先発品（originator）')
print('=' * 80)
etp_orig = etp[etp['brand_or_generic'] == 'originator'].sort_values('strength')
for _, row in etp_orig.iterrows():
    print(f"{row['strength']:>6}{row['strength_unit']:<4} {row['price_yen']:>6}円  {row['brand_name']:<20} ({row['maker']})")

print('\n' + '=' * 80)
print('ETP 後発品（generic）')
print('=' * 80)
etp_gen = etp[etp['brand_or_generic'] == 'generic'].sort_values('strength')
for _, row in etp_gen.iterrows():
    print(f"{row['strength']:>6}{row['strength_unit']:<4} {row['price_yen']:>6}円  {row['brand_name']:<20} ({row['maker']})")

print('\n' + '=' * 80)
print('L01 ETP で使用されているバイアル構成（BSA=1.596）')
print('=' * 80)
dw = pd.read_csv('drug_wide.csv')
l01_etp = dw[(dw['regimen_id'] == 'L01') & (dw['abbr'] == 'ETP') & (dw['BSA'].round(3) == 1.596)]
if len(l01_etp) > 0:
    row = l01_etp.iloc[0]
    print(f'投与量: {row["calculated_dose_1回"]:.1f}mg')
    print(f'先発バイアル構成: {row["combo_先発"]}')
    print(f'先発1回費用: {row["1回_先発"]:.0f}円')
    print(f'先発月額: {row["月額金額_先発"]:.2f}円')
    print(f'\n後発バイアル構成: {row["combo_後発"]}')
    print(f'後発1回費用: {row["1回_後発"]:.0f}円')
    print(f'後発月額: {row["月額金額_後発"]:.2f}円')
    
    print(f'\nHTMLで24,866円になるためには:')
    target = 24866
    required_per_admin = target / (3 * 30 / 21)
    print(f'  必要な1回費用: {target} ÷ (3 × 30/21) = {required_per_admin:.0f}円')
    print(f'  実際の後発1回費用: {row["1回_後発"]:.0f}円')
    print(f'  後発を3回×30/21した場合: {row["1回_後発"] * 3 * 30 / 21:.2f}円')
