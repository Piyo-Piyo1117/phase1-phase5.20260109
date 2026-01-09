import pandas as pd

dw = pd.read_csv('drug_wide.csv')
l01_etp = dw[(dw['regimen_id'] == 'L01') & (dw['abbr'] == 'ETP')]

print(f'drug_wide.csvのカラム:')
print(dw.columns.tolist())

print(f'\nL01 ETPの最初の行:')
print(l01_etp.iloc[0])
