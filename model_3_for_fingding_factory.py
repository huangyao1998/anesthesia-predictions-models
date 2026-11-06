from pathlib import Path
import pandas as pd
from collections import defaultdict
after_operate_root=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\after_operate\category')
operate_root=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\operating\category')
operate_save_folder=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia_models_3.0\operating')
after_operate_save_folder=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia_models_3.0\after_operate')
def pick_column(csv_file):
    name=csv_file.name.lower()
    if 'gini_merged' in name:
        return 'feature'
    elif 'lasso' in name:
        return 'indicator'
    elif 'perm'in name:
        return 'feature'
    else:
        return None
operate_groups=defaultdict(list)
for csv_file in operate_root.rglob('*.csv'):
        operate_groups[csv_file.parent].append(csv_file)
for folder,files in operate_groups.items():
    frames=[]
    for f in files:
        col=pick_column(f)
        if col is None:
            continue
        df=pd.read_csv(f)
        part=df[[col]].rename(columns={col:"feature"})
        frames.append(part)
        merged=pd.concat(frames,ignore_index=True)
        merged.drop_duplicates(subset='feature',keep='last',inplace=True)
        out=operate_save_folder/f'{folder.name}_dangerous_factory.csv'
        merged.to_csv(out,index=False)
after_operate_groups=defaultdict(list)
for csv_file in after_operate_root.rglob('*.csv'):
        after_operate_groups[csv_file.parent].append(csv_file)
for folder,files in after_operate_groups.items():
    frames=[]
    for f in files:
        col=pick_column(f)
        if col is None:
            continue
        df=pd.read_csv(f)
        part=df[[col]].rename(columns={col:"feature"})
        frames.append(part)
        merged=pd.concat(frames,ignore_index=True)
        merged.drop_duplicates(subset='feature',keep='last',inplace=True)
        out=after_operate_save_folder/f'{folder.name}_dangerous_factory.csv'
        merged.to_csv(out,index=False)
