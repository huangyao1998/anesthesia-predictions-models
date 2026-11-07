import pandas as pd
from pathlib import Path
import os
import glob
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\total")
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\lasso")
files=glob.glob(os.path.join(base_dir,"*group*.csv"))
for file in files:
    file_name=os.path.splitext(os.path.basename(file))[0]
    df=pd.read_csv(file)
    factory_cols = [col for col in df.columns if "label" in str(col)]
    all_tabs=[]
    for col in factory_cols:
        n_missing=df[col].isna().sum()
        missing_rate=df[col].isna().mean()
        print(f"{file_name}_{col}: {n_missing} / {missing_rate:.2%}")
        if missing_rate <0.5:
            df[col]=df[col].fillna(df[col].max()+1)
            df.to_csv(os.path.join(save_folder,f"{file_name}_filled.csv"),index=False)
        else:
            tab=pd.crosstab(df.iloc[:,1],df[col].isna(),margins=True).rename(columns={False:"不缺失",True:'缺失'})
            tab['缺失占比']=(tab['缺失']/tab['All']).round(2)
            tab=tab.reset_index()
            tab['factory']=col
            all_tabs.append(tab)
    if all_tabs:
        merged=pd.concat(all_tabs,ignore_index=True)
        cols=['factory']+[c for c in merged.columns if c!='factory']
        merged=merged[cols]
        merged.to_csv(os.path.join(save_folder,f"{file_name}_missing_crosstab.csv"),index=False)