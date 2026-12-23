"""

"""
import pandas as pd
from pathlib import Path
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
base_dir=Path(__file__).resolve().parents[2]
hard_bounds={"height":(100,200),"weight":(12,300)}
save_folder=base_dir/"temp_data/temp_clean_dangerous_factory"
results_save_folder=base_dir/"results"/"error_clean_pgn"
save_folder.mkdir(parents=True,exist_ok=True)
results_save_folder.mkdir(parents=True,exist_ok=True)
def apply_hard_bounds(df,bounds):
    df=df.copy()
    for col ,(lo,hi) in bounds.items():
        if col in df.columns:
            mask=(df[col]<lo)|(df[col]>hi)
            df.loc[mask,col]=np.nan
    return df
def apply_winsor(df,bounds):
    df=df.copy()
    for col,(lo,hi) in bounds.items():
        if col in df.columns:
            df[col]=df[col].clip(lower=lo,upper=hi)
    return df
for dangerous_factory_path in base_dir.glob("temp_data/temp_clean_dangerous_factory/*.csv"):
    if 'total' in dangerous_factory_path.stem:
        df=pd.read_csv(dangerous_factory_path)
        df=apply_hard_bounds(df,hard_bounds)
        df.to_csv(save_folder/f"{dangerous_factory_path.stem}_clean_error_value.csv",index=False)
        print(f"{dangerous_factory_path.stem}_clean_error_value.csv saved")
indicator_cols=["height","weight"]
bounds = {}
for dangerous_factory_path in base_dir.glob("temp_data/temp_clean_dangerous_factory/*.csv"):
    if 'clean_error_value' in dangerous_factory_path.stem:
        df=pd.read_csv(dangerous_factory_path)
        for col in indicator_cols:
            if col in df.columns:
                df[f"{col}_is_missing"]=df[col].isna().astype(int)
        winsor_cols=["height","weight"]
        lower_Q,upper_Q=0.01,0.99
        for col in winsor_cols:
            if col in df.columns:
                s=df[col].dropna()
                if len(s)>0:
                    bounds[col]=(s.quantile(lower_Q),s.quantile(upper_Q))
        df=apply_winsor(df,bounds)
        df.to_csv(save_folder/f"{dangerous_factory_path.stem}.csv",index=False)
        print(f"{dangerous_factory_path.stem}.csv saved")
def plot_clean(col,df,results_save_path,status,name):
    fig,ax=plt.subplots(nrows=1,ncols=1,figsize=(5,4))
    sns.boxplot(y=df[col].dropna(),ax=ax)
    if status == "before":
        ax.set_title(f"{col}_before_clean_error_value")
    else:
        ax.set_title(f"{col}_after_clean_error_value")
    plt.tight_layout()
    plt.savefig(results_save_path/f"{name}_{col}_{status}.png",dpi=300)
    print("图片已保存")
    plt.close()
for dangerous_factory_path in base_dir.glob("temp_data/temp_clean_dangerous_factory/*.csv"):
    if 'total' in dangerous_factory_path.stem and 'clean_error_value' in dangerous_factory_path.stem:
        df=pd.read_csv(dangerous_factory_path)
        name=dangerous_factory_path.stem
        plot_clean("height",df,results_save_folder,"after",name)
        plot_clean("weight",df,results_save_folder,"after",name)
    if 'total' in dangerous_factory_path.stem and 'clean_error_value'  not in dangerous_factory_path.stem:
        df=pd.read_csv(dangerous_factory_path)
        name=dangerous_factory_path.stem
        plot_clean("height", df, results_save_folder,"before",name)
        plot_clean("weight", df, results_save_folder,"before",name)



