"""
错误值（超出硬边界值）删除，缩尾模块
目的：根据极值表将极值超过硬边界值的列进行错值(超出硬边界值)删除处理及缩尾
注：只处理weight，height两列，因经过上次最大/最小值表人工检查，weight和height2列有明显超过硬边界值，而其他数据在生理极限范围内故不进行错值删除处理，
至于缩尾处理，实验室和病房危险因素列并不处理，因为极端危险值（未超过硬边界）通常意味着危险状况，若处理会将有用信息删除
"""
import pandas as pd
from pathlib import Path
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
base_dir=Path(__file__).resolve().parents[2]
# 定义硬边界
hard_bounds={"height":(100,200),"weight":(12,300)}
save_folder=base_dir/"temp_data/temp_clean_dangerous_factory"
results_save_folder=base_dir/"results"/"error_clean_pgn"
save_folder.mkdir(parents=True,exist_ok=True)
results_save_folder.mkdir(parents=True,exist_ok=True)
def apply_hard_bounds(df,bounds):
    """
    对超过硬边界的极值进行处理
    将超过硬边界的值变为空值
    """
    df=df.copy()
    for col ,(lo,hi) in bounds.items():
        if col in df.columns:
            mask=(df[col]<lo)|(df[col]>hi)
            df.loc[mask,col]=np.nan
    return df
def apply_winsor(df,bounds):
    """
    删除空值后进行缩尾处理
    将超过对应百分比范围的值变为边界值
    """
    df=df.copy()
    for col,(lo,hi) in bounds.items():
        if col in df.columns:
            df[col]=df[col].clip(lower=lo,upper=hi)
    return df
# 将超过硬边界的值变为空
for dangerous_factory_path in base_dir.glob("temp_data/temp_clean_dangerous_factory/*.csv"):
    if 'total' in dangerous_factory_path.stem:
        df=pd.read_csv(dangerous_factory_path)
        df=apply_hard_bounds(df,hard_bounds)
        df.to_csv(save_folder/f"{dangerous_factory_path.stem}_clean_error_value.csv",index=False)
        print(f"{dangerous_factory_path.stem}_clean_error_value.csv saved")
# 进行缩尾处理（边界：0.01-0.99）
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
# 将处理前后进行箱图对比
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



