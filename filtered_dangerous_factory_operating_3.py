import pandas as pd
import os
from pathlib import Path
from functools import reduce
def filtered_dangerous_factory(dfs):
    common_features=reduce(lambda x,y: x&y,[set(df['feature']) for df in dfs])
    dfs_common=[df[df['feature'].isin(common_features)]for df in  dfs]
    return pd.concat(dfs_common, ignore_index=True)[['feature']].drop_duplicates()
ph_L1_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\operating\ph_group\ph_group_L1")
ph_files_branch_L1=ph_L1_base_dir.glob(os.path.join("*_branch*.csv"))
ph_dfs_branch_L1=[]
for ph_file in ph_files_branch_L1:
    df=pd.read_csv(ph_file)
    ph_dfs_branch_L1.append(df)
ph_L1_branch_df=filtered_dangerous_factory(ph_dfs_branch_L1)
ph_L1_branch_df.to_csv(ph_L1_base_dir / 'ph_L1_feature_branch.csv', index=False)
print('ph_L1_branch文件已保存')
ph_files_total_L1=ph_L1_base_dir.glob(os.path.join("*_total*.csv"))
ph_dfs_total_L1=[]
for ph_file in ph_files_total_L1:
    df=pd.read_csv(ph_file)
    ph_dfs_total_L1.append(df)
ph_L1_total_df=filtered_dangerous_factory(ph_dfs_total_L1)
ph_L1_total_df.to_csv(ph_L1_base_dir / 'ph_L1_feature_total.csv', index=False)
print('ph_L1_total文件已保存')
for i in [1,2,3,4,5,6]:
    ph_L2_base_dir=Path(rf"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\operating\ph_group\ph_group_L2_0vs{i}")
    ph_files_branch_L2=ph_L2_base_dir.glob(os.path.join("*_branch*.csv"))
    ph_dfs_L2=[]
    for ph_file in ph_files_branch_L2:
        df=pd.read_csv(ph_file)
        ph_dfs_L2.append(df)
    ph_L2_branch_df=filtered_dangerous_factory(ph_dfs_L2)
    ph_L2_branch_df.to_csv(ph_L2_base_dir / f'ph_L2_0vs{i}_feature_branch.csv', index=False)
    print(f'ph_L2_0vs{i}_branch文件已保存')
    ph_files_total_L2=ph_L2_base_dir.glob(os.path.join("*_total*.csv"))
    ph_dfs_total_L2=[]
    for ph_file in ph_files_total_L2:
        df=pd.read_csv(ph_file)
        ph_dfs_total_L2.append(df)
    ph_L2_total_df=filtered_dangerous_factory(ph_dfs_total_L2)
    ph_L2_total_df.to_csv(ph_L2_base_dir /f'ph_L2_0vs{i}_feature_total.csv', index=False)
    print(f'ph_L2_0vs{i}_total文件已保存')
R_ungeral_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\operating\R_group\R_group_ungeral")
R_ungeral_branch=R_ungeral_base_dir.glob(os.path.join("*_branch*.csv"))
R_ungeral_branch_dfs=[]
for R_ungeral_file in R_ungeral_branch:
    df=pd.read_csv(R_ungeral_file)
    R_ungeral_branch_dfs.append(df)
R_ungeral_branch_df=filtered_dangerous_factory(R_ungeral_branch_dfs)
R_ungeral_branch_df.to_csv(R_ungeral_base_dir / 'R_ungeral_feature_branch.csv', index=False)
print('R_ungeral_branch文件已保存')
R_ungeral_total=R_ungeral_base_dir.glob(os.path.join("*_total*.csv"))
R_ungeral_total_dfs=[]
for R_ungeral_file in R_ungeral_total:
    df=pd.read_csv(R_ungeral_file)
    R_ungeral_total_dfs.append(df)
R_ungeral_total_df=filtered_dangerous_factory(R_ungeral_total_dfs)
R_ungeral_total_df.to_csv(R_ungeral_base_dir / 'R_ungeral_feature_total.csv', index=False)
print('R_ungeral_total文件已保存')
for i in [1,2,3,4]:
    R_general_base_dir=Path(rf"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\operating\R_group\R_group_general\R_0vs{i}")
    R_general_branch=R_general_base_dir.glob(os.path.join("*_branch*.csv"))
    R_general_branch_dfs=[]
    for R_general_file in R_general_branch:
        df=pd.read_csv(R_general_file)
        R_general_branch_dfs.append(df)
    R_general_branch_df=filtered_dangerous_factory(R_general_branch_dfs)
    R_general_branch_df.to_csv(R_general_base_dir/ f'R_general_0vs{i}_feature_branch.csv', index=False)
    print('R_general_branch文件已保存')
    R_general_total=R_general_base_dir.glob(os.path.join("*_total*.csv"))
    R_general_total_dfs=[]
    for R_general_file in R_general_total:
        df=pd.read_csv(R_general_file)
        R_general_total_dfs.append(df)
    R_general_total_df=filtered_dangerous_factory(R_general_total_dfs)
    R_general_total_df.to_csv( R_general_base_dir /f'R_general_0vs{i}_feature_total.csv', index=False)
    print(f'R_general_0vs{i}_feature_total文件已保存')