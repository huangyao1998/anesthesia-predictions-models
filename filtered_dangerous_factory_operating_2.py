import pandas as pd
import os
from pathlib import Path
from functools import reduce
def filtered_dangerous_factory(dfs):
    common_features=reduce(lambda x,y: x&y,[set(df['feature']) for df in dfs])
    dfs_common=[df[df['feature'].isin(common_features)]for df in  dfs]
    return pd.concat(dfs_common, ignore_index=True)[['feature']].drop_duplicates()
ca_L1_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\operating\ca_group\ca_L1_group")
ca_files_branch_L1=ca_L1_base_dir.glob(os.path.join("*_branch*.csv"))
ca_dfs_branch_L1=[]
for ca_file in ca_files_branch_L1:
    df=pd.read_csv(ca_file)
    ca_dfs_branch_L1.append(df)
ca_L1_branch_df=filtered_dangerous_factory(ca_dfs_branch_L1)
ca_L1_branch_df.to_csv(ca_L1_base_dir / 'ca_L1_feature_branch.csv', index=False)
print('ca_L1_branch文件已保存')
ca_files_total_L1=ca_L1_base_dir.glob(os.path.join("*_total*.csv"))
ca_dfs_total_L1=[]
for ca_file in ca_files_total_L1:
    df=pd.read_csv(ca_file)
    ca_dfs_total_L1.append(df)
ca_L1_total_df=filtered_dangerous_factory(ca_dfs_total_L1)
ca_L1_total_df.to_csv(ca_L1_base_dir / 'ca_L1_feature_total.csv', index=False)
print('ca_L1_total文件已保存')
ca_L2_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\operating\ca_group\ca_L2_group")
ca_files_L2=ca_L2_base_dir.glob(os.path.join("*_branch*.csv"))
ca_dfs_L2=[]
for ca_file in ca_files_L2:
    df=pd.read_csv(ca_file)
    ca_dfs_L2.append(df)
ca_L2_branch_df=filtered_dangerous_factory(ca_dfs_L2)
ca_L2_branch_df.to_csv(ca_L2_base_dir / 'ca_L2_feature_branch.csv', index=False)
print('ca_L2_branch文件已保存')
ca_files_total_L2=ca_L2_base_dir.glob(os.path.join("*_total*.csv"))
ca_dfs_total_L2=[]
for ca_file in ca_files_total_L2:
    df=pd.read_csv(ca_file)
    ca_dfs_total_L2.append(df)
ca_L2_total_df=filtered_dangerous_factory(ca_dfs_total_L2)
ca_L2_total_df.to_csv(ca_L2_base_dir / 'ca_L2_feature_total.csv', index=False)
print('ca_L2_total文件已保存')
glu_L1_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\operating\glu_group\glu_L1_group")
glu_files_branch_L1=glu_L1_base_dir.glob(os.path.join("*_branch*.csv"))
glu_dfs_branch_L1=[]
for glu_file in glu_files_branch_L1:
    df=pd.read_csv(glu_file)
    glu_dfs_branch_L1.append(df)
glu_L1_branch_df=filtered_dangerous_factory(glu_dfs_branch_L1)
glu_L1_branch_df.to_csv(glu_L1_base_dir / 'glu_L1_feature_branch.csv', index=False)
print('glu_L1_branch文件已保存')
glu_files_total_L1=glu_L1_base_dir.glob(os.path.join("*_total*.csv"))
glu_dfs_total_L1=[]
for glu_file in glu_files_total_L1:
    df=pd.read_csv(glu_file)
    glu_dfs_total_L1.append(df)
glu_L1_total_df=filtered_dangerous_factory(glu_dfs_total_L1)
glu_L1_total_df.to_csv(glu_L1_base_dir / 'glu_L1_feature_total.csv', index=False)
print('glu_L1_total文件已保存')
glu_L2_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\operating\glu_group\glu_L2_group")
glu_files_branch_L2=glu_L2_base_dir.glob(os.path.join("*_branch*.csv"))
glu_dfs_branch_L2=[]
for glu_file in glu_files_branch_L2:
    df=pd.read_csv(glu_file)
    glu_dfs_branch_L2.append(df)
glu_L2_branch_df=filtered_dangerous_factory(glu_dfs_branch_L2)
glu_L2_branch_df.to_csv(glu_L2_base_dir / 'glu_L2_feature_branch.csv', index=False)
print('glu_L2_branch文件已保存')
glu_files_total_L2=glu_L2_base_dir.glob(os.path.join("*_total*.csv"))
glu_dfs_total_L2=[]
for glu_file in glu_files_total_L2:
    df=pd.read_csv(glu_file)
    glu_dfs_total_L2.append(df)
glu_L2_total_df=filtered_dangerous_factory(glu_dfs_total_L2)
glu_L2_total_df.to_csv(glu_L2_base_dir / 'glu_L2_feature_total.csv', index=False)
print('glu_L2_total文件已保存')
k_L1_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\operating\k_group\k_L1_group")
k_files_branch_L1=k_L1_base_dir.glob(os.path.join("*_branch*.csv"))
k_dfs_branch_L1=[]
for k_file in k_files_branch_L1:
    df=pd.read_csv(k_file)
    k_dfs_branch_L1.append(df)
k_L1_branch_df=filtered_dangerous_factory(k_dfs_branch_L1)
k_L1_branch_df.to_csv(k_L1_base_dir / 'k_L1_feature_branch.csv', index=False)
print('k_L1_branch文件已保存')
k_files_total_L1=k_L1_base_dir.glob(os.path.join("*_total*.csv"))
k_dfs_total_L1=[]
for k_file in k_files_total_L1:
    df=pd.read_csv(k_file)
    k_dfs_total_L1.append(df)
k_L1_total_df=filtered_dangerous_factory(k_dfs_total_L1)
k_L1_total_df.to_csv(k_L1_base_dir / 'k_L1_feature_total.csv', index=False)
print('k_L1_total文件已保存')
k_L2_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\operating\k_group\k_L2_group")
k_files_branch_L2=k_L2_base_dir.glob(os.path.join("*_branch*.csv"))
k_dfs_branch_L2=[]
for k_file in k_files_branch_L2:
    df=pd.read_csv(k_file)
    k_dfs_branch_L2.append(df)
k_L2_branch_df=filtered_dangerous_factory(k_dfs_branch_L2)
k_L2_branch_df.to_csv(k_L2_base_dir / 'k_L2_feature_branch.csv', index=False)
print('k_L2_branch文件已保存')
k_files_total_L2=k_L2_base_dir.glob(os.path.join("*_total*.csv"))
k_dfs_total_L2=[]
for k_file in k_files_total_L2:
    df=pd.read_csv(k_file)
    k_dfs_total_L2.append(df)
k_L2_total_df=filtered_dangerous_factory(k_dfs_total_L2)
k_L2_total_df.to_csv(k_L2_base_dir / 'k_L2_feature_total.csv', index=False)
print('k_L2_total文件已保存')
lac_L1_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\operating\lac_group\lac_L1_group")
lac_files_branch_L1=lac_L1_base_dir.glob(os.path.join("*_branch*.csv"))
lac_dfs_branch_L1=[]
for lac_file in lac_files_branch_L1:
    df=pd.read_csv(lac_file)
    lac_dfs_branch_L1.append(df)
lac_L1_branch_df=filtered_dangerous_factory(lac_dfs_branch_L1)
lac_L1_branch_df.to_csv(lac_L1_base_dir / 'lac_L1_feature_branch.csv', index=False)
print('lac_L1_branch文件已保存')
lac_files_total_L1=lac_L1_base_dir.glob(os.path.join("*_total*.csv"))
lac_dfs_total_L1=[]
for lac_file in lac_files_total_L1:
    df=pd.read_csv(lac_file)
    lac_dfs_total_L1.append(df)
lac_L1_total_df=filtered_dangerous_factory(lac_dfs_total_L1)
lac_L1_total_df.to_csv(lac_L1_base_dir / 'lac_L1_feature_total.csv', index=False)
print('lac_L1_total文件已保存')
lac_L2_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\operating\lac_group\lac_L2_group")
lac_files_branch_L2=lac_L2_base_dir.glob(os.path.join("*_branch*.csv"))
lac_dfs_branch_L2=[]
for lac_file in lac_files_branch_L2:
    df=pd.read_csv(lac_file)
    lac_dfs_branch_L2.append(df)
lac_L2_branch_df=filtered_dangerous_factory(lac_dfs_branch_L2)
lac_L2_branch_df.to_csv(lac_L2_base_dir / 'lac_L2_feature_branch.csv', index=False)
print('lac_L2_branch文件已保存')
lac_files_total_L2=lac_L2_base_dir.glob(os.path.join("*_total*.csv"))
lac_dfs_total_L2=[]
for lac_file in lac_files_total_L2:
    df=pd.read_csv(lac_file)
    lac_dfs_total_L2.append(df)
lac_L2_total_df=filtered_dangerous_factory(lac_dfs_total_L2)
lac_L2_total_df.to_csv(lac_L2_base_dir / 'lac_L2_feature_total.csv', index=False)
print('lac_L2_total文件已保存')
for i in [1,2,3,4]:
    mbp_base_dir=Path(fr"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\operating\mbp_group\mbp_0_vs_{i}")
    mbp_files_branch=mbp_base_dir.glob(os.path.join("*_branch*.csv"))
    mbp_dfs_branch=[]
    for mbp_file in mbp_files_branch:
        df=pd.read_csv(mbp_file)
        mbp_dfs_branch.append(df)
    mbp_branch_df=filtered_dangerous_factory(mbp_dfs_branch)
    mbp_branch_df.to_csv(mbp_base_dir / f'mbp_0vs{i}_branch.csv', index=False)
    print( f'mbp_0vs{i}_feature_branch文件已保存')
    mbp_files_total=mbp_base_dir.glob(os.path.join("*_total*.csv"))
    mbp_dfs_total=[]
    for mbp_file in mbp_files_total:
        df=pd.read_csv(mbp_file)
        mbp_dfs_total.append(df)
    mbp_dfs_total=filtered_dangerous_factory(mbp_dfs_total)
    mbp_dfs_total.to_csv(mbp_base_dir /  f'mbp_0vs{i}_feature_total.csv', index=False)
    print( f'mbp_0vs{i}_total文件已保存')
