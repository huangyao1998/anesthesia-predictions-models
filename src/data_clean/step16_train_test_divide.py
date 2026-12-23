"""
训练集和测试集划分模块
目的：在危险因素清洗前按照8:2划分训练集和测试集，保证测试集不会泄露到训练集同时保证补差等方法的一致性

"""
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
base_dir=Path(__file__).resolve().parents[2]
save_folder=base_dir/"temp_data/temp_divide_group/temp_total_group"
save_folder.mkdir(parents=True,exist_ok=True)
def groups_label(dfs,name,save_folder,concat_save_folder,concat_name):
    """
    给每个类别（术中血压，术中血气，术中自主呼吸组，术中无自主呼吸，术后状态）的不同分组一个编号，以便之后分层8:2划分训练集和测试集
    """
    group_counter=0
    out_dfs=[]
    for df in dfs:
        df["group"] = group_counter
        group_counter += 1
        df.to_csv(save_folder / f"{name}.csv",index=False)
        out_dfs.append(df)
    groups_df=pd.concat(out_dfs)
    groups_df.to_csv(concat_save_folder / f"{concat_name}_groups.csv",index=False)
# 术中血压各分组编号
mbp_dfs=[]
for mbp_df_path in base_dir.glob(f"temp_data/temp_divide_group/temp_mbp_groups/*.csv"):
    if "01_mbp" in mbp_df_path.name:
        df = pd.read_csv(mbp_df_path)
        mbp_dfs.append(df)
        mbp_name=mbp_df_path.stem
        mbp_save_folder=base_dir/"temp_data/temp_divide_group/temp_mbp_groups"
        mbp_groups=groups_label(mbp_dfs,mbp_name,mbp_save_folder,save_folder,concat_name='mbp')
print("mbp_groups已保存")
# 术中自主呼吸各分组编号
have_R_dfs=[]
for have_R_df_path in base_dir.glob(f"temp_data/temp_divide_group/temp_R_groups/*.csv"):
    if "02_have" in have_R_df_path.name:
        df = pd.read_csv(have_R_df_path)
        have_R_dfs.append(df)
        have_R_name=have_R_df_path.stem
        have_R_save_folder=base_dir/"temp_data/temp_divide_group/temp_R_groups"
        have_R_groups=groups_label(have_R_dfs,have_R_name,have_R_save_folder,save_folder,concat_name='have_R')
print("have_R_groups已保存")
# 术中无自主呼吸各分组编号
no_R_dfs=[]
for no_R_df_path in base_dir.glob(f"temp_data/temp_divide_group/temp_R_groups/*.csv"):
    if "02_no" in no_R_df_path.name:
        df = pd.read_csv(no_R_df_path)
        no_R_dfs.append(df)
        no_R_name=no_R_df_path.stem
        no_R_save_folder=base_dir/"temp_data/temp_divide_group/temp_R_groups"
        no_R_groups=groups_label(no_R_dfs,no_R_name,no_R_save_folder,save_folder,concat_name='no_R')
print("no_R_groups已保存")
# 术中血气各分组编号
ph_dfs=[]
for ph_df_path in base_dir.glob(f"temp_data/temp_divide_group/temp_ph_groups/*.csv"):
    if "ph" in ph_df_path.name:
        df = pd.read_csv(ph_df_path)
        ph_dfs.append(df)
        ph_name=ph_df_path.stem
        ph_save_folder=base_dir/"temp_data/temp_divide_group/temp_ph_groups"
        ph_groups=groups_label(ph_dfs,ph_name,ph_save_folder,save_folder,concat_name='ph')
print("ph_groups已保存")
# 术后安全性，是否疼痛，是否循环不稳，是否消化不良分组
cycle_dfs=[]
pain_dfs=[]
digest_dfs=[]
safety_dfs=[]
for safe_df_path in base_dir.glob(f"temp_data/temp_divide_group/temp_safe_groups/*.csv"):
    if "safety" in safe_df_path.name:
        df = pd.read_csv(safe_df_path)
        safety_dfs.append(df)
        safe_name = safe_df_path.stem
        safe_save_folder = base_dir / "temp_data/temp_divide_group/temp_safe_groups"
        safety_groups = groups_label(safety_dfs, safe_name, safe_save_folder, save_folder, concat_name='safety')
print("safety_groups已保存")
for safe_df_path in base_dir.glob(f"temp_data/temp_divide_group/temp_safe_groups/*.csv"):
    if "cycle" in safe_df_path.name:
        df = pd.read_csv(safe_df_path)
        cycle_dfs.append(df)
        safe_name=safe_df_path.stem
        safe_save_folder=base_dir/"temp_data/temp_divide_group/temp_safe_groups"
        cycle_groups=groups_label(cycle_dfs,safe_name,safe_save_folder,save_folder,concat_name='cycle')
print("cycle_groups已保存")
for safe_df_path in base_dir.glob(f"temp_data/temp_divide_group/temp_safe_groups/*.csv"):
    if "pain" in safe_df_path.name:
        df = pd.read_csv(safe_df_path)
        pain_dfs.append(df)
        safe_name=safe_df_path.stem
        safe_save_folder=base_dir/"temp_data/temp_divide_group/temp_safe_groups"
        pain_groups=groups_label(pain_dfs,safe_name,safe_save_folder,save_folder,concat_name='pain')
print("pain_groups已保存")
for safe_df_path in base_dir.glob(f"temp_data/temp_divide_group/temp_safe_groups/*.csv"):
    if "digest" in safe_df_path.name:
        df = pd.read_csv(safe_df_path)
        digest_dfs.append(df)
        safe_name = safe_df_path.stem
        safe_save_folder = base_dir / "temp_data/temp_divide_group/temp_safe_groups"
        digest_groups = groups_label(digest_dfs, safe_name, safe_save_folder, save_folder, concat_name='digest')
print("digest_groups已保存")
# 分层8:2划分训练集和测试集
for group_df_path in base_dir.glob(f"temp_data/temp_divide_group/temp_total_group/*.csv"):
    df = pd.read_csv(group_df_path)
    group_col = df.columns[1]
    tranin_df, test_df = train_test_split(df, test_size=0.2, stratify=df[group_col], random_state=42)
    tranin_df.to_csv(save_folder / f'{group_df_path.stem}_train.csv', index=False)
    test_df.to_csv(save_folder / f'{group_df_path.stem}_test.csv', index=False)
    print(f"{group_df_path.stem} :tranin：{len(tranin_df)}/test:{len(test_df)}")



