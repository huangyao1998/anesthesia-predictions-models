import re
import pandas as pd
from pathlib import Path
import glob
import os
from functools import reduce
import numpy as np
save_folder=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory（after operate）\total_df')
total_df_path=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\total\total_factory_dangerous.csv')
total_df=pd.read_csv(total_df_path)
drop_cols=[col for col in total_df.columns if 'group' in col]
total_df_after_operation=total_df.drop(drop_cols,axis=1)
aux_group_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\groups（after operate）\auxiliary_group.csv")
aux_group=pd.read_csv(aux_group_path)
death_group_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\groups（after operate）\death_group.csv")
death_group=pd.read_csv(death_group_path)
icu_group_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\groups（after operate）\icu_group.csv")
icu_group=pd.read_csv(icu_group_path)
mews_unsafe_group_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\groups（after operate）\mews_unsafe_group.csv")
mews_unsafe_group=pd.read_csv(mews_unsafe_group_path)
groups=[aux_group,death_group,icu_group,mews_unsafe_group]
unsafe_group=pd.concat(groups)
recover_group_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\recover_quality\recover_quality_group.csv")
safe_group=pd.read_csv(recover_group_path)
factory_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory（after operate）\dangerous_factory")
factory_dfs=[]
factory_files=glob.glob(os.path.join(factory_base_dir,"*.csv"))
for factory_file in factory_files:
    df=pd.read_csv(factory_file)
    factory_cols=[col for col in df if 'label' in col]
    id_cols=[col for col in df if 'op_id' in col]
    factory_df=df[id_cols+factory_cols]
    factory_dfs.append(factory_df)
total_df=reduce(lambda left,right:pd.merge(left,right,on="op_id",how="outer"),factory_dfs)
print('文件已合并')
pattern=re.compile(r'^.*_label(_[^_]+)?$')
label_cols = [c for c in total_df.columns
              if pattern.fullmatch(c) and not c.endswith('_label_mean')]
to_drop = []
for label_col in label_cols:
    mean_col = f'{label_col}_mean'
    if mean_col not in total_df.columns:
        continue
    if total_df[label_col].equals(total_df[mean_col]):
        to_drop.append(mean_col)
total_df = total_df.drop(columns=to_drop)
print(f"total已删除的mean列：", to_drop)
judge_safety_L1_df=total_df.copy()
judge_safety_L1_df['safe_group']=np.select([judge_safety_L1_df['op_id'].isin(unsafe_group['op_id']),
                                              judge_safety_L1_df['op_id'].isin(safe_group['op_id'])],[0,1],
                                             default=-1)
judge_safety_L1_df=judge_safety_L1_df[judge_safety_L1_df['safe_group'].isin([0,1])]
judge_safety_L1_df.insert(1,'safe_group',judge_safety_L1_df.pop('safe_group'))
judge_safety_L1_df.to_csv(save_folder/'judge_safe_L1_df.csv',index=False)
print('L1文件已保存')
judge_unsafety_L2_df=total_df[total_df['op_id'].isin(unsafe_group['op_id'])]
judge_unsafety_L2_df['unsafe_group']=np.select([judge_unsafety_L2_df['op_id'].isin(aux_group['op_id']),
                                                judge_unsafety_L2_df['op_id'].isin(death_group['op_id']),
                                                judge_unsafety_L2_df['op_id'].isin(icu_group['op_id']),
                                                judge_unsafety_L2_df['op_id'].isin(mews_unsafe_group['op_id'])],
                                               [1,2,3,4])
judge_unsafety_L2_df.insert(1,'unsafe_group',judge_unsafety_L2_df.pop('unsafe_group'))
judge_unsafety_L2_df.to_csv(save_folder/'judge_unsafety_L2_df.csv',index=False)
print('L2文件已保存')
digest_dfs=[]
digest_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\recover_quality\digest")
digest_files=glob.glob(os.path.join(digest_base_dir,"*group.csv"))
for digest_file in digest_files:
    df=pd.read_csv(digest_file)
    if "no" in os.path.basename(digest_file).lower():
        df["digest_group"] = 0
    else:
        df["digest_group"] = 1
    digest_dfs.append(df)
judge_digest_groups=pd.concat(digest_dfs,ignore_index=True)
judge_digest_df=judge_digest_groups.merge(total_df,on='op_id',how='left')
judge_digest_df.to_csv(save_folder/'judge_digest_df.csv',index=False)
print('digest file is saved')
pain_dfs=[]
pain_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\recover_quality\pain")
pain_files=glob.glob(os.path.join(pain_base_dir,"*group.csv"))
for pain_file in pain_files:
    df=pd.read_csv(pain_file)
    if "no" in os.path.basename(pain_file).lower():
        df["pain_group"] = 0
    else:
        df["pain_group"] = 1
    pain_dfs.append(df)
judge_pain_groups=pd.concat(pain_dfs,ignore_index=True)
judge_pain_df=judge_pain_groups.merge(total_df,on='op_id',how='left')
judge_pain_df.to_csv(save_folder/'judge_pain_df.csv',index=False)
print('pain file is saved')
respiratory_dfs=[]
respiratory_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\recover_quality\respiratory")
respiratory_files=glob.glob(os.path.join(respiratory_base_dir,"*group.csv"))
for respiratory_file in respiratory_files:
    df=pd.read_csv(respiratory_file)
    if "no" in os.path.basename(respiratory_file).lower():
        df["respiratory_group"] = 0
    else:
        df["respiratory_group"] = 1
    respiratory_dfs.append(df)
judge_respiratory_groups=pd.concat(respiratory_dfs,ignore_index=True)
judge_respiratory_df=judge_respiratory_groups.merge(total_df,on='op_id',how='left')
judge_respiratory_df.to_csv(save_folder/'judge_respiratory_df.csv',index=False)
print('respiratory file is saved')
spirit_dfs=[]
spirit_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\recover_quality\spirit")
spirit_files=glob.glob(os.path.join(spirit_base_dir,"*group.csv"))
for spirit_file in spirit_files:
    df=pd.read_csv(spirit_file)
    if "no" in os.path.basename(spirit_file).lower():
        df["spirit_group"] = 0
    else:
        df["spirit_group"] = 1
    spirit_dfs.append(df)
judge_spirit_groups=pd.concat(spirit_dfs,ignore_index=True)
judge_spirit_df=judge_spirit_groups.merge(total_df,on='op_id',how='left')
judge_spirit_df.to_csv(save_folder/'judge_spirit_df.csv',index=False)
print('spirit file is saved')
vomit_dfs=[]
vomit_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\recover_quality\vomit")
vomit_files=glob.glob(os.path.join(vomit_base_dir,"*group.csv"))
for vomit_file in vomit_files:
    df=pd.read_csv(vomit_file)
    if "no" in os.path.basename(vomit_file).lower():
        df["vomit_group"] = 0
    else:
        df["vomit_group"] = 1
    vomit_dfs.append(df)
judge_vomit_groups=pd.concat(vomit_dfs,ignore_index=True)
judge_vomit_df=judge_vomit_groups.merge(total_df,on='op_id',how='left')
judge_vomit_df.to_csv(save_folder/'judge_vomit_df.csv',index=False)
print('vomit file is saved')