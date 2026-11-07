import pandas as pd
import os
from pathlib import Path
from functools import reduce
def filtered_dangerous_factory(dfs):
    common_features=reduce(lambda x,y: x&y,[set(df['feature']) for df in dfs])
    dfs_common=[df[df['feature'].isin(common_features)]for df in  dfs]
    return pd.concat(dfs_common, ignore_index=True)[['feature']].drop_duplicates()
for fname in ['digest_group','pain_group','safe_group','spirit_group','unsafe_group','R_group','vomit_group']:
    base_dir = Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\after_operate")
    for group_base_dir in base_dir.glob(os.path.join(f"{fname}")):
        group_branch= group_base_dir.glob(os.path.join("*_branch*.csv"))
        group_total=group_base_dir.glob(os.path.join("*_total*.csv"))
        group_branch_dfs=[]
        group_total_dfs=[]
        for group in group_branch:
            df=pd.read_csv(group)
            group_branch_dfs.append(df)
        group_branch_df=filtered_dangerous_factory(group_branch_dfs)
        group_branch_df.to_csv(group_base_dir/f"{fname}_group_feature_branch_df.csv",index=False)
        print(f'{fname}_group_branch_df已保存')
        for group in group_total:
            df = pd.read_csv(group)
            group_total_dfs.append(df)
        group_total_df = filtered_dangerous_factory(group_total_dfs)
        group_total_df.to_csv(group_base_dir / f"{fname}_group_feature_total_df.csv", index=False)
        print(f'{fname}_group_total_df已保存')

