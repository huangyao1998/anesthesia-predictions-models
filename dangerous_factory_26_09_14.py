import pandas as pd
from pathlib import Path
total_df_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\total\total_factory_dangerous.csv")
total_df=pd.read_csv(total_df_path)
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\total")
factory_cols=[col for col in total_df.columns if "label" in str(col)]
group_cols=[col for col in total_df.columns if "group" in str(col)]
drop_na_groups=["mbp_group","R_group"]
result={}
for group in group_cols:
    if group in drop_na_groups:
        sub=total_df[total_df[group].notna()]
    else:
        sub=total_df
        if sub[group].isna().any():
            fill_val=sub[group].max()+1
            sub[group]=sub[group].fillna(fill_val)
    result=sub[["op_id"]+[group]+factory_cols].copy()
    result.to_csv(save_folder/f"{group}_dangerous_factory_df.csv",index=False)
    print(f"{group}_dangerous_factory_df.csv 已保存")