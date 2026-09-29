import pandas as pd
from pathlib import  Path
from dangerous_factory_26_09_06 import chi2_test_for_factory
import glob
import os
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory")
factory_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory")
save_folder2=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\单因素分析")
saved_folder3=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\skipp_cols")
dangerous_factory_dfs={}
for factory_file in glob.glob(os.path.join(factory_base_dir,"*.csv")):
    name=os.path.splitext(os.path.basename(factory_file))[0]
    dangerous_factory_dfs[name]=pd.read_csv(factory_file)
ph_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\groups\acid_base groups")
ph_dfs=[]
ph_files=glob.glob(os.path.join(ph_base_dir,"*.csv"))
group_counter=1
for ph_file in ph_files:
    df=pd.read_csv(ph_file)
    if "normal" in os.path.basename(ph_file).lower():
        df["ph_group"] = 0
    else:
        df["ph_group"] = group_counter
        group_counter += 1
    ph_dfs.append(df)
ph_groups_df=pd.concat(ph_dfs,ignore_index=True)
ph_groups_df=ph_groups_df[["op_id","ph_group"]]
ph_groups_df.to_csv(save_folder/"ph_groups.csv",index=False)
print("文件已保存")
for fname,df in dangerous_factory_dfs.items():
    df=df.merge(ph_groups_df,on="op_id",how="left")
    df.rename(columns={"ph_group":"group"},inplace=True)
    dangerous_factory_dfs[fname]=df
all_ph_results=[]
all_ph_skipped=[]
for fname,df in dangerous_factory_dfs.items():
    print(f"{fname}")
    result, skipped_cols=chi2_test_for_factory(df)
    print(result.to_string(index=False))
    result["数据来源"]=fname
    skipped_cols["数据来源"] = fname
    all_ph_results.append(result)
    all_ph_skipped.append(skipped_cols)
    final_result=pd.concat(all_ph_results,ignore_index=True)
    final_skip = pd.concat(all_ph_skipped, ignore_index=True)
    final_result.to_csv(save_folder2/"ph_单因素（卡方）.csv",index=False)
    final_skip.to_csv(saved_folder3 / "ph_skipped.csv", index=False)
    print("ph_单因素（卡方）.csv已保存")
    print(f"ph_skipped.csv 已保存")