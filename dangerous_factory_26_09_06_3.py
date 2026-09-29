import pandas as pd
from pathlib import  Path
from scipy.stats import chi2_contingency
import glob
import os
from dangerous_factory_26_09_06 import chi2_test_for_factory
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory")
factory_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory")
save_folder2=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\单因素分析")
saved_folder3=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\skipp_cols")
dangerous_factory_dfs={}
for factory_file in glob.glob(os.path.join(factory_base_dir,"*.csv")):
    name=os.path.splitext(os.path.basename(factory_file))[0]
    dangerous_factory_dfs[name]=pd.read_csv(factory_file)
ca_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\groups\ca_groups")
ca_dfs=[]
group_counter=1
ca_files=glob.glob(os.path.join(ca_base_dir,"*.csv"))
for ca_file in ca_files:
    df=pd.read_csv(ca_file)
    if "normal" in os.path.basename(ca_file).lower():
        df["ca_group"] = 0
    else:
        df["ca_group"] = group_counter
        group_counter += 1
    ca_dfs.append(df)
ca_groups_df=pd.concat(ca_dfs,ignore_index=True)
ca_groups_df=ca_groups_df[["op_id","ca_group"]]
ca_groups_df.to_csv(save_folder/"ca_groups.csv",index=False)
print("文件已保存")
for fname,df in dangerous_factory_dfs.items():
    df=df.merge(ca_groups_df,on="op_id",how="left")
    df.rename(columns={"ca_group":"group"},inplace=True)
    dangerous_factory_dfs[fname]=df
all_ca_results=[]
all_ca_skipped=[]
for fname,df in dangerous_factory_dfs.items():
    print(f"{fname}")
    result, skipped_cols=chi2_test_for_factory(df)
    print(result.to_string(index=False))
    result["数据来源"]=fname
    skipped_cols["数据来源"] = fname
    all_ca_results.append(result)
    all_ca_skipped.append(skipped_cols)
    final_result=pd.concat(all_ca_results,ignore_index=True)
    final_skip = pd.concat(all_ca_skipped, ignore_index=True)
    final_result.to_csv(save_folder2/"ca_单因素（卡方）.csv",index=False)
    final_skip.to_csv(saved_folder3 / "ca_skipped.csv", index=False)
    print("ca_单因素（卡方）.csv 已保存")
    print(f"ca_skipped.csv 已保存")