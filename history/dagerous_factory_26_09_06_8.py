import pandas as pd
from pathlib import  Path
from scipy.stats import chi2_contingency
import glob
import os
from dangerous_factory_26_09_06 import chi2_test_for_factory
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory")
factory_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory")
save_folder2=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\单因素分析")
dangerous_factory_dfs={}
for factory_file in glob.glob(os.path.join(factory_base_dir,"*.csv")):
    name=os.path.splitext(os.path.basename(factory_file))[0]
    dangerous_factory_dfs[name]=pd.read_csv(factory_file)
plt_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\groups\plt_groups")
plt_dfs=[]
plt_files=glob.glob(os.path.join(plt_base_dir,"*.csv"))
for plt_file in plt_files:
    df=pd.read_csv(plt_file)
    plt_dfs.append(df)
for i,df in enumerate(plt_dfs,start=1):
    df["group"]=i
plt_groups_df=pd.concat(plt_dfs,ignore_index=True)
plt_groups_df=plt_groups_df[["op_id","group"]]
plt_groups_df.to_csv(save_folder/"k_groups.csv",index=False)
print("文件已保存")
for fname,df in dangerous_factory_dfs.items():
    df=df.merge(plt_groups_df,on="op_id",how="left")
    dangerous_factory_dfs[fname]=df
all_plt_results=[]
for fname,df in dangerous_factory_dfs.items():
    print(f"{fname}")
    result=chi2_test_for_factory(df)
    print(result.to_string(index=False))
    result["数据来源"]=fname
    all_plt_results.append(result)
    final_result=pd.concat(all_plt_results,ignore_index=True)
    final_result.to_csv(save_folder2/"plt_单因素（卡方）.csv",index=False)
    print("plt_单因素（卡方）.csv 已保存")
