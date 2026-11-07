import pandas as pd
from pathlib import  Path
from scipy.stats import chi2_contingency
import glob
import os
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory")
factory_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory")
save_folder2=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\单因素分析")
save_folder3=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\skipp_cols")
def chi2_test_for_factory(df, factory_cols=None, group_col="group"):
    if factory_cols is None:
        factory_cols = [col for col in df.columns if "label" in str(col)]
    results = []
    skipped_cols = []
    for col in factory_cols:
        temp_df = df[[col, group_col]].dropna()
        cross_tab = pd.crosstab(temp_df[col], temp_df[group_col])
        if cross_tab.shape[0] < 2 or cross_tab.shape[1] < 2:
            print(f"warning:{col}的交叉表维度不足，跳过")
            skipped_cols.append({"跳过的变量": col})
            continue
        chi2, p, dof, expected = chi2_contingency(cross_tab)
        n = cross_tab.sum().sum()
        cramer_v = (chi2 / (n * (min(cross_tab.shape) - 1))) ** 0.5
        results.append({"变量": col, "有效变量": n, "卡方值": chi2, "自由度": dof, "P值": p, "Cramer_v": cramer_v})
    result_df = pd.DataFrame(results)
    skipped_df = pd.DataFrame(skipped_cols)
    return result_df,skipped_df
dangerous_factory_dfs={}
for factory_file in glob.glob(os.path.join(factory_base_dir,"*.csv")):
    name=os.path.splitext(os.path.basename(factory_file))[0]
    dangerous_factory_dfs[name]=pd.read_csv(factory_file)
all_R_results = []
all_R_skipped=[]
R_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\groups\respiratory groups")
R_dfs=[]
R_files=glob.glob(os.path.join(R_base_dir,"*.csv"))
group_counter=1
for R_file in R_files:
    df=pd.read_csv(R_file)
    if "normal" in os.path.basename(R_file).lower():
        df["R_group"]=0
    else:
        df["R_group"]=group_counter
        group_counter+=1
    R_dfs.append(df)
R_groups_df=pd.concat(R_dfs,ignore_index=True)
R_groups_df=R_groups_df[["op_id","R_group"]]
R_groups_df.to_csv(save_folder/"R_groups.csv",index=False)
print("文件已保存")
for fname,df in dangerous_factory_dfs.items():
    df=df.merge(R_groups_df,on="op_id",how="left")
    df.rename(columns={"R_group":"group"},inplace=True)
    dangerous_factory_dfs[fname]=df
for fname,df in dangerous_factory_dfs.items():
    print(f"{fname}")
    result, skipped_cols=chi2_test_for_factory(df)
    print(result.to_string(index=False))
    result["数据来源"]=fname
    skipped_cols["数据来源"] = fname
    all_R_results.append(result)
    all_R_skipped.append(skipped_cols)
    final_result=pd.concat(all_R_results,ignore_index=True)
    final_skip = pd.concat(all_R_skipped, ignore_index=True)
    final_result.to_csv(save_folder2/"respiratory_单因素（卡方）.csv",index=False)
    final_skip.to_csv(save_folder3 / "respiratory_skipped.csv", index=False)
    print(f"respiratory_单因素（卡方）.csv已保存")
    print(f"respiratory_skipped.csv 已保存")
