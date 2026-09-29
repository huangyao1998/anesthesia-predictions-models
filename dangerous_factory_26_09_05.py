import pandas as pd
from pathlib import  Path
from scipy.stats import chi2_contingency
import os
import  glob
cycle_base_dir1=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\groups\cycle groups")
cycle_files=glob.glob(os.path.join(cycle_base_dir1,"*mbp*.csv"))
group_counter=2
cycle_dfs=[]
for cycle_file in cycle_files:
    df=pd.read_csv(cycle_file)
    if "normal" in os.path.basename(cycle_file).lower():
       if "hr" in os.path.basename(cycle_file).lower():
        df["mbp_group"] = 1
       else:
        df["mbp_group"] = 0
    else:
        df["mbp_group"] = group_counter
        group_counter += 1
    cycle_dfs.append(df)
mbp_groups_df=pd.concat(cycle_dfs,ignore_index=True)
mbp_groups_df=mbp_groups_df[["op_id","mbp_group"]]
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory")
mbp_groups_df.to_csv(save_folder/"mbp_groups.csv",index=False)
print("文件已保存")
base_dir_factory=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory")
lab_dangerous_factory_path=base_dir_factory/"lab_dangerous_factory.csv"
lab_mean_dangerous_factory_path=base_dir_factory/"lab_mean_dangerous_factory.csv"
operate_dangerous_factory_path=base_dir_factory/"operate_dangerous_factory.csv"
ward_vitals_dangerous_factory_path=base_dir_factory/"ward_vitals_dangerous_factory.csv"
ward_vitals_mean_dangerous_factory_path=base_dir_factory/"ward_vitals_mean_dangerous_factory.csv"
lab_dangerous_factory_df=pd.read_csv(lab_dangerous_factory_path)
lab_mean_dangerous_factory_df=pd.read_csv(lab_mean_dangerous_factory_path)
operate_dangerous_factory_df=pd.read_csv(operate_dangerous_factory_path)
ward_vitals_dangerous_factory_df=pd.read_csv(ward_vitals_dangerous_factory_path)
ward_vitals_mean_dangerous_factory_df=pd.read_csv(ward_vitals_mean_dangerous_factory_path)
dangerous_factory_dfs={"lab_mean_dangerous_factory_df":lab_mean_dangerous_factory_df,"lab_dangerous_factory_df":lab_dangerous_factory_df,
                      "operate_dangerous_factory_df":operate_dangerous_factory_df,"ward_vitals_mean_dangerous_factory_df":ward_vitals_mean_dangerous_factory_df,
                      "ward_vitals_dangerous_factory_df":ward_vitals_dangerous_factory_df}
for fname,df in dangerous_factory_dfs.items():
    df=df.merge(mbp_groups_df,on="op_id",how="left")
    dangerous_factory_dfs[fname]=df
def chi2_test_for_factors(df,factory_cols=None,group_col="mbp_group"):
    if factory_cols is None:
       factory_cols=[col for col in df.columns if "label" in str(col)]
    results=[]
    skipped_cols=[]
    for col in factory_cols:
        temp_df=df[[col,group_col]].dropna()
        cross_tab=pd.crosstab(temp_df[col],temp_df[group_col])
        if cross_tab.shape[0]<2 or cross_tab.shape[1]<2:
            print(f"warning:{col}的交叉表维度不足，跳过")
            skipped_cols.append({"跳过的变量":col})
            continue
        chi2,p,dof,expected=chi2_contingency(cross_tab)
        n=cross_tab.sum().sum()
        cramer_v=(chi2/(n*(min(cross_tab.shape)-1)))**0.5
        results.append({"变量":col,"有效变量":n,"卡方值":chi2,"自由度":dof,"P值":p,"Cramer_v":cramer_v})
    result_df=pd.DataFrame(results)
    skipped_df=pd.DataFrame(skipped_cols)
    return result_df,skipped_df
all_results=[]
all_skipped=[]
save_folder2=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\单因素分析")
save_folder3=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\skipp_cols")
for fname,df in dangerous_factory_dfs.items():
    print(f"{fname}")
    result,skipped_cols=chi2_test_for_factors(df)
    print(result.to_string(index=False))
    result["数据来源"]=fname
    skipped_cols["数据来源"]=fname
    all_results.append(result)
    all_skipped.append(skipped_cols)
    final_result=pd.concat(all_results,ignore_index=True)
    final_skip=pd.concat(all_skipped,ignore_index=True)
    final_result.to_csv(save_folder2/"mpb_单因素（卡方）.csv",index=False)
    final_skip.to_csv(save_folder3/"mbp_skipped.csv",index=False)
    print(f"mpb_单因素（卡方）.csv 已保存")
    print(f"mbp_skipped.csv 已保存")


