"""
危险因素合并转宽表，去重，极值处理模块
目的：将各预测类别的训练集和测试集散布在lab表，ward_vitals表，operation表的术前危险因素合为一个表并去重并计算缺失比例，并检查各表危险因素极值
"""
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from functools import reduce
base_dir=Path(__file__).resolve().parents[2]
lab_path=base_dir/"temp_data/temp_clean_data/04_labs_before_operate_time_dup_clean.csv"
lab_data=pd.read_csv(lab_path)
ward_vitals_data_path=base_dir/"temp_data/temp_clean_data/04_ward_vitals_before_operate_time_dup_clean.csv"
ward_vitals_data=pd.read_csv(ward_vitals_data_path)
operation_data_path=base_dir/"temp_data/temp_clean_data/01_operations_clean.csv"
operation_data=pd.read_csv(operation_data_path)
save_folder=base_dir/"temp_data/temp_clean_dangerous_factory"
save_folder.mkdir(parents=True, exist_ok=True)
# 去重，长表转宽表，operation已经是宽表且手术编号无重复不用转置及去重，只需要提取相关危险因素即可
for groups_path in base_dir.glob("temp_data/temp_divide_group/temp_total_group/*.csv"):
    if "train" in groups_path.stem or "test" in groups_path.stem:
        df = pd.read_csv(groups_path)
        ward_vitals_df=ward_vitals_data[ward_vitals_data["op_id"].isin(df["op_id"])]
        ward_vitals_df=ward_vitals_df[["op_id","item_name","chart_time","value"]].copy()
        ward_vitals_df=ward_vitals_df.sort_values(["op_id","item_name","chart_time"])
        ward_vitals_df=ward_vitals_df.drop_duplicates(subset=["op_id","item_name"],keep="last")
        ward_vitals_df=ward_vitals_df[["op_id","item_name","value"]].copy()
        ward_vitals_df=ward_vitals_df.pivot(index="op_id",columns="item_name",values="value").reset_index()
        lab_df=lab_data[lab_data["op_id"].isin(df["op_id"])]
        lab_df=lab_df[["op_id","item_name","chart_time","value"]].copy()
        lab_df=lab_df.sort_values(["op_id","item_name","chart_time"])
        lab_df=lab_df.drop_duplicates(subset=["op_id","item_name"],keep="last")
        lab_df=lab_df[["op_id","item_name","value"]].copy()
        lab_df=lab_df.pivot(index="op_id",columns="item_name",values="value").reset_index()
        operations_df = operation_data[operation_data["op_id"].isin(df["op_id"])]
        operations_df=operations_df[["op_id","age","sex","weight","height","asa","emop","antype"]].copy()
        ward_vitals_df.to_csv(save_folder/f"{groups_path.stem}_ward_vitals.csv",index=False)
        print(f"{groups_path.stem}_ward_vitals.csv已保存")
        lab_df.to_csv(save_folder/f"{groups_path.stem}_labs.csv",index=False)
        print(f"{groups_path.stem}_labs.csv已保存")
        operations_df.to_csv(save_folder/f"{groups_path.stem}_operations.csv",index=False)
        print(f"{groups_path.stem}_operation.csv已保存")
    else:
        continue
# 将各预测类别的训练集和测试集的lab表，ward_vitals表，operation表的术前危险因素合为一个表
df_names=["cycle_groups_train","digest_groups_train","have_R_groups_train","mbp_groups_train","no_R_groups_train",
          "pain_groups_train","ph_groups_train","safety_groups_train","cycle_groups_test","digest_groups_test",
          "have_R_groups_test","mbp_groups_test","no_R_groups_test","pain_groups_test","ph_groups_test","safety_groups_test"]
for df_name in df_names:
    dfs=[]
    for df_path in base_dir.glob(f"temp_data/temp_clean_dangerous_factory/{df_name}_*.csv"):
        df=pd.read_csv(df_path)
        dfs.append(df)
    total_dangerous_factory_df=reduce(lambda left,right:left.merge(right,on="op_id",how="outer"),dfs)
    total_dangerous_factory_df.to_csv(save_folder/f"{df_name}_total_dangerous_factory.csv",index=False)
    print(f"{df_name}_total_dangerous_factory.csv已保存")
# 将各预测类别的训练集和测试集通过手术编号和组别编号合并，形成一个后续包括（手术编号（唯一编号），组别，危险因素）的大表以便后续纠错补差及建模
merge_df_names=["cycle_groups_train","digest_groups_train","have_R_groups_train","mbp_groups_train","no_R_groups_train",
          "pain_groups_train","ph_groups_train","safety_groups_train","cycle_groups_test","digest_groups_test",
          "have_R_groups_test","mbp_groups_test","no_R_groups_test","pain_groups_test","ph_groups_test","safety_groups_test"]
for df_name in merge_df_names:
    for groups_path in base_dir.glob(f"temp_data/temp_divide_group/temp_total_group/{df_name}.csv"):
        group_df = pd.read_csv(groups_path)
        group_df=group_df[["op_id","group"]]
    for dangerous_factory_path in base_dir.glob(f"temp_data/temp_clean_dangerous_factory/*{df_name}*.csv"):
        if "total" in dangerous_factory_path.stem :
            df=pd.read_csv(dangerous_factory_path)
            df=df.merge(group_df,on="op_id",how="left")
            df.to_csv(save_folder/f"{dangerous_factory_path.stem}.csv",index=False)
            print(f"{dangerous_factory_path.stem}.csv已保存")
# 计算各预测类别的缺失率
results_save_folder=base_dir/"results"
results_save_folder_missing=base_dir/"results"/"missing_rate"
results_save_folder.mkdir(parents=True,exist_ok=True)
results_save_folder_missing.mkdir(parents=True,exist_ok=True)
for dangerous_factory_path in base_dir.glob("temp_data/temp_clean_dangerous_factory/*.csv"):
    if "total" in dangerous_factory_path.stem :
        df=pd.read_csv(dangerous_factory_path)
        factory_cols = [col for col in df.columns if "op_id" not in str(col)]
        all_tabs=[]
        total_count=len(df)
        for col in factory_cols:
            missing_count=df[col].isna().sum()
            present_count=total_count-missing_count
            missing_rate=missing_count/total_count
            all_tabs.append({"factory":col,"present_count":present_count,"missing_count":missing_count,"all_count":total_count,"missing_rate":round(missing_rate,3)})
        if all_tabs:
            merged=pd.DataFrame(all_tabs)
            merged=merged.sort_values("missing_rate")
            merged.to_csv(results_save_folder_missing/f"{dangerous_factory_path.stem}_missing_rate.csv",index=False)
            print(f"{dangerous_factory_path.stem}_missing_rate.csv已保存")
# 生成横向条形图以便展示查看
plt.rcParams["font.sans-serif"]=['SimHei']
plt.rcParams['axes.unicode_minus']=False
for missing_rate_path in base_dir.glob("results/missing_rate/*.csv"):
    if "missing_rate" in missing_rate_path.stem:
        df=pd.read_csv(missing_rate_path)
        fig,ax=plt.subplots(figsize=(22,12))
        ax.barh(df["factory"],df["present_count"],color="#4CAF50",label="不缺失")
        ax.barh(df["factory"],df["missing_count"],left=df["present_count"],color="#F44336",label="缺失")
        for i,rate in enumerate(df["missing_rate"]):
            ax.text(df["all_count"].iloc[i]*1.01,i,f"{rate:.3%}",va="center")
            ax.set_xlabel("数量")
            ax.legend()
            plt.tight_layout()
            plt.savefig(results_save_folder_missing/f"{missing_rate_path.stem}.png")
        print(f"{missing_rate_path.stem}.png已保存")
# 检查各危险因素的极值是否有超过生理极限的错误值
results = []
for df_path in base_dir.glob("temp_data/temp_clean_dangerous_factory/*.csv"):
    if "total" in df_path.stem:
        df = pd.read_csv(df_path)
        result = df.iloc[:, 1:].agg(["max", "min"])
        result.insert(0,'name',df_path.stem)
        results.append(result)
results = pd.concat(results)
results.to_csv(results_save_folder / f"dangerous_factory_max_and_min.csv", index=False)
print("dangerous_factory_max_and_min.csv已保存")








