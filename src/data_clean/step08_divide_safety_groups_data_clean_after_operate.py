import pandas as pd
from pathlib import Path
from functools import reduce
from step04_data_smooth_and_agg import smooth_15min,agg_for_smooth
import matplotlib.pyplot as plt
import numpy as np
base_dir=Path(__file__).resolve().parents[2]###建立读取文件的路径
save_folder=base_dir/"temp_data/temp_divide_group/temp_safe_groups"
save_folder.mkdir(parents=True,exist_ok=True)###建立存储文件的路径
results_save_folder=base_dir/"results"
results_save_folder.mkdir(parents=True,exist_ok=True)
ward_vitals_after_operate_path=base_dir/"temp_data/temp_clean_data/04_ward_vitals_after_operate_time_dup_clean.csv"
ward_vitals_after_operate_df=pd.read_csv(ward_vitals_after_operate_path)
ward_vitals_after_operate_unsafe_df=ward_vitals_after_operate_df[ward_vitals_after_operate_df["item_name"].isin(["crrt","ecmo","iabp","vent"])].copy()
ward_vitals_after_operate_unsafe_group=ward_vitals_after_operate_unsafe_df[["op_id"]].drop_duplicates(subset="op_id",keep="last")
operate_clean_path=base_dir/"temp_data/temp_clean_data/01_operations_clean.csv"
operate_clean_df=pd.read_csv(operate_clean_path)
icu_time_mask=(operate_clean_df["icuin_time"]>=operate_clean_df["orout_time"])&(operate_clean_df["icuout_time"]<=operate_clean_df["discharge_time"])
in_hospital_death_time_mask=(operate_clean_df["inhosp_death_time"]>=operate_clean_df["orout_time"])&(operate_clean_df["inhosp_death_time"]<=operate_clean_df["discharge_time"])
icu_after_operate=operate_clean_df[icu_time_mask]
death_in_hospital=operate_clean_df[in_hospital_death_time_mask]
unsafe_verification_df=pd.concat([death_in_hospital,icu_after_operate])
unsafe_verification_group=unsafe_verification_df[["op_id"]].drop_duplicates(subset="op_id",keep="last")
ward_vitals_after_operate_unsafe_group=pd.concat([ward_vitals_after_operate_unsafe_group,unsafe_verification_group])
ward_vitals_after_operate_unsafe_group=ward_vitals_after_operate_unsafe_group.drop_duplicates()
print(f"术后不安全组总数：{len(ward_vitals_after_operate_unsafe_group)}")
ward_vitals_after_operate_safe_df=ward_vitals_after_operate_df[~ward_vitals_after_operate_df["op_id"].isin(ward_vitals_after_operate_unsafe_group)].copy()
ward_vitals_after_operate_safe_group=ward_vitals_after_operate_safe_df[["op_id"]].drop_duplicates(subset="op_id",keep="last")
print(f"术后安全组总数：{len(ward_vitals_after_operate_safe_group)}")
mews_after_operate_df=ward_vitals_after_operate_df[~ward_vitals_after_operate_df["op_id"].isin(ward_vitals_after_operate_unsafe_group)].copy()
mews_after_operate_df["time_3_days"]=mews_after_operate_df["orout_time"]+4320
mews_after_operate_hr_df=mews_after_operate_df[mews_after_operate_df["item_name"]=="hr"].copy()
mews_after_operate_hr_df=mews_after_operate_hr_df[["op_id","chart_time","value","orout_time","discharge_time","time_3_days"]].rename(columns={"value":"hr"})
mews_after_operate_bt_df=mews_after_operate_df[mews_after_operate_df["item_name"]=="bt"].copy()
mews_after_operate_bt_df=mews_after_operate_bt_df[["op_id","chart_time","value","orout_time","discharge_time","time_3_days"]].rename(columns={"value":"bt"})
mews_after_operate_sbp_df=mews_after_operate_df[mews_after_operate_df["item_name"]=="nibp_sbp"].copy()
mews_after_operate_sbp_df=mews_after_operate_sbp_df[["op_id","chart_time","value","orout_time","discharge_time","time_3_days"]].rename(columns={"value":"nibp_sbp"})
mews_after_operate_rr_df=mews_after_operate_df[mews_after_operate_df["item_name"]=="rr"].copy()
mews_after_operate_rr_df=mews_after_operate_rr_df[["op_id","chart_time","value","orout_time","discharge_time","time_3_days"]].rename(columns={"value":"rr"})
time_dfs={"rr":mews_after_operate_rr_df,"bt":mews_after_operate_bt_df,
     "sbp":mews_after_operate_sbp_df,"hr":mews_after_operate_hr_df}
for name,df in time_dfs.items():####对于字典里的文件
    df["end_time"]=df[["discharge_time","time_3_days"]].min(axis=1).copy()
    df=df[df["chart_time"]<=df["end_time"]].copy()
    print(f"{name}_df已做时间段内取值处理")
print(f"hr,max:{mews_after_operate_hr_df["hr"].max()},min:{mews_after_operate_hr_df["hr"].min()},"
      f"null:{mews_after_operate_hr_df["hr"].isnull().sum()}")
print(f"bt,max:{mews_after_operate_bt_df["bt"].max()},min:{mews_after_operate_bt_df["bt"].min()},"
      f"null：{mews_after_operate_bt_df["bt"].isnull().sum()}")
print(f"sbp,max:{mews_after_operate_sbp_df["nibp_sbp"].max()},min:{mews_after_operate_sbp_df["nibp_sbp"].min()}，"
      f"null：{mews_after_operate_sbp_df["nibp_sbp"].isnull().sum()}")
print(f"rr,max:{mews_after_operate_rr_df["rr"].max()},min:{mews_after_operate_rr_df["rr"].min()}，"
      f"null：{mews_after_operate_rr_df["rr"].isnull().sum()}")
mews_after_operate_hr_df=mews_after_operate_hr_df.groupby("op_id").apply(lambda x:smooth_15min(x,name="hr"))
mews_after_operate_hr_df=agg_for_smooth(mews_after_operate_hr_df,name="hr")
print("hr_df已做聚合处理")
print(f"hr,max:{mews_after_operate_hr_df["hr"].max()},min:{mews_after_operate_hr_df["hr"].min()}")
mews_after_operate_rr_df=mews_after_operate_rr_df.groupby("op_id").apply(lambda x:smooth_15min(x,name="rr"))
mews_after_operate_rr_df=agg_for_smooth(mews_after_operate_rr_df,name="rr")
print("rr_df已做聚合处理")
print(f"rr,max:{mews_after_operate_rr_df["rr"].max()},min:{mews_after_operate_rr_df["rr"].min()}")
mews_after_operate_sbp_df=mews_after_operate_sbp_df.groupby("op_id").apply(lambda x:smooth_15min(x,name="nibp_sbp"))
mews_after_operate_sbp_df=agg_for_smooth(mews_after_operate_sbp_df,name="nibp_sbp")
print("sbp_df已做聚合处理")
print(f"sbp,max:{mews_after_operate_sbp_df["nibp_sbp"].max()},min:{mews_after_operate_sbp_df["nibp_sbp"].min()}")
mews_after_operate_bt_df=mews_after_operate_bt_df.groupby("op_id").apply(lambda x:smooth_15min(x,name="bt"))
mews_after_operate_bt_df=agg_for_smooth(mews_after_operate_bt_df,name="bt")
print(f"bt_df已做聚合处理")
def bt_label(series1):###定义一个函数用来对体温进行评分
    conditions1=[(series1<=35.0),(series1>35.0)&(series1<=38.4),(series1>=38.5)]###评分条件
    choices1=[2,0,2]###对应的值
    return np.select(conditions1,choices1,default=-1)###进行匹配，意料之外的情况评分-1
def rr_label(series2):###定义一个函数用来对呼吸进行评分
    conditions2=[(series2<9),(series2>=9)&(series2<=14),(series2>=15)&(series2<=20),(series2>=21)&(series2<=29),(series2>=30)]###评分条件
    choices2=[2,0,1,2,3]###对应的值
    return np.select(conditions2,choices2,default=-1)###进行匹配，意料之外的情况评分-1
def hr_label(series3):
    conditions3=[(series3<=40),(series3>=41)&(series3<=50),(series3>=51)&(series3<=100),(series3>=101)&(series3<=110),(series3>=111)&(series3<130),(series3>=130)]
    choices3=[2,1,0,1,2,3]
    return np.select(conditions3,choices3,default=-1)
def sbp_label(series4):
    conditions4=[(series4<=70),(series4>=71)&(series4<=80),(series4>=81)&(series4<=100),(series4>=101)&(series4<=199)]
    choices4=[3,2,1,0]
    return np.select(conditions4,choices4,default=-1)
print(f"bt,max:{mews_after_operate_bt_df["bt"].max()},min:{mews_after_operate_bt_df["bt"].min()}")
mews_after_operate_hr_df["hr"]=mews_after_operate_hr_df["hr"].round().astype(int)
mews_after_operate_hr_df['hr_label']=hr_label(mews_after_operate_hr_df["hr"])
print("hr_df已进行计分处理")
mews_after_operate_rr_df["rr"]=mews_after_operate_rr_df["rr"].round().astype(int)
mews_after_operate_rr_df['rr_label']=rr_label(mews_after_operate_rr_df["rr"])
print("rr_df已进行计分处理")
mews_after_operate_sbp_df["nibp_sbp"]=mews_after_operate_sbp_df["nibp_sbp"].round().astype(int)
mews_after_operate_sbp_df['nibp_sbp_label']=sbp_label(mews_after_operate_sbp_df["nibp_sbp"])
print("nibp_sbp_df已进行计分处理")
mews_after_operate_bt_df["bt"]=mews_after_operate_bt_df["bt"].round().astype(int)
mews_after_operate_bt_df['bt_label']=bt_label(mews_after_operate_bt_df["bt"])
print("bt_df已进行计分处理")
label_dfs={'nibp_sbp_label':mews_after_operate_sbp_df,'bt_label':mews_after_operate_bt_df,'rr_label':mews_after_operate_rr_df,'hr_label':mews_after_operate_hr_df}
for fname, df in label_dfs.items():
    if(df[f"{fname}"]==-1).any():
        print(f"{fname}存在-1")
    else:
        print(f"{fname}不存在-1")
        print(df.columns.tolist())
mews_dfs=[mews_after_operate_sbp_df,mews_after_operate_hr_df,mews_after_operate_bt_df,mews_after_operate_rr_df]
mews_after_operate=reduce(lambda left,right:pd.merge(left,right,on=["op_id","time"],how="outer"),mews_dfs)
mews_after_operate=mews_after_operate.sort_values("time").reset_index(drop=True)
before_na=mews_after_operate[["hr_label","rr_label","nibp_sbp_label","bt_label"]].isna().sum()
print("填充前空缺：\n",before_na)
mews_after_operate[["hr_label","rr_label","nibp_sbp_label","bt_label"]]=mews_after_operate[["hr_label","rr_label","nibp_sbp_label","bt_label"]].ffill()
after_na=mews_after_operate[["hr_label","rr_label","nibp_sbp_label","bt_label"]].isna().sum()
print("填充后空缺：\n",after_na)
print("mews_after_operate已合并,缺失值已填充")
for col in ["bt_label","rr_label","hr_label","nibp_sbp_label"]:
    mews_after_operate["total_label"]=mews_after_operate["bt_label"]+mews_after_operate["rr_label"]+mews_after_operate["hr_label"]+mews_after_operate["nibp_sbp_label"]
    mews_after_operate=mews_after_operate[["op_id","time","bt_label","rr_label","hr_label","nibp_sbp_label","total_label"]]
    mews_after_operate.to_csv(save_folder / "mews_after_operate.csv",index=False)
filter_mask= mews_after_operate.groupby("op_id")["total_label"].transform(lambda x:(x<=3).all())
mews_unsafe_verification_df= mews_after_operate[~filter_mask]
mews_unsafe_verification_group=mews_unsafe_verification_df[["op_id"]].drop_duplicates(subset=["op_id"],keep="last")

print(f"术后mews不安全组用于验证已保存，共{len(mews_unsafe_verification_group)}")
mews_safe_verification_df= mews_after_operate[filter_mask]
mews_safe_verification_group=mews_safe_verification_df[["op_id"]].drop_duplicates(subset=["op_id"],keep="last")
print(f"术后mews安全组用于验证已保存，共{len(mews_safe_verification_group)}")
def calculation_ratio(df,verf_df,df_name,verf_name):
    df_ids=len(df["op_id"].unique())
    n_hit=df["op_id"].isin(verf_df["op_id"]).sum()
    ratio=n_hit/df_ids
    pair_name=f"{df_name}/{verf_name}"
    return {"pair": pair_name, "count": n_hit, "ratio": round(ratio, 4)}
def pgn(results,save_folder,name):
    results[["state", "action"]] = results["pair"].str.split("/", expand=True)
    count = results.pivot(index="action", columns="state", values="count")
    ratio = results.pivot(index="action", columns="state", values="ratio")
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    colors = ["#F08080", "#87CEFA", "#90EE90", "#FFD700"]
    fig, ax = plt.subplots(figsize=(10, 6))
    ratio.plot(kind="bar", stacked=True, ax=ax, color=colors, edgecolor="white", ylim=(0, 1))
    ax.set_title("真构成占比", fontsize=16)
    ax.set_xlabel('groups（血压分组）', fontsize=12)
    ax.set_ylabel("ratio（比例）", fontsize=12)
    plt.legend(title="state（构成）", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.xticks(rotation=0)
    for i, container in enumerate(ax.containers):
        state_name = count.columns[i]
        ratio_labels = [f"{r:.2%}" if pd.notna(r) else "" for r in ratio[state_name]]
        ax.bar_label(container, labels=ratio_labels, label_type="center", fontsize=10, color="black")
    plt.tight_layout()
    plt.savefig(save_folder / f"{name}.png")
    print("图片已保存")
data_pairs=[(ward_vitals_after_operate_safe_group, mews_safe_verification_group, "safe", "mews_safe_verf"),
            (ward_vitals_after_operate_safe_group, mews_unsafe_verification_group, "safe", "mews_unsafe_verf")]
all_results=[]
for df ,verf_df,d_name,verf_name in data_pairs:
    dict=calculation_ratio(df,verf_df,d_name,verf_name)
    all_results.append(dict)
    results_df=pd.DataFrame(all_results)
    results_df.to_csv(results_save_folder / "safety_groups_ratio.csv",index=False)
    print("safety_groups_ratio.csv 保存")
    pgn(results_df,results_save_folder,name="safety_groups_ratio")
    print("safety_groups_ratio.pgn 保存")














