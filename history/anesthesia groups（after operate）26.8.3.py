from pathlib import Path
import pandas as pd
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）")###建立共用读取路径
ward_time_path=base_dir/"ward_time.csv"###建立术后时间表读取路径
ward_time_df=pd.read_csv(ward_time_path)###读取术后时间表格
operating_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\data（origin）\operations.csv")###建立手术表读取路径
operating_df=pd.read_csv(operating_path)###读取手术表
operating_df_death=operating_df[operating_df["inhosp_death_time"].notna()&(operating_df["inhosp_death_time"]!="")]###建立死亡组，即院内死亡时间有记录的数据
death_after_operate=operating_df_death[operating_df_death["op_id"].isin(ward_time_df["op_id"])]###筛选出死亡组在术后时间表里有的op_id才是我们需要的id
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\death")###建立存储路径
death_after_operate.to_csv(save_folder/"death_after_operate.csv")###存储
print("death_after_operate saving")
death_group=death_after_operate["op_id"].copy()###只提取出op_id存储到分组文件夹
death_group=death_group.drop_duplicates(keep="first")###去重
save_folder2=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\groups（after operate）")###建立存储路径
death_group.to_csv(save_folder2/"death_group.csv",index=False)###保存
print(f"death_group saving")
mask=(operating_df["orout_time"].notna()&operating_df["icuin_time"].notna()&(operating_df["icuin_time"]>=operating_df["orout_time"]))###筛选ICU组（调减：进入ICU时间的记录不为空同时进入时间在出手术室之后的记录）
operating_df_icu=operating_df[mask].copy()###筛选
icu_after_operate=operating_df_icu[operating_df_icu["op_id"].isin(ward_time_df["op_id"])]###筛选出ICU组在术后时间表里有的op_id
icu_after_operate=icu_after_operate.drop_duplicates(subset=["op_id"],keep="first")###去重
death_group=death_group.to_frame("op_id")###转化格式用于下一步
icu_after_operate=icu_after_operate[~icu_after_operate["op_id"].isin(death_group["op_id"])].reset_index(drop=True)###筛选出ICU组在死亡组里不重复的才是ICU组的真正数据
save_folder3=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\ICU")###加载储存路径
print("icu_after_operate saving")###保存文件
icu_group=icu_after_operate["op_id"].copy()###只提取出op_id存储到分组文件夹
icu_group=icu_group.drop_duplicates(keep="first")###去重
icu_group=icu_group.to_frame("op_id")###转化格式用于下一步
icu_group.to_csv(save_folder2/"icu_group.csv",index=False)###保存
print(f"icu_group saving")
ward_vitals_after_operate_path=base_dir/"ward_vitals_after_operate.csv"###读取病房数据表路径
ward_vitals_after_operate_df=pd.read_csv(ward_vitals_after_operate_path)###读取病房数据
ward_vitals_after_operate_df=ward_vitals_after_operate_df.drop_duplicates(subset=["subject_id","item_name","chart_time"],keep="last")###同一人同一时间同一检测项目去重
filter_group_auxiliary_ids=pd.concat([death_group,icu_group]).drop_duplicates(subset=["op_id"],keep="first")###合并死亡组和ICU组的op_id用于之后将这部分op_id过滤
ward_vitals_after_operate_df_filter_auxiliary=ward_vitals_after_operate_df[~ward_vitals_after_operate_df["op_id"].isin(filter_group_auxiliary_ids["op_id"])]###过滤死亡组和ICU组的op_id
ward_vitals_after_operate_df_filter_auxiliary=ward_vitals_after_operate_df_filter_auxiliary.copy()###复制一份避免报错
save_folder4=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\auxiliary")###建立存储文件
auxiliary_vent_df=ward_vitals_after_operate_df_filter_auxiliary[ward_vitals_after_operate_df_filter_auxiliary["item_name"]=="vent"]###筛选出辅助项目为呼吸机的组
auxiliary_vent_df=auxiliary_vent_df.copy()###复制一份避免报错
###以下相同，CRRT为透析，iabp为主动脉球囊反博，ecom为体外膜肺氧合
auxiliary_vent_df.to_csv(save_folder4/"auxiliary_vent.csv",index=False)
auxiliary_crrt_df=ward_vitals_after_operate_df_filter_auxiliary[ward_vitals_after_operate_df_filter_auxiliary["item_name"]=="crrt"]
auxiliary_crrt_df=auxiliary_crrt_df.copy()
auxiliary_crrt_df.to_csv(save_folder4/"auxiliary_crrt.csv",index=False)
auxiliary_iabp_df=ward_vitals_after_operate_df_filter_auxiliary[ward_vitals_after_operate_df_filter_auxiliary["item_name"]=="iabp"]
auxiliary_iabp_df=auxiliary_iabp_df.copy()
auxiliary_iabp_df.to_csv(save_folder4/"auxiliary_iabp.csv",index=False)
auxiliary_ecmo_df=ward_vitals_after_operate_df_filter_auxiliary[ward_vitals_after_operate_df_filter_auxiliary["item_name"]=="ecmo"]
auxiliary_ecmo_df=auxiliary_ecmo_df.copy()
auxiliary_ecmo_df.to_csv(save_folder4/"auxiliary_ecmo.csv",index=False)
auxiliary_dfs=[auxiliary_vent_df,auxiliary_crrt_df,auxiliary_iabp_df,auxiliary_ecmo_df]###将这几个表格建立合集
auxiliary_df=[]###用于存储处理后的数据
for df in auxiliary_dfs:###对于每个辅助组的子表
   df=df[["op_id"]]###提取op_id生成一个新表
   auxiliary_df.append(df)###加入空集
auxiliary_group=pd.concat(auxiliary_dfs)###拼接表格
auxiliary_group=auxiliary_group["op_id"].drop_duplicates(keep="first")###去重
auxiliary_group=auxiliary_group.to_frame("op_id")###转化为表格格式
auxiliary_group.to_csv(save_folder2/"auxiliary_group.csv",index=False,encoding="utf-8")###存储
print(f"auxiliary_group is saved")
filter_group_ids=pd.concat([death_group,icu_group,auxiliary_group]).drop_duplicates(subset=["op_id"],keep="first")###过滤条件更新：合并死亡组和ICU组、辅助组的op_id
ward_vitals_after_operate_df_filter=ward_vitals_after_operate_df[~ward_vitals_after_operate_df["op_id"].isin(filter_group_ids["op_id"])]###过滤死亡组和ICU组、辅助组的op_id
ward_vitals_after_operate_df_filter_op_ids=ward_vitals_after_operate_df_filter[["op_id"]].drop_duplicates(subset="op_id",keep="first")####去重
save_folder7=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）")###建立存储路径
ward_vitals_after_operate_df_filter_op_ids.to_csv(save_folder7/"ward_vitals_after_operate_df_filter_op_ids.csv",index=False)###先保存一份过滤过op_id的数据，已备之后需要
ward_vitals_after_operate_df_filter["time_3_days"]=ward_vitals_after_operate_df_filter["ward_time"]+4320###用于评估患者术后生存治疗的时间设置为最长为从手术室时间三天
ward_vitals_after_operate_df_filter=ward_vitals_after_operate_df_filter.copy()###复制再处理避免报错
###接下来整理出mews评估需要的数据：意识评分、心率，收缩压、体温、呼吸
mews_consciousness_df=ward_vitals_after_operate_df_filter[ward_vitals_after_operate_df_filter["item_name"].isin(["gcs_e","gcs_m","gcs_v"])]
mews_consciousness_df=mews_consciousness_df.copy()
mews_nibp_sbp_df=ward_vitals_after_operate_df_filter[ward_vitals_after_operate_df_filter["item_name"]=="nibp_sbp"]
mews_nibp_sbp_df=mews_nibp_sbp_df.copy()
mews_hr_df=ward_vitals_after_operate_df_filter[ward_vitals_after_operate_df_filter["item_name"]=="hr"]
mews_hr_df=mews_hr_df.copy()
mews_rr_df=ward_vitals_after_operate_df_filter[ward_vitals_after_operate_df_filter["item_name"]=="rr"]
mews_rr_df=mews_rr_df.copy()
mews_bt_df=ward_vitals_after_operate_df_filter[ward_vitals_after_operate_df_filter["item_name"]=="bt"]
mews_bt_df=mews_bt_df.copy()
mews_dfs={"mews_nibp_sbp.csv":mews_nibp_sbp_df,"mews_hr.csv":mews_hr_df,"mews_rr.csv":mews_rr_df,"mews_bt.csv":mews_bt_df,"mews_consciousness.csv":mews_consciousness_df}###建立名称和mews子表的键值对合集
save_folder6=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\mews")###建立存储路径
for fname,df in mews_dfs.items():####对于字典里的文件
    df["end_time"]=df[["discharge_time","time_3_days"]].min(axis=1).copy()###检测结束时间为出院时间和术后3天时间里靠前的时间
    mews_df=df[df["chart_time"]<=df["end_time"]].copy()####筛选出各项检测项目时间小于结束时间的检测项
    mews_df.to_csv(save_folder6/fname,index=False,encoding="utf-8")###保存
    print(f"{fname} is saved")