"""
术中呼吸分组前数据清理模块
对术中呼吸不合理数据进行处理，并根据术中是否有自主呼吸制定分组规则
注：have_R:有自主呼吸，no_R：无自主呼吸，spo2:血氧饱和度，etco2：呼吸末二氧化碳，chart_time：检测时间，op_id：手术编号
术中有自主呼吸分组只需要血氧饱和度，术中无自主呼吸分组需要血氧饱和度和呼吸末二氧化碳数据
"""
import pandas as pd
from pathlib import Path
from step04_data_smooth_and_agg import smooth_keep_peak
base_dir=Path(__file__).resolve().parents[2]
anesthesia_type_path=base_dir/"temp_data/temp_clean_data/06_anesthesia_type.csv"
anesthesia_type_df=pd.read_csv(anesthesia_type_path)
save_folder=base_dir/"temp_data/temp_divide_group/temp_R_groups"
save_folder.mkdir(parents=True,exist_ok=True)
print(f"have_R:{len(anesthesia_type_df[anesthesia_type_df["antype_for_R_group"]=="have_R"])}")
print(f"no_R:{len(anesthesia_type_df[anesthesia_type_df["antype_for_R_group"]=="no_R"])}")
have_R_op_id=anesthesia_type_df.loc[anesthesia_type_df["antype_for_R_group"]=="have_R","op_id"].tolist()
vitals_path=base_dir/"demo_data/vitals.csv"
vitals_df=pd.read_csv(vitals_path)
# 提取麻醉期间的呼吸数据，血氧饱和度，呼吸末二氧化碳
spo2_df=vitals_df[vitals_df["item_name"]=="spo2"].copy()
spo2_df=spo2_df[["op_id","value","chart_time"]].rename(columns={'value':'spo2'})
etco2_df=vitals_df[vitals_df["item_name"]=="etco2"].copy()
etco2_df=etco2_df[["op_id","value","chart_time"]].rename(columns={'value':'etco2'})
# 提取麻醉方式为有自主呼吸的麻醉期间数据，有自主呼吸只需要血氧饱和度，检查并删除缺失值，检查极值
have_R_df=spo2_df[spo2_df["op_id"].isin(have_R_op_id)].copy()
have_R_df=have_R_df.sort_values(by=["op_id","chart_time"])
print(f"have_R_df缺失值数{have_R_df.isna().sum()}")
have_R_df.dropna(subset=["spo2"],inplace=True)
print(f"have_R（max：{have_R_df["spo2"].max()},min:{have_R_df["spo2"].min()}）")
# 进行保留峰值平滑并再次查看极值
have_R_df['spo2_smooth']=have_R_df.groupby("op_id")["spo2"].transform(smooth_keep_peak)
print(f"have_R_smooth（max：{have_R_df["spo2_smooth"].max()},min:{have_R_df["spo2_smooth"].min()}）")
have_R_df.to_csv(base_dir/"temp_data/temp_clean_data/06_have_R_smooth.csv")
have_R_df_op_ids=have_R_df["op_id"].unique()
print(f"have_R_smooth.csv已保存，有{len(have_R_df_op_ids)}条")
# 提取麻醉方式为有无自主呼吸的麻醉期间数据，无自主呼吸需要血氧饱和度和呼吸末二氧化碳，
#检查血氧饱和度数据并删除缺失值，检查极值，进行保留峰值平滑并再次查看极值
no_R_op_id=anesthesia_type_df.loc[anesthesia_type_df["antype_for_R_group"]=="no_R","op_id"].tolist()
no_R_spo2_df=spo2_df[spo2_df["op_id"].isin(no_R_op_id)].copy()
no_R_spo2_df=no_R_spo2_df.sort_values(by=["op_id","chart_time"])
print(f"no_R_spo2_df缺失值数{no_R_spo2_df.isna().sum()}")
no_R_spo2_df.dropna(subset=["spo2"],inplace=True)
print(f"no_R_spo2（max：{no_R_spo2_df["spo2"].max()},min:{no_R_spo2_df["spo2"].min()}）")
no_R_spo2_df["spo2_smooth"]=no_R_spo2_df.groupby("op_id")["spo2"].transform(smooth_keep_peak)
print(f"no_R_spo2_smooth（max：{no_R_spo2_df["spo2_smooth"].max()},min:{no_R_spo2_df["spo2_smooth"].min()}）")
# 检查呼吸末二氧化碳数据并删除缺失值，检查极值，极值超出生理极限故进行下一步处理
no_R_etco2_df=etco2_df[etco2_df["op_id"].isin(no_R_op_id)].copy()
no_R_etco2_df=no_R_etco2_df.sort_values(by=["op_id","chart_time"])
print(f"no_R_etco2_df缺失值数{no_R_etco2_df.isna().sum()}")
no_R_etco2_df.dropna(subset=["etco2"],inplace=True)
print(f"no_R_etco2（max：{no_R_etco2_df["etco2"].max()},min:{no_R_etco2_df["etco2"].min()}）")
# 将呼末小于10的数据提取出来进行人工检查，通过观察大部分位于手术记录初期前成段分布，因为插管准备阶段及初始的不稳定记录的呼吸末二氧化碳波形，故用
#正常段落的呼吸末二氧化碳平均值进行填充
no_R_etco2_error_op_ids=no_R_etco2_df.loc[no_R_etco2_df["etco2"]<10,"op_id"].unique()
no_R_etco2_error_df=no_R_etco2_df[no_R_etco2_df["op_id"].isin(no_R_etco2_error_op_ids)]
no_R_etco2_error_df.to_csv(save_folder/"01_no_R_etco2_smooth_error.csv")
mean_map=(no_R_etco2_df.loc[no_R_etco2_df["etco2"]>=10].groupby("op_id")["etco2"].mean())
mask=no_R_etco2_df["etco2"]<10
no_R_etco2_df.loc[mask,"etco2"]=no_R_etco2_df.loc[mask,'op_id'].map(mean_map)
# 进行保留峰值平滑并再次查看极值
no_R_etco2_df["etco2_smooth"]=no_R_etco2_df.groupby("op_id")["etco2"].transform(smooth_keep_peak)
print(f"no_R（max：{no_R_etco2_df["etco2_smooth"].max()},min:{no_R_etco2_df["etco2_smooth"].min()}）")
# 根据手术编号和检测时间进行合并，因无自主呼吸组进行分组需要二者数据，故合并方式为保留二者皆有的数据
no_R_df=no_R_spo2_df.merge(no_R_etco2_df,on=["op_id","chart_time"],how="inner").copy()
no_R_df=no_R_df.reset_index(drop=True)
no_R_df.to_csv(base_dir/"temp_data/temp_clean_data/06_no_R_smooth.csv")
no_R_df_op_ids=no_R_df["op_id"].unique()
print(f"no_R_smooth.csv已保存,有{len(no_R_df_op_ids)}条")






