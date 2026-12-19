import pandas as pd
from pathlib import Path
from step04_data_smooth_and_agg import smooth_keep_peak
base_dir=Path(__file__).resolve().parents[2]###建立读取文件的路径
save_folder=base_dir/"temp_data/temp_clean_data"
save_folder.mkdir(parents=True,exist_ok=True)###建立存储文件的路径
vitals_during_anesthesia_path=base_dir/"temp_data/temp_clean_data/04_vitals_during_anesthesia_time_dup_clean.csv"###读取术中监测数据文件路径
vitals_during_anesthesia_df=pd.read_csv(vitals_during_anesthesia_path)###读取术中检测数据文件
vitals_during_anesthesia_df["op_id"]=vitals_during_anesthesia_df["op_id"].astype(int)
mbp_during_anesthesia_df=vitals_during_anesthesia_df[vitals_during_anesthesia_df["item_name"].isin(["nibp_mbp","art_mbp"])]###提取术中的平均动脉压数据
mbp_during_anesthesia_df=mbp_during_anesthesia_df.sort_values("item_name",key=lambda x:x.map({"nibp_mbp":0,"art_mbp":1}))
print(len(mbp_during_anesthesia_df))
mbp_during_anesthesia_df=mbp_during_anesthesia_df.drop_duplicates(subset=["op_id","chart_time"],keep="last")
print(len(mbp_during_anesthesia_df))
mbp_during_anesthesia_df["value"]=mbp_during_anesthesia_df["value"].astype(float)
mbp_during_anesthesia_df=mbp_during_anesthesia_df.sort_values(by=["op_id","chart_time"])
print(f"平均动脉压最小值：{mbp_during_anesthesia_df["value"].min()}")
print(f"平均动脉压最大值：{mbp_during_anesthesia_df["value"].max()}")
print(f"缺失值数{mbp_during_anesthesia_df.isna().sum()}")
mbp_during_anesthesia_df.dropna(subset=["value"],inplace=True)
mbp_during_anesthesia_df_erro_op_ids=mbp_during_anesthesia_df.loc[mbp_during_anesthesia_df["value"]<=30,"op_id"].unique()
mbp_during_anesthesia_df_erro_df=mbp_during_anesthesia_df[mbp_during_anesthesia_df["op_id"].isin(mbp_during_anesthesia_df_erro_op_ids)]
mbp_save_folder=base_dir/"temp_data/temp_divide_group/temp_mbp_groups"
mbp_save_folder.mkdir(parents=True,exist_ok=True)
mbp_during_anesthesia_df_erro_df.to_csv(mbp_save_folder/"mbp_during_anesthesia_df_erro.csv")
print("mbp_during_anesthesia_df_erro已保存")
mean_map=(mbp_during_anesthesia_df.loc[mbp_during_anesthesia_df["value"]>30].groupby("op_id")["value"].mean())
mask=mbp_during_anesthesia_df["value"]<30
mbp_during_anesthesia_df.loc[mask,"value"]=mbp_during_anesthesia_df.loc[mask,'op_id'].map(mean_map)
mbp_during_anesthesia_df["value_smooth"]=mbp_during_anesthesia_df.groupby("op_id")["value"].transform(smooth_keep_peak)
print(f"平均动脉压最小值：{mbp_during_anesthesia_df["value_smooth"].min()}")
print(f"平均动脉压最大值：{mbp_during_anesthesia_df["value_smooth"].max()}")
mbp_during_anesthesia_df.to_csv(save_folder/"05_mbp_during_anesthesia_smooth.csv",index=False)
print("05_mbp_during_anesthesia_smooth已保存")
