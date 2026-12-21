"""
术中血压分组前数据清理模块
对术中血压在分组前对不合理数据（比如动脉穿刺前的0记录段，体位变换导致血压错误的记录）进行处理以及保峰平滑
注：nibp_mbp：无创平均动脉血压，art_mbp：有创平均动脉血压，临床中测有创血压时也会使用无创血压，但是通常认为有创准确度高于有创，故当有创和无创均存在时，保留有创
血压
"""
import pandas as pd
from pathlib import Path
from step04_data_smooth_and_agg import smooth_keep_peak
base_dir=Path(__file__).resolve().parents[2]
save_folder=base_dir/"temp_data/temp_clean_data"
save_folder.mkdir(parents=True,exist_ok=True)
vitals_during_anesthesia_path=base_dir/"temp_data/temp_clean_data/04_vitals_during_anesthesia_time_dup_clean.csv"
vitals_during_anesthesia_df=pd.read_csv(vitals_during_anesthesia_path)
vitals_during_anesthesia_df["op_id"]=vitals_during_anesthesia_df["op_id"].astype(int)
# 提取麻醉期间数据表的平均动脉血压数据
mbp_during_anesthesia_df=vitals_during_anesthesia_df[vitals_during_anesthesia_df["item_name"].isin(["nibp_mbp","art_mbp"])]
# 将无创平均动脉压编码为0，有创平均动脉压编码为1，按照手术编码，测量时间去重，保留最后一条实现2者均存在时保留有创平均动脉压，否则保留唯一值
mbp_during_anesthesia_df=mbp_during_anesthesia_df.sort_values("item_name",key=lambda x:x.map({"nibp_mbp":0,"art_mbp":1}))
print(len(mbp_during_anesthesia_df))
mbp_during_anesthesia_df=mbp_during_anesthesia_df.drop_duplicates(subset=["op_id","chart_time"],keep="last")
print(len(mbp_during_anesthesia_df))
# 检查表中的最大，最小值在不在人体生理范围呢，以及缺失值的数量
mbp_during_anesthesia_df["value"]=mbp_during_anesthesia_df["value"].astype(float)
mbp_during_anesthesia_df=mbp_during_anesthesia_df.sort_values(by=["op_id","chart_time"])
print(f"平均动脉压最小值：{mbp_during_anesthesia_df["value"].min()}")
print(f"平均动脉压最大值：{mbp_during_anesthesia_df["value"].max()}")
print(f"缺失值数{mbp_during_anesthesia_df.isna().sum()}")
# 删除缺失值，原因：从之后平滑去噪以及聚合考虑，删除缺失值较补差更能保留患者的真实情况
mbp_during_anesthesia_df.dropna(subset=["value"],inplace=True)
# 取出平均动脉压30以下的手术编号，进行人工查看
mbp_during_anesthesia_df_erro_op_ids=mbp_during_anesthesia_df.loc[mbp_during_anesthesia_df["value"]<=30,"op_id"].unique()
mbp_during_anesthesia_df_erro_df=mbp_during_anesthesia_df[mbp_during_anesthesia_df["op_id"].isin(mbp_during_anesthesia_df_erro_op_ids)]
mbp_save_folder=base_dir/"temp_data/temp_divide_group/temp_mbp_groups"
mbp_save_folder.mkdir(parents=True,exist_ok=True)
mbp_during_anesthesia_df_erro_df.to_csv(mbp_save_folder/"mbp_during_anesthesia_df_erro.csv")
print("mbp_during_anesthesia_df_erro已保存")
# 经过人工查询，发现30以下大部分出现在手术开始还有一个特征是成段出现，这种一般是手术体位变换期间或者麻醉开始阶段，传感器已接还未行动脉穿刺导致的记录
# 处理方式：用30以上的数字取平均值补数值，用患者整个手术的血压平均值进行填充
mean_map=(mbp_during_anesthesia_df.loc[mbp_during_anesthesia_df["value"]>30].groupby("op_id")["value"].mean())
mask=mbp_during_anesthesia_df["value"]<30
mbp_during_anesthesia_df.loc[mask,"value"]=mbp_during_anesthesia_df.loc[mask,'op_id'].map(mean_map)
# 用保峰平滑函数对术中血压进行平缓，并再次检查术中血压极值
mbp_during_anesthesia_df["value_smooth"]=mbp_during_anesthesia_df.groupby("op_id")["value"].transform(smooth_keep_peak)
print(f"平均动脉压最小值：{mbp_during_anesthesia_df["value_smooth"].min()}")
print(f"平均动脉压最大值：{mbp_during_anesthesia_df["value_smooth"].max()}")
mbp_during_anesthesia_df.to_csv(save_folder/"05_mbp_during_anesthesia_smooth.csv",index=False)
print("05_mbp_during_anesthesia_smooth已保存")
