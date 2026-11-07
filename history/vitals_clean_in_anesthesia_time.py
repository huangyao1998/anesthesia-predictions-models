"""
麻醉期间手术室数据清洗模块
负责清洗出subject_id对应麻醉时间段内的手术室检查数据
注：vitals.csv说明上为记录手术室数据的文件，清洗仅为确定为手术室外数据，从而造成数据泄露
"""
import pandas as pd
from pathlib import Path
import numpy as np
from tqdm import tqdm
# 导入麻醉时间数据
anesthesia_time_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\anesthesia_time.csv")
anesthesia_time_df=pd.read_csv(anesthesia_time_path)
# 建立存储术中手术室数据路径
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")
save_folder.mkdir(parents=True,exist_ok=True)
output_file=save_folder/"vitals_operating.csv"
# 读取手术室数据表（主要记录手术过程中，患者在手术室中的数据，op_id，subject_id,chart_time,item_name,value）
vitals_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\vitals.csv")
vitals_df=pd.read_csv(vitals_path)
unique_op_id=anesthesia_time_df["op_id"].unique()
print(f"{len(unique_op_id)} unique op_id")
#其余同lab_clean_in_anesthesia_time模块
all_matched_parts=[]
for op_id in tqdm(unique_op_id,desc="processing by op_id"):
    anesthesia_time_df_op_id=anesthesia_time_df[anesthesia_time_df["op_id"]==op_id]
    vitals_df_op_id=vitals_df[vitals_df["op_id"]==op_id]
    if vitals_df_op_id.empty:
        continue
    vitals_df_op_id=vitals_df_op_id.sort_values("chart_time").reset_index(drop=True)
    times=vitals_df_op_id["chart_time"].values
    for _,row in anesthesia_time_df_op_id.iterrows():
        t1,t2=row["anstart_time"],row["anend_time"]
        left=np.searchsorted(times,t1,side="left")
        right=np.searchsorted(times,t2,side="right")
        if left>=right:
            continue
        part=vitals_df_op_id.iloc[left:right].copy()
        part["anstart_time"]=t1
        part["anend_time"]=t2
        all_matched_parts.append(part)
if all_matched_parts:
    print("合并所有匹配结果")
    result=pd.concat(all_matched_parts,ignore_index=True)
    print(f"匹配成功{len(result)}行，正在导出")
    result.to_csv(output_file,index=False)
    print("导出完成")
else:
    print("没有匹配任何记录，无文件生成")
