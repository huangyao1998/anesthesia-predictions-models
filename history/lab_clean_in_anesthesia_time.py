"""
麻醉期间实验室检查数据清洗模块
负责清洗出subject_id对应麻醉时间段内的实验室检查数据
"""
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
#麻醉时间段清洗模块清洗出的麻醉时间表格
anesthesia_time_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\anesthesia_time.csv")
anesthesia_time_df=pd.read_csv(anesthesia_time_path)
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")
save_folder.mkdir(parents=True,exist_ok=True)
#实验室数据表格(主要记录患者术中、术后的实验室检验数据，subject_id,chart_time:检查时间，item_name：检查项目，value：值）
lab_path=Path(r"C:\Users\黄尧\lDesktop\anesthesia  predictionmodels\anesthesia groups（operating）\labs.csv")
lab_df=pd.read_csv(lab_path)
# 提取麻醉时间表里的subject_id
unique_subject_id=anesthesia_time_df["subject_id"].unique()
print(f"{len(unique_subject_id)} unique subjects")
# 建立空集用于接收麻醉期间的实验室检验数据
all_matched_parts=[]
# 建立麻醉期间的实验室检验数据存储路径
output_file=save_folder/"lab_operating.csv"
# 提取麻醉时间表里相关subject_id的anstart_time和anend_time
# 提取实验数据表里相关subject_id的chart_time和item_name、value
# 判断lab表里的相关实验室检查在不在对应麻醉时间段内
# 将在麻醉时间段内的实验室数据保留下来并命名为lab_operating.csv
for subject_id in tqdm(unique_subject_id,desc="processing by subject_id"):
    anesthesia_time_df_subject_id=anesthesia_time_df[anesthesia_time_df["subject_id"]==subject_id]
    lab_df_subject_id=lab_df[lab_df["subject_id"]==subject_id]
    if lab_df_subject_id.empty:
        continue
    lab_df_subject_id=lab_df_subject_id.sort_values("chart_time").reset_index(drop=True)
    times=lab_df_subject_id["chart_time"].values
    for _,row in anesthesia_time_df_subject_id.iterrows():
        t1,t2,op_id_val=row["anstart_time"],row["anend_time"],row["op_id"]
        left=np.searchsorted(times,t1,side="left")
        right=np.searchsorted(times,t2,side="right")
        if left>=right:
            continue
        part=lab_df_subject_id.iloc[left:right].copy()
        part["op_id"]=op_id_val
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

