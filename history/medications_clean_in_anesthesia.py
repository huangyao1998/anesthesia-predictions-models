"""
麻醉期间手术室数据清洗模块
负责清洗出subject_id对应麻醉时间段内的麻醉药物数据
"""
import pandas as pd
from pathlib import Path
import numpy as np
from tqdm import tqdm
# 导入药物文件（药物文件中主要包括患者术中、术后的药物使用记录（subject_id,chart_time,drug_name:药物名称,atc_code：药物编码）
medications_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\medications.csv")
medications_df=pd.read_csv(medications_path)
anesthesia_time_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\anesthesia_time.csv")
anesthesia_time_df=pd.read_csv(anesthesia_time_path)
# 导入麻醉时间表格
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")
# 建立存储术中手术室药物数据路径
save_folder.mkdir(parents=True,exist_ok=True)
output_file=save_folder/"medications_operating.csv"
unique_subject_id=anesthesia_time_df["subject_id"].unique()
print(f"{len(unique_subject_id)} unique subjects")
# 其余同lab_clean_in_anesthesia_time模块
all_matched_parts=[]
for subject_id in tqdm(unique_subject_id,desc="processing by subject_id"):
    anesthesia_time_df_subject_id=anesthesia_time_df[anesthesia_time_df["subject_id"]==subject_id]
    medications_df_subject_id=medications_df[medications_df["subject_id"]==subject_id]
    if medications_df_subject_id.empty:
        continue
    medications_df_subject_id=medications_df_subject_id.sort_values("chart_time").reset_index(drop=True)
    times=medications_df_subject_id["chart_time"].values
    for _,row in anesthesia_time_df_subject_id.iterrows():
        t1,t2,op_id_val=row["anstart_time"],row["anend_time"],row["op_id"]
        left=np.searchsorted(times,t1,side="left")
        right=np.searchsorted(times,t2,side="right")
        if left>=right:
            continue
        part=medications_df_subject_id.iloc[left:right].copy()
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



