import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
anesthesia_time_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\anesthesia_time.csv")
anesthesia_time_df=pd.read_csv(anesthesia_time_path)
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")
save_folder.mkdir(parents=True,exist_ok=True)
output_file=save_folder/"lab_operating.csv"
lab_path=Path(r"C:\Users\黄尧\lDesktop\anesthesia  predictionmodels\anesthesia groups（operating）\labs.csv")
lab_df=pd.read_csv(lab_path)
unique_subject_id=anesthesia_time_df["subject_id"].unique()
print(f"{len(unique_subject_id)} unique subjects")
all_matched_parts=[]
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
    ####将在麻醉期间的lab数据导为一个新的表格
