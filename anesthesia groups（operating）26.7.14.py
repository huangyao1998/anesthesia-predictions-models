import pandas as pd
from pathlib import Path
import numpy as np
from tqdm import tqdm
medications_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\medications.csv")
medications_df=pd.read_csv(medications_path)###导入药物表格
anesthesia_time_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\anesthesia_time.csv")
anesthesia_time_df=pd.read_csv(anesthesia_time_path)###导入麻醉时间表格
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")
save_folder.mkdir(parents=True,exist_ok=True)
output_file=save_folder/"medications_operating.csv"###建立储存数据路径
unique_subject_id=anesthesia_time_df["subject_id"].unique()###取出麻醉时间表格的subject_id
print(f"{len(unique_subject_id)} unique subjects")###查看总数
all_matched_parts=[]###建立空集用于保存每个“subject_id”符合条件的数据
for subject_id in tqdm(unique_subject_id,desc="processing by subject_id"):###遍历每一个subject_id，同时因为op_id有9万条，加上进度条，查看进度
    anesthesia_time_df_subject_id=anesthesia_time_df[anesthesia_time_df["subject_id"]==subject_id]##再次检查遍历的subject_ids的值在对应的麻醉时间表中是否存在，并筛选出
    medications_df_subject_id=medications_df[medications_df["subject_id"]==subject_id]###检查药物表中的subject_id在对应的麻醉时间表中是否存在，并筛选出
    if medications_df_subject_id.empty:
        continue###如果没有跳过进入下一个subject_id
    medications_df_subject_id=medications_df_subject_id.sort_values("chart_time").reset_index(drop=True)###按照该行该药物的使用时间进行排序并重置索引
    times=medications_df_subject_id["chart_time"].values###将药物使用列的值提取出来
    for _,row in anesthesia_time_df_subject_id.iterrows():##遍历筛选后的该subject_id下的麻醉时间表
        t1,t2,op_id_val=row["anstart_time"],row["anend_time"],row["op_id"]###给t1,t2赋值，t1是麻醉开始时间，t2是麻醉结束时间，op_id是手术编号
        left=np.searchsorted(times,t1,side="left")###筛选出第一个在麻醉开始时间之后的药物使用时间
        right=np.searchsorted(times,t2,side="right")###筛选出第一个在麻醉结束时间之后的药物使用时间
        if left>=right:
            continue###如果第一个在麻醉开始之后的检测时间在第一个在麻醉结束时间之后的检测时间的后面，这是不合理的这个数据跳过
        part=medications_df_subject_id.iloc[left:right].copy()###因为在判断前该表（medications_op_id已经按照时间顺序排序了，把在麻醉结束和开始时间的行提取出来，生成一个新的df
        part["op_id"]=op_id_val###生成一列手术id，把收缩id的值付给新生成的“op_id列
        part["anstart_time"]=t1###生成一列麻醉开始时间，把t1的值付给新生成的“anstrat_time"列
        part["anend_time"]=t2###生成一列麻醉开始时间，把t1的值付给新生成的“anend_time"列
        all_matched_parts.append(part)###将该op_id下的符合条件的行存入该空集
if all_matched_parts:
    print("合并所有匹配结果")
    result=pd.concat(all_matched_parts,ignore_index=True)##合并每个subject_id符合条件的数据
    print(f"匹配成功{len(result)}行，正在导出")
    result.to_csv(output_file,index=False)
    print("导出完成")
else:
    print("没有匹配任何记录，无文件生成")
    ####将在麻醉期间的medications数据导为一个新的表格


