import pandas as pd
from pathlib import Path
import numpy as np
from tqdm import tqdm
anesthesia_time_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\anesthesia_time.csv")
anesthesia_time_df=pd.read_csv(anesthesia_time_path)###导入麻醉时间数据
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")
save_folder.mkdir(parents=True,exist_ok=True)
output_file=save_folder/"vitals_operating.csv"###建立存储数据路径
vitals_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\vitals.csv")
vitals_df=pd.read_csv(vitals_path)###读取手术室数据表
unique_op_id=anesthesia_time_df["op_id"].unique()###“op_id"为手术id，每一个op_id代表独立的一台手术,清洗数据确认‘op_id’没有重复
print(f"{len(unique_op_id)} unique op_id")###检查数量
all_matched_parts=[]###建立空集用于保存每个“op_id”符合条件的数据
for op_id in tqdm(unique_op_id,desc="processing by op_id"):###遍历每一个op_id，同时因为op_id有13万条，加上进度条，查看进度
    anesthesia_time_df_op_id=anesthesia_time_df[anesthesia_time_df["op_id"]==op_id]###再次检查遍历的op_ids的值在对应的麻醉时间表中是否存在，并筛选出
    vitals_df_op_id=vitals_df[vitals_df["op_id"]==op_id]###检查数据表中的op_id在对应的麻醉时间表中是否存在，并筛选出
    if vitals_df_op_id.empty:
        continue###如果没有跳过进入下一个op_id
    vitals_df_op_id=vitals_df_op_id.sort_values("chart_time").reset_index(drop=True)###按照该行该数据的检测时间进行排序并重置索引
    times=vitals_df_op_id["chart_time"].values###将检测时间列的值提取出来
    for _,row in anesthesia_time_df_op_id.iterrows():###遍历筛选后的该op_id下的麻醉时间表
        t1,t2=row["anstart_time"],row["anend_time"]###给t1,t2赋值，t1是麻醉开始时间，t2是麻醉结束时间
        left=np.searchsorted(times,t1,side="left") ###筛选出第一个在麻醉开始时间之后的检测时间
        right=np.searchsorted(times,t2,side="right")###筛选出第一个在麻醉结束时间之后的检测时间
        if left>=right:
            continue###如果第一个在麻醉开始之后的检测时间在第一个在麻醉结束时间之后的检测时间的后面，这是不合理的这个数据跳过
        part=vitals_df_op_id.iloc[left:right].copy()###因为在判断前该表（vitals_op_id已经按照时间顺序排序了，把在麻醉结束和开始时间的行提取出来，生成一个新的df
        part["anstart_time"]=t1###生成一列麻醉开始时间，把t1的值付给新生成的“anstrat_time列
        part["anend_time"]=t2###生成一列麻醉结束时间，把t2的值付给新生成的“anend_time列
        all_matched_parts.append(part)###将该op_id下的符合条件的行存入该空集
if all_matched_parts:###如果该集合有数据
    print("合并所有匹配结果")
    result=pd.concat(all_matched_parts,ignore_index=True)###合并每个op_id符合条件的数据
    print(f"匹配成功{len(result)}行，正在导出")
    result.to_csv(output_file,index=False)###保存
    print("导出完成")
else:
    print("没有匹配任何记录，无文件生成")
    ####将在麻醉期间的vitals数据导为一个新的表格,官网记录vitals表格的数据均为手术室，但是手术室中有部分麻醉前数据为确保予整理