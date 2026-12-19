"""
麻醉时间段内数据清洗模块
负责清洗出患者在对应麻醉时间段内的实验室检查数据、手术室数据(避免混杂复苏室数据故清洗）、使用药物数据、
注：实验室检查数据：lab.csv(主要记录患者术中、术后的实验室检验数据，subject_id,chart_time:检查时间，item_name：检查项目，value：值）
药物数据：medications.csv(主要记录患者术中、术后的药物使用记录，subject_id,chart_time,drug_name:药物名称,atc_code：药物编码）
手术室数据：vitals.csv（主要记录手术过程中，患者在手术室中的数据，op_id，subject_id,chart_time,item_name,value）
函数逻辑：以时间表的op_id为主键，首先判断数据表中的op_id是否存在于对应时间表中，若不存在则跳过，若存在则进入下一步：再次判断时间表中的时间逻辑是否
符合流程逻辑（入院<=入手术室,麻醉开始<麻醉结束，出手术室<=出院），不符合跳过，符合则将数据表中的数据进行对应时间段的过滤）
"""
import pandas as pd
from pathlib import Path
import numpy as np
from tqdm import tqdm
base_dir=Path(__file__).resolve().parents[2]
# vitals清洗代码，因其有op_id，不用合并op_id
def data_clean_in_anesthesia_time_for_op_id(anesthesia_time_df,df,save_folder,name):
    """
    清洗麻醉时间段内的数据
    提取麻醉时间表里相关op_id的anstart_time和anend_time
    提取数据表里相关op_id的chart_time和item_name、value
    判断数据表里的相关实验室检查在不在对应麻醉时间段内并保存

    :param anesthesia_time_df: 患者及手术对应的麻醉时间段表
    :param df:准备清洗的数据文件
    :param save_folder:存储文件夹
    :param name:准备清洗的数据文件名称
    :return:在时间段内的数据
    """
    unique_op_id = anesthesia_time_df["op_id"].unique()
    all_matched_parts=[]
    for op_id in tqdm(unique_op_id,desc=f"processing by {name} op_id"):
        anesthesia_time_df_op_id=anesthesia_time_df[anesthesia_time_df["op_id"]==op_id]
        df_op_id= df[ df["op_id"]==op_id]
        if  df_op_id.empty:
             continue
        df_op_id=df_op_id.sort_values("chart_time").reset_index(drop=True)
        times=df_op_id["chart_time"].values
        for _,row in anesthesia_time_df_op_id.iterrows():
            t1,t2=row["anstart_time"],row["anend_time"]
            left=np.searchsorted(times,t1,side="left")
            right=np.searchsorted(times,t2,side="right")
            if left>=right:
                continue
            part=df_op_id.iloc[left:right].copy()
            part["anstart_time"]=t1
            part["anend_time"]=t2
            all_matched_parts.append(part)
    if all_matched_parts:
        print("合并所有匹配结果")
        result=pd.concat(all_matched_parts,ignore_index=True)
        print(f"匹配成功{len(result)}行，正在导出")
        result.to_csv(save_folder/f"02_{name}_during_anesthesia_time.csv",index=False)
        print("导出完成")
    else:
        print("没有匹配任何记录，无文件生成")
# lab、medications清洗代码，因其无op_id，故进行合并op_id
def data_clean_in_anesthesia_time_for_subject_id(anesthesia_time_df,df,save_folder,name):
    """
    清洗麻醉时间段内的数据
    提取麻醉时间表里相关op_id的anstart_time和anend_time
    提取数据表里相关op_id的chart_time和item_name、value
    判断数据表里的相关实验室检查在不在对应麻醉时间段内、合并对应的op_id并保存

    :param anesthesia_time_df: 患者及手术对应的麻醉时间段表
    :param df: 准备清洗的数据文件
    :param save_folder: 存储文件夹
    :param name: 准备清洗的数据文件名称
    :return: 在时间段内的数据
    """
    unique_subject_id = anesthesia_time_df["subject_id"].unique()
    all_matched_parts=[]
    for subject_id in tqdm(unique_subject_id,desc=f"processing by {name} subject_id"):
        anesthesia_time_df_subject_id=anesthesia_time_df[anesthesia_time_df["subject_id"]==subject_id]
        df_subject_id=df[df["subject_id"]==subject_id]
        if df_subject_id.empty:
            continue
        df_subject_id=df_subject_id.sort_values("chart_time").reset_index(drop=True)
        times=df_subject_id["chart_time"].values
        for _,row in anesthesia_time_df_subject_id.iterrows():
            t1,t2,op_id_val=row["anstart_time"],row["anend_time"],row["op_id"]
            left=np.searchsorted(times,t1,side="left")
            right=np.searchsorted(times,t2,side="right")
            if left>=right:
                continue
            part=df_subject_id.iloc[left:right].copy()
            part["op_id"]=op_id_val
            part["anstart_time"]=t1
            part["anend_time"]=t2
            all_matched_parts.append(part)
    if all_matched_parts:
        print("合并所有匹配结果")
        result=pd.concat(all_matched_parts,ignore_index=True)
        print(f"匹配成功{len(result)}行，正在导出")
        result.to_csv(save_folder/f"02_{name}_during_anesthesia_time.csv",index=False)
        print("导出完成")
    else:
        print("没有匹配任何记录，无文件生成")
# 根据对应数据表调包对应程序（麻醉期间）
anesthesia_time_path=base_dir/"temp_data"/"temp_clean_data"/"01_anesthesia_time.csv"
anesthesia_time_df=pd.read_csv(anesthesia_time_path)
save_folder=base_dir/"temp_data"/"temp_clean_data"
save_folder.mkdir(parents=True,exist_ok=True)
for data_df_path in base_dir.glob("demo_data/*.csv"):
    if data_df_path.name=="operations.csv" or data_df_path.name=="ward_vitals.csv":
        continue
    if "vitals" in data_df_path.name:
        data_df=pd.read_csv(data_df_path)
        data_name=Path(data_df_path.name).stem
        data_df=data_clean_in_anesthesia_time_for_op_id(anesthesia_time_df,data_df,save_folder,
                                                             name=data_name)
    else:
        data_df=pd.read_csv(data_df_path)
        data_name=Path(data_df_path.name).stem
        data_df=data_clean_in_anesthesia_time_for_subject_id(anesthesia_time_df,data_df,save_folder,
                                              name=data_name)
def data_clean_after_operate_time_for_subject_id( after_operate_time_df,df,save_folder,name):
    """
    清洗麻醉时间段内的数据
    提取麻醉时间表里相关op_id的anstart_time和anend_time
    提取数据表里相关op_id的chart_time和item_name、value
    判断数据表里的相关实验室检查在不在对应麻醉时间段内、合并对应的op_id并保存

    :param anesthesia_time_df: 患者及手术对应的麻醉时间段表
    :param df: 准备清洗的数据文件
    :param save_folder: 存储文件夹
    :param name: 准备清洗的数据文件名称
    :return: 在时间段内的数据
    """
    unique_subject_id =  after_operate_time_df["subject_id"].unique()
    all_matched_parts=[]
    for subject_id in tqdm(unique_subject_id,desc=f"processing by {name} subject_id"):
        after_operate_time_subject_id=after_operate_time_df[after_operate_time_df["subject_id"]==subject_id]
        df_subject_id=df[df["subject_id"]==subject_id]
        if df_subject_id.empty:
            continue
        df_subject_id=df_subject_id.sort_values("chart_time").reset_index(drop=True)
        times=df_subject_id["chart_time"].values
        for _,row in after_operate_time_subject_id.iterrows():
            t1,t2,op_id_val=row["orout_time"],row["discharge_time"],row["op_id"]
            left=np.searchsorted(times,t1,side="left")
            right=np.searchsorted(times,t2,side="right")
            if left>=right:
                continue
            part=df_subject_id.iloc[left:right].copy()
            part["op_id"]=op_id_val
            part["orout_time"]=t1
            part["discharge_time"]=t2
            all_matched_parts.append(part)
    if all_matched_parts:
        print("合并所有匹配结果")
        result=pd.concat(all_matched_parts,ignore_index=True)
        print(f"匹配成功{len(result)}行，正在导出")
        result.to_csv(save_folder/f"02_{name}_after_operate_time.csv",index=False)
        print("导出完成")
    else:
        print("没有匹配任何记录，无文件生成")
# 根据对应数据表调包对应程序（麻醉后）
after_operate_time_path=base_dir/"temp_data"/"temp_clean_data"/"01_after_operate_time.csv"
after_operate_time_df=pd.read_csv(after_operate_time_path)
save_folder=base_dir/"temp_data"/"temp_clean_data"
save_folder.mkdir(parents=True,exist_ok=True)
for data_df_path in base_dir.glob("demo_data/*.csv"):
    if data_df_path.name=="operations.csv" or data_df_path.name=="vitals.csv":
        continue
    else:
        data_df=pd.read_csv(data_df_path)
        data_name=Path(data_df_path.name).stem
        data_df=data_clean_after_operate_time_for_subject_id(after_operate_time_df,data_df,save_folder,
                                              name=data_name)
def data_clean_before_operate_time_for_subject_id( before_operate_time_df,df,save_folder,name):
    """
    清洗麻醉时间段内的数据
    提取麻醉时间表里相关op_id的anstart_time和anend_time
    提取数据表里相关op_id的chart_time和item_name、value
    判断数据表里的相关实验室检查在不在对应麻醉时间段内、合并对应的op_id并保存

    :param anesthesia_time_df: 患者及手术对应的麻醉时间段表
    :param df: 准备清洗的数据文件
    :param save_folder: 存储文件夹
    :param name: 准备清洗的数据文件名称
    :return: 在时间段内的数据
    """
    unique_subject_id =  before_operate_time_df["subject_id"].unique()
    all_matched_parts=[]
    for subject_id in tqdm(unique_subject_id,desc=f"processing by {name} subject_id"):
        before_operate_time_subject_id=before_operate_time_df[before_operate_time_df["subject_id"]==subject_id]
        df_subject_id=df[df["subject_id"]==subject_id]
        if df_subject_id.empty:
            continue
        df_subject_id=df_subject_id.sort_values("chart_time").reset_index(drop=True)
        times=df_subject_id["chart_time"].values
        for _,row in before_operate_time_subject_id.iterrows():
            t1,t2,op_id_val=row["admission_time"],row["orin_time"],row["op_id"]
            left=np.searchsorted(times,t1,side="left")
            right=np.searchsorted(times,t2,side="right")
            if left>=right:
                continue
            part=df_subject_id.iloc[left:right].copy()
            part["op_id"]=op_id_val
            part["admission_time"]=t1
            part["orin_time"]=t2
            all_matched_parts.append(part)
    if all_matched_parts:
        print("合并所有匹配结果")
        result=pd.concat(all_matched_parts,ignore_index=True)
        print(f"匹配成功{len(result)}行，正在导出")
        result.to_csv(save_folder/f"02_{name}_before_operate_time.csv",index=False)
        print("导出完成")
    else:
        print("没有匹配任何记录，无文件生成")
## 根据对应数据表调包对应程序（麻醉前）
before_operate_time_path=base_dir/"temp_data"/"temp_clean_data"/"01_before_operate_time.csv"
before_time_df=pd.read_csv(before_operate_time_path)
save_folder=base_dir/"temp_data"/"temp_clean_data"
save_folder.mkdir(parents=True,exist_ok=True)
for data_df_path in base_dir.glob("demo_data/*.csv"):
    if data_df_path.name=="operations.csv" or data_df_path.name=="vitals.csv":
        continue
    else:
        data_df=pd.read_csv(data_df_path)
        data_name=Path(data_df_path.name).stem
        data_df=data_clean_before_operate_time_for_subject_id(before_time_df,data_df,save_folder,
                                              name=data_name)



