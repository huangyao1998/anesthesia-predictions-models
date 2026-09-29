from pathlib import Path
import pandas as pd
from tqdm import tqdm
time_before_operate_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\time_before_operate.csv")###导入术后时间文件路径
time_before_operate_df=pd.read_csv(time_before_operate_path)###读取术后时间文件
ward_vitals_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\data（origin）\ward_vitals.csv")###导入病房检测数据文件路径
ward_vitals_df=pd.read_csv(ward_vitals_path)###读取病房检测数据文件
lab_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\data（origin）\labs.csv")###导入实验室数据文件路径
lab_df=pd.read_csv(lab_path)###读取实验室检测文件
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory")###建立存储路径
time_before_operate_df["subject_id"]=pd.to_numeric(time_before_operate_df["subject_id"],errors="coerce")###将术后时间表的患者id转换为数值
time_before_operate_df["time_before_operate"]=pd.to_numeric(time_before_operate_df["time_before_operate"],errors="coerce")###将术后时间表的出手术室时间转换为数值
time_before_operate_df=time_before_operate_df.dropna(subset=["subject_id","time_before_operate"])###将术后时间表空值去除
#ward_time_df["subject_id"] = ward_time_df["subject_id"].astype("int64")
#ward_time_df["ward_time"] = ward_time_df["ward_time"].astype("int64")
ward_vitals_df["subject_id"]=pd.to_numeric(ward_vitals_df["subject_id"],errors="coerce")###将病房数据表表的患者id转换为数值
ward_vitals_df["chart_time"]=pd.to_numeric(ward_vitals_df["chart_time"],errors="coerce")###将病房数据表表的数据记录时间转换为数值
ward_vitals_df=ward_vitals_df.dropna(subset=["subject_id","chart_time","item_name"])###将术后时间表空值去除
ward_vitals_df=ward_vitals_df[ward_vitals_df["chart_time"]>=0]###筛选出检测项目记录时间在入院之后的数据
#ward_vitals_df["subject_id"] = ward_vitals_df["subject_id"].astype("int64")
#ward_vitals_df["chart_time"] = ward_vitals_df["chart_time"].astype("int64")
ward_vitals_df_unique_subject_ids=ward_vitals_df["subject_id"].unique()###提取患者id用于下一步处理
all_ward_vitals_results=[]##建立空集用于存储每个患者id的处理结果
for sid in tqdm(ward_vitals_df_unique_subject_ids,desc="dealing subject_id",unit="row"):###数据量多加上进度条评估代码是否需优化
    time_before_operate_df_sub_sorted=time_before_operate_df[time_before_operate_df["subject_id"]==sid].sort_values("admission_time").reset_index(drop=True)###将每个患者id的出手术室时间按照检索时间升序排序
    ward_vitals_df_sub_sorted=ward_vitals_df[ward_vitals_df["subject_id"]==sid].sort_values("chart_time").reset_index(drop=True)###将每个患者id的检测数据按照检索时间升序排序
    if len(ward_vitals_df_sub_sorted)==0:###如果该患者id下没有数据跳过
        continue
    ward_vitals_backward=pd.merge_asof(ward_vitals_df_sub_sorted, time_before_operate_df_sub_sorted,left_on="chart_time",right_on="time_before_operate",direction="backward")###进行匹配，检测时间匹配检测之前最近的出手术室时间
    ward_vitals_forward=pd.merge_asof(ward_vitals_df_sub_sorted,time_before_operate_df_sub_sorted,left_on="chart_time",right_on="time_before_operate",direction="forward")###进行匹配，检测时间匹配检测之后最近的出手术室时间
    ward_vitals_backward_sub=ward_vitals_backward[(ward_vitals_backward["chart_time"]>ward_vitals_backward["admission_time"])&(ward_vitals_backward["chart_time"]<ward_vitals_backward["time_before_operate"])].copy()###对匹配检测之前最近的出手术室时间的检测时间筛选出在出院之前的条目
    ward_vitals_forward_sub=ward_vitals_forward[(ward_vitals_forward["chart_time"]>ward_vitals_forward["admission_time"])&(ward_vitals_forward["chart_time"]<ward_vitals_forward["time_before_operate"])].copy()###对匹配检测之后最近的出手术室时间的检测时间筛选出在出院之前的条目
    ward_vitals_result_sub=pd.concat([ward_vitals_forward_sub,ward_vitals_backward_sub],ignore_index=True)###合并筛选后的前向和后向筛选表
    ward_vitals_result_sub.rename(columns={"subject_id_x":"subject_id"},inplace=True)###重命名
    ward_vitals_result_sub=ward_vitals_result_sub.drop_duplicates(["subject_id","chart_time","item_name"],keep="first").reset_index(drop=True)##去重
    ward_vitals_after_operate_sub=ward_vitals_result_sub[["op_id","subject_id","chart_time","item_name","value","admission_time","time_before_operate"]]###提取出需要的列
    if len(ward_vitals_after_operate_sub)>0:###如果筛选去重提取后有数据
        all_ward_vitals_results.append(ward_vitals_after_operate_sub)####保存到之前建立的空集里
ward_vitals_before_operate=pd.concat(all_ward_vitals_results,ignore_index=True)###合并集合
ward_vitals_before_operate=ward_vitals_before_operate.drop_duplicates(subset=["subject_id","chart_time","item_name"],keep="first").reset_index(drop=True)###再次去重避免合并中出现异常重复
ward_vitals_before_operate=ward_vitals_before_operate[["op_id","subject_id","item_name","chart_time","value","admission_time","time_before_operate"]]###提取合并后的表需要的列
ward_vitals_before_operate.to_csv(save_folder / "ward_vitals_before_operate.csv",index=False)###保存
print("ward_vitals_before_operate.csv is saved")
###以下处理实验室检测项目表，逻辑、操作同上
lab_df["subject_id"]=pd.to_numeric(lab_df["subject_id"],errors="coerce")
lab_df["chart_time"]=pd.to_numeric(lab_df["chart_time"],errors="coerce")
lab_df=lab_df.dropna(subset=["subject_id","chart_time","item_name"])
lab_df=lab_df[lab_df["chart_time"]>=0]
#lab_df["subject_id"] = lab_df["subject_id"].astype("int64")
#lab_df["chart_time"] = lab_df["chart_time"].astype("int64")
lab_df_unique_subject_ids=lab_df["subject_id"].unique()
all_lab_results=[]
for sid in tqdm(lab_df_unique_subject_ids,desc="dealing subject_id",unit="row"):
    time_before_operate_df_sub_sorted=time_before_operate_df[time_before_operate_df["subject_id"]==sid].sort_values("admission_time").reset_index(drop=True)
    lab_df_sub_sorted=lab_df[lab_df["subject_id"]==sid].sort_values("chart_time").reset_index(drop=True)
    if len(lab_df_sub_sorted)==0:
        continue
    lab_backward=pd.merge_asof(lab_df_sub_sorted, time_before_operate_df_sub_sorted,left_on="chart_time",right_on="time_before_operate",direction="backward")
    lab_forward=pd.merge_asof(lab_df_sub_sorted,time_before_operate_df_sub_sorted,left_on="chart_time",right_on="time_before_operate",direction="forward")
    lab_backward_sub=lab_backward[(lab_backward["chart_time"]>lab_backward["admission_time"])&(lab_backward["chart_time"]<lab_backward["time_before_operate"])].copy()
    lab_forward_sub=lab_forward[(lab_forward["chart_time"]>lab_forward["admission_time"])&(lab_forward["chart_time"]<lab_forward["time_before_operate"])].copy()
    lab_result_sub=pd.concat([lab_forward_sub,lab_backward_sub],ignore_index=True)
    lab_result_sub.rename(columns={"subject_id_x":"subject_id"},inplace=True)
    lab_result_sub=lab_result_sub.drop_duplicates(["subject_id","chart_time","item_name"],keep="first").reset_index(drop=True)
    lab_before_operate_sub=lab_result_sub[["op_id","subject_id","chart_time","item_name","value","admission_time","time_before_operate"]]
    if len(lab_before_operate_sub)>0:
        all_lab_results.append(lab_before_operate_sub)
lab_before_operate=pd.concat(all_lab_results,ignore_index=True)
lab_before_operate=lab_before_operate.drop_duplicates(subset=["subject_id","time_before_operate","item_name"],keep="first").reset_index(drop=True)
lab_before_operate=lab_before_operate[["op_id","subject_id","item_name","chart_time","value","admission_time","time_before_operate"]]
lab_before_operate.to_csv(save_folder / "lab_before_operate.csv",index=False)
print(f"ward_vitals_after_operate:{len(ward_vitals_before_operate)}")
print(f"lab_after_operate:{len(lab_before_operate)}")
###再次验证处理后每个表格检测项目、用药的记录是在出手术室后到出院前
judge_dfs={"ward_vitals_before_operate":ward_vitals_before_operate,"lab_before_operate":lab_before_operate}
for fname,judge_df in judge_dfs.items():
    between=(judge_df["chart_time"]>judge_df["admission_time"])&(judge_df["chart_time"]<judge_df["time_before_operate"])
    print(f"{fname} have {between.sum()} rows between admission_time and time_before_operate")