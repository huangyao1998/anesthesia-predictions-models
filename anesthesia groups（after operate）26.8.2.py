from pathlib import Path
import pandas as pd
from tqdm import tqdm
ward_time_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\ward_time.csv")###导入术后时间文件路径
ward_time_df=pd.read_csv(ward_time_path)###读取术后时间文件
ward_vitals_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\data（origin）\ward_vitals.csv")###导入病房检测数据文件路径
ward_vitals_df=pd.read_csv(ward_vitals_path)###读取病房检测数据文件
lab_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\data（origin）\labs.csv")###导入实验室数据文件路径
lab_df=pd.read_csv(lab_path)###读取实验室检测文件
medications_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\data（origin）\medications.csv")###导入药物文件路径
medications_df=pd.read_csv(medications_path)###读取药物文件
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）")###建立存储路径
ward_time_df["subject_id"]=pd.to_numeric(ward_time_df["subject_id"],errors="coerce")###将术后时间表的患者id转换为数值
ward_time_df["ward_time"]=pd.to_numeric(ward_time_df["ward_time"],errors="coerce")###将术后时间表的出手术室时间转换为数值
ward_time_df=ward_time_df.dropna(subset=["subject_id","ward_time"])###将术后时间表空值去除
ward_time_df["subject_id"] = ward_time_df["subject_id"].astype("int64")
ward_time_df["ward_time"] = ward_time_df["ward_time"].astype("int64")
ward_vitals_df["subject_id"]=pd.to_numeric(ward_vitals_df["subject_id"],errors="coerce")###将病房数据表表的患者id转换为数值
ward_vitals_df["chart_time"]=pd.to_numeric(ward_vitals_df["chart_time"],errors="coerce")###将病房数据表表的数据记录时间转换为数值
ward_vitals_df=ward_vitals_df.dropna(subset=["subject_id","chart_time","item_name"])###将术后时间表空值去除
ward_vitals_df=ward_vitals_df[ward_vitals_df["chart_time"]>=0]###筛选出检测项目记录时间在入院之后的数据
#ward_vitals_df["subject_id"] = ward_vitals_df["subject_id"].astype("int64")
#ward_vitals_df["chart_time"] = ward_vitals_df["chart_time"].astype("int64")
ward_vitals_df_unique_subject_ids=ward_vitals_df["subject_id"].unique()###提取患者id用于下一步处理
all_ward_vitals_results=[]##建立空集用于存储每个患者id的处理结果
for sid in tqdm(ward_vitals_df_unique_subject_ids,desc="dealing subject_id",unit="row"):###数据量多加上进度条评估代码是否需优化
    ward_time_df_sub_sorted=ward_time_df[ward_time_df["subject_id"]==sid].sort_values("ward_time").reset_index(drop=True)###将每个患者id的出手术室时间按照检索时间升序排序
    ward_vitals_df_sub_sorted=ward_vitals_df[ward_vitals_df["subject_id"]==sid].sort_values("chart_time").reset_index(drop=True)###将每个患者id的检测数据按照检索时间升序排序
    if len(ward_vitals_df_sub_sorted)==0:###如果该患者id下没有数据跳过
        continue
    ward_vitals_backward=pd.merge_asof(ward_vitals_df_sub_sorted,ward_time_df_sub_sorted,left_on="chart_time",right_on="ward_time",direction="backward")###进行匹配，检测时间匹配检测之前最近的出手术室时间
    ward_vitals_forward=pd.merge_asof(ward_vitals_df_sub_sorted,ward_time_df_sub_sorted,left_on="chart_time",right_on="ward_time",direction="forward")###进行匹配，检测时间匹配检测之后最近的出手术室时间
    ward_vitals_backward_sub=ward_vitals_backward[(ward_vitals_backward["chart_time"]>ward_vitals_backward["ward_time"])&(ward_vitals_backward["chart_time"]<ward_vitals_backward["discharge_time"])].copy()###对匹配检测之前最近的出手术室时间的检测时间筛选出在出院之前的条目
    ward_vitals_forward_sub=ward_vitals_forward[(ward_vitals_forward["chart_time"]>ward_vitals_forward["ward_time"])&(ward_vitals_forward["chart_time"]<ward_vitals_forward["discharge_time"])].copy()###对匹配检测之后最近的出手术室时间的检测时间筛选出在出院之前的条目
    ward_vitals_result_sub=pd.concat([ward_vitals_forward_sub,ward_vitals_backward_sub],ignore_index=True)###合并筛选后的前向和后向筛选表
    ward_vitals_result_sub.rename(columns={"subject_id_x":"subject_id"},inplace=True)###重命名
    ward_vitals_result_sub=ward_vitals_result_sub.drop_duplicates(["subject_id","chart_time","item_name"],keep="first").reset_index(drop=True)##去重
    ward_vitals_after_operate_sub=ward_vitals_result_sub[["op_id","subject_id","chart_time","item_name","value","ward_time","discharge_time"]]###提取出需要的列
    if len(ward_vitals_after_operate_sub)>0:###如果筛选去重提取后有数据
        all_ward_vitals_results.append(ward_vitals_after_operate_sub)####保存到之前建立的空集里
ward_vitals_after_operate=pd.concat(all_ward_vitals_results,ignore_index=True)###合并集合
ward_vitals_after_operate=ward_vitals_after_operate.drop_duplicates(subset=["subject_id","chart_time","item_name"],keep="first").reset_index(drop=True)###再次去重避免合并中出现异常重复
ward_vitals_after_operate=ward_vitals_after_operate[["op_id","subject_id","item_name","chart_time","value","ward_time","discharge_time"]]###提取合并后的表需要的列
ward_vitals_after_operate.to_csv(save_folder / "ward_vitals_after_operate.csv",index=False)###保存
print("ward_vitals_after_operate.csv is saved")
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
    ward_time_df_sub_sorted=ward_time_df[ward_time_df["subject_id"]==sid].sort_values("ward_time").reset_index(drop=True)
    lab_df_sub_sorted=lab_df[lab_df["subject_id"]==sid].sort_values("chart_time").reset_index(drop=True)
    if len(lab_df_sub_sorted)==0:
        continue
    lab_backward=pd.merge_asof(lab_df_sub_sorted,ward_time_df_sub_sorted,left_on="chart_time",right_on="ward_time",direction="backward")
    lab_forward=pd.merge_asof(lab_df_sub_sorted,ward_time_df_sub_sorted,left_on="chart_time",right_on="ward_time",direction="forward")
    lab_backward_sub=lab_backward[(lab_backward["chart_time"]>lab_backward["ward_time"])&(lab_backward["chart_time"]<lab_backward["discharge_time"])].copy()
    lab_forward_sub=lab_forward[(lab_forward["chart_time"]>lab_forward["ward_time"])&(lab_forward["chart_time"]<lab_forward["discharge_time"])].copy()
    lab_result_sub=pd.concat([lab_forward_sub,lab_backward_sub],ignore_index=True)
    lab_result_sub.rename(columns={"subject_id_x":"subject_id"},inplace=True)
    lab_result_sub=lab_result_sub.drop_duplicates(["subject_id","chart_time","item_name"],keep="first").reset_index(drop=True)
    lab_after_operate_sub=lab_result_sub[["op_id","subject_id","chart_time","item_name","value","ward_time","discharge_time"]]
    if len(lab_after_operate_sub)>0:
        all_lab_results.append(lab_after_operate_sub)
lab_after_operate=pd.concat(all_lab_results,ignore_index=True)
lab_after_operate=lab_after_operate.drop_duplicates(subset=["subject_id","chart_time","item_name"],keep="first").reset_index(drop=True)
lab_after_operate=lab_after_operate[["op_id","subject_id","item_name","chart_time","value","ward_time","discharge_time"]]
lab_after_operate.to_csv(save_folder / "lab_after_operate.csv",index=False)
###以下处理药物项目表，逻辑、操作同病房检测表
medications_df["subject_id"]=pd.to_numeric(medications_df["subject_id"],errors="coerce")
medications_df["chart_time"]=pd.to_numeric(medications_df["chart_time"],errors="coerce")
medications_df=medications_df.dropna(subset=["subject_id","chart_time","drug_name"])
medications_df=medications_df[medications_df["chart_time"]>=0]
medications_df["subject_id"] = medications_df["subject_id"].astype("int64")
medications_df["chart_time"] = medications_df["chart_time"].astype("int64")
medications_df_unique_subject_ids=medications_df["subject_id"].unique()
all_medications_results=[]
for sid in tqdm(medications_df_unique_subject_ids,desc="dealing subject_id",unit="row"):
    ward_time_df_sub_sorted=ward_time_df[ward_time_df["subject_id"]==sid].sort_values("ward_time").reset_index(drop=True)
    medications_df_sub_sorted=medications_df[medications_df["subject_id"]==sid].sort_values("chart_time").reset_index(drop=True)
    if len(medications_df_sub_sorted)==0:
        continue
    medications_backward=pd.merge_asof(medications_df_sub_sorted,ward_time_df_sub_sorted,left_on="chart_time",right_on="ward_time",direction="backward")
    medications_forward=pd.merge_asof(medications_df_sub_sorted,ward_time_df_sub_sorted,left_on="chart_time",right_on="ward_time",direction="forward")
    medications_backward_sub=medications_backward[(medications_backward["chart_time"]>medications_backward["ward_time"])&(medications_backward["chart_time"]<medications_backward["discharge_time"])].copy()
    medications_forward_sub=medications_forward[(medications_forward["chart_time"]>medications_forward["ward_time"])&(medications_forward["chart_time"]<medications_forward["discharge_time"])].copy()
    medications_result_sub=pd.concat([medications_forward_sub,medications_backward_sub],ignore_index=True)
    medications_result_sub.rename(columns={"subject_id_x":"subject_id"},inplace=True)
    medications_result_sub=medications_result_sub.drop_duplicates(["subject_id","chart_time","drug_name"],keep="first").reset_index(drop=True)
    medications_after_operate_sub=medications_result_sub[["op_id","subject_id","chart_time","drug_name","route","atc_code","ward_time","discharge_time"]]
    if len(medications_after_operate_sub)>0:
        all_medications_results.append(medications_after_operate_sub)
medications_after_operate=pd.concat(all_medications_results,ignore_index=True)
medications_after_operate=medications_after_operate.drop_duplicates(subset=["subject_id","chart_time","drug_name"],keep="first").reset_index(drop=True)
medications_after_operate=medications_after_operate[["op_id","subject_id","drug_name","chart_time","route","atc_code","ward_time","discharge_time"]]
medications_after_operate.to_csv(save_folder / "medications_after_operate.csv",index=False)
print(f"ward_vitals_after_operate:{len(ward_vitals_after_operate)}")
print(f"lab_after_operate:{len(lab_after_operate)}")
print(f"medications_after_operate:{len(medications_after_operate)}")
###再次验证处理后每个表格检测项目、用药的记录是在出手术室后到出院前
judge_dfs={"ward_vitals_after_operate":ward_vitals_after_operate,"lab_after_operate":lab_after_operate,"medications_after_operate":medications_after_operate}
for fname,judge_df in judge_dfs.items():
    between=(judge_df["chart_time"]>judge_df["ward_time"])&(judge_df["chart_time"]<judge_df["discharge_time"])
    print(f"{fname} have {between.sum()} rows between ward_time and discharge_time")