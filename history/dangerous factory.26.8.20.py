import pandas as pd
from pathlib import Path
operate_path = Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\data（origin）\operations.csv")###读取手术文件路径
operate_df = pd.read_csv(operate_path)###读取手术文件
operate_time_df = operate_df[["op_id", "subject_id", "orin_time", "orout_time", "admission_time", "discharge_time"]]###提取需要数据：“op_id”：手术编号，“subject_id":患者编号，"orin_time"：入手术室时间，“orout_time":出手术室时间，admission_time:入院时间，discharge_time:出院时间
subject_id_orin_time_min=operate_time_df.groupby(["subject_id","admission_time","discharge_time"])["orin_time"].idxmin()####将患者按照出入院时间分组后，筛选出该次住院期间的最后一次出手术时间
orin_time_result_df=operate_time_df.loc[subject_id_orin_time_min].copy()###筛选出最后出手术时间的所有行
orin_time_result_df["time_before_operate"]=orin_time_result_df["orin_time"]###将该列值付给新的一行，命名为ward_time
time_before_operate_df=orin_time_result_df.reset_index(drop=True)###重置索引
ids = time_before_operate_df[time_before_operate_df["orin_time"] <= time_before_operate_df["admission_time"]]["op_id"].tolist()###检测是否会有出手术时间大于出院时间的op_id
if len(ids) > 0:###如果有
    print(ids)###查看这些行
else:###如果没有
    print("no ids")###打印没有id
time_before_operate_df = time_before_operate_df[~time_before_operate_df["op_id"].isin(ids)].copy()###筛选出所有出手术时间在出院时间之前的手术id
duplicates = time_before_operate_df.duplicated(["subject_id", "time_before_operate"], keep=False)###去重
if duplicates.any():###如果有重复
    print("having same rows")###打印这些id
    print(duplicates)
else:###如果没有
    print("no rows")###打印没有
def has_overlap(group):###定义一个函数检测每段手术后在病房的住院时间是否有重叠
    group = group.sort_values("orin_time")###分组后出手术室时间按照升序排列
    return (group["orin_time"].shift(1) > group["time_before_operate"]).any()####如果同组id的下一次出手术室时间在这次出手术室之后,返回结果
overlap_by_subject_id = time_before_operate_df.groupby('subject_id').apply(has_overlap)###按照患者id分组后运行该检查条件
if overlap_by_subject_id.any():###如果存在这样的条目
    overlap_ids = overlap_by_subject_id[overlap_by_subject_id].index.tolist()###检索该行数据并赋值给overlap_ids
    print(f"overlap_ids：{overlap_ids}")###打印这些条目
else:###如果没有则打印没有
    print("no overlap_ids")
fasle_discharge_time_rows=time_before_operate_df[time_before_operate_df["orin_time"] <= time_before_operate_df["admission_time"]]###再次检查手术时间大于出院时间的op_id
if fasle_discharge_time_rows.empty:###如果没有打印没有
    print("no fasle_discharge_time_rows")
else:###如果有打印这些行
    print(fasle_discharge_time_rows["op_id"].tolist())
fasle_orin_time_rows=time_before_operate_df[time_before_operate_df["orout_time"] <= time_before_operate_df["orin_time"]]###再次检查入手术室时间大于出手术室时间时间的op_id
if fasle_orin_time_rows.empty:###如果没有打印没有
    print("no fasle_orin_time_rows")
else:###如果有打印这些行
    print(fasle_orin_time_rows["op_id"].tolist())
saver_folder = Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory")
time_before_operate_df.to_csv(saver_folder / "time_before_operate.csv", index=False)###保存
print("time_before_operate.csv saving")
