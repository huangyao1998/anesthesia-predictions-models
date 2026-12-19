"""
麻醉前，麻醉期间，麻醉结束后时间段清理模块。
该模块用到的数据列简介：op_id：手术编号，每台手术单独编码，为唯一值，subject_id:患者编号，一个患者对应一个编号，但可重复出现(多次手术，多次入院）
admission_time:入院时间，orin_time:入手术室时间，anstart_time:麻醉开始时间，anend：麻醉结束时间，orout_time:出手术室时间，
discharge_time:出院时间。
时间格式：该患者第一次入院时间（admission_time)记录为0，其余时间以分钟记录为相对时间，如：入院后1752分钟后进入手术室，则
入手术室时间（orin_time):1752。
负责对麻醉前（admission_time——orin_time），麻醉期间（anstart_time———anend），麻醉结束后（orout_time——discharge_time）
时间段的时间逻辑进行判断是否有错误，时间是否存在空缺，时间断是否重叠，完善排查后对该条数据进行删除。
"""
import pandas as pd
from pathlib import Path
base_dir=Path(__file__).resolve().parents[2]
operations_path=base_dir/"demo_data"/"operations.csv"
operations_df=pd.read_csv(operations_path)
print(f"手术数据表格原有{len(operations_df)}条数据")
"""
排查并删除时间不符合流程逻辑的手术记录
"""
# 将手术表格中的时间列提取出来
check_cols=["admission_time","discharge_time","orin_time","orout_time","anstart_time","anend_time"]
# 如果其中有一个数据空缺，对该条手术记录进行删除
operations_clean_step01_df=operations_df.dropna(subset=check_cols,how="any")
print(f"文件经过第一步清洗，有{len(operations_clean_step01_df)}条数据")
# 时间逻辑排查条件（入院时间<=入手术室时间<=麻醉开始时间<=麻醉结束时间<=出手术室时间<=出院时间）
time_filter_mask=((operations_clean_step01_df["admission_time"]<operations_clean_step01_df["discharge_time"])&
                  (operations_clean_step01_df["orin_time"]<operations_clean_step01_df["orout_time"])&
                  (operations_clean_step01_df["anstart_time"]<operations_clean_step01_df["anend_time"])&
                  (operations_clean_step01_df["anstart_time"]>=operations_clean_step01_df["orin_time"])&
                  (operations_clean_step01_df["anend_time"]<=operations_clean_step01_df["orout_time"])&
                  (operations_clean_step01_df["orin_time"]>=operations_clean_step01_df["admission_time"])&
                  (operations_clean_step01_df["orout_time"]<=operations_clean_step01_df["discharge_time"]))
# 过滤符合时间逻辑的手术记录
operations_clean_step02_df=operations_clean_step01_df[time_filter_mask]
print(f"文件经过第二步清洗，有{len(operations_clean_step02_df)}条数据")
"""
将患者一次入院期间进行多次手术的记录进行删除
（原因：1.患者多次手术，间隔的数据是前一次手术的术后数据，又是下次手术的术前数据， 对于预测分组来说有泄露污染数据之嫌，故选择进行删除）
"""
#对表格按照患者编号，入院时间排序以便下一步分组计算
operations_clean_step02_df=operations_clean_step02_df.sort_values(by=["subject_id","admission_time"]).reset_index(drop=True)
#计算患者一次入院期间进行手术的台次
operation_counts=operations_clean_step02_df.groupby(["subject_id","admission_time"])["op_id"].transform("count")
#只保留患者一次入院期间进行一次手术的记录
operations_clean_step03_df=operations_clean_step02_df[operation_counts==1].reset_index(drop=True)
print(f"文件经过第三步清洗，有{len(operations_clean_step03_df)}条数据")
"""
检查一个患者有多次入院记录的时间段是否重叠，若有说明数据记录错误，但因为时间难以补缺或现有数据无法核实，予删除
"""
def step04_clean_for_overlapping(df):
    """
    检查一个患者多次入院记录的时间是否重叠
    首先检查一个患者有几条手术记录，如果只有一条直接标记为真
    如果有多条进入检查流程，按照第一排序：入院时间，第二排序：出院时间排序
    检查下一条的入院时间是否在上一条的出院时间之前，若在标记为假，若不在为真，若有假存在则该subject_id的记录全部予删除
    注：重叠入院数据处理应当保留正确记录，删除重复记录，并非同一subject_id的记录完全删除，经核查历史数据，到此步骤无有
    1个患者多次入院记录的数据，故未对代码逻辑进行改动，
    :param df:operations_clean_step03_df，完成时间数据逻辑清洗，一次入院多次手术记录清洗的数据
    :return:01_operations_clean，完成所有时间数据清洗步骤的表格，予保存
    """
    def valid_subject_id(g):
        if g["op_id"].nunique()==1:
            return True
        g_sorted=g.sort_values("admission_time")
        times=g_sorted[["admission_time","discharge_time"]].values
        for i in range(len(times)-1):
            if times[i][1]>times[i+1][0]:
                return False
        return True
    return df.groupby("subject_id").filter(valid_subject_id).reset_index(drop=True)
operations_clean_step04_df=step04_clean_for_overlapping(operations_clean_step03_df)
print(f"文件经过第四步清洗，有{len(operations_clean_step04_df)}条数据")
"""
按照入手术室前，麻醉期间，出手术室后3个时间段分布保存时间段数据，已便后续提取改时间段内的数据
"""
save_folder=base_dir/"temp_data"/"temp_clean_data"
save_folder.mkdir(parents=True,exist_ok=True)
operations_clean_step04_df.to_csv(save_folder/"01_operations_clean.csv",index=False)
print("01_operations_clean.csv已保存")
anesthesia_time_df=operations_clean_step04_df[["op_id","subject_id","anstart_time","anend_time"]]
anesthesia_time_df.to_csv(save_folder / "01_anesthesia_time.csv", index=False)
print("01_anesthesia_time.csv已保存")
before_operate_time_df=operations_clean_step04_df[["op_id","subject_id","admission_time","orin_time"]]
before_operate_time_df.to_csv(save_folder / "01_before_operate_time.csv", index=False)
print("01_before_operate_time.csv已保存")
after_operate_time_df=operations_clean_step04_df[["op_id","subject_id","orout_time","discharge_time"]]
after_operate_time_df.to_csv(save_folder / "01_after_operate_time.csv", index=False)
print("01_after_operate_time.csv已保存")







