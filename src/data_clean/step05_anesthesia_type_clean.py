"""
根据麻醉方式确定术中是否存在自主呼吸模块
预测项目存在对患者术中呼吸的预测，但术中是否存在自主呼吸对判断呼吸是否正常有影响，不可一概而论，故因分组，此步骤清洗即为之后术中呼吸分组做准备
注：op_id：手术编号列，antype：麻醉方式列，General：全身麻醉（自主呼吸可有可无），Neuraxial：神经阻滞，保留自主呼吸,MAC：监护麻醉,
保留自主呼吸，Regional：局部麻醉，保留自主呼吸，spo2：氧饱，etco2:呼吸末二氧化碳，若有表示使用呼吸机无自主呼吸。
"""
import pandas as pd
from pathlib import Path
base_dir=Path(__file__).resolve().parents[2]
operations_path=base_dir/"demo_data/operations.csv"
operations_df=pd.read_csv(operations_path)
#提取手术编号列和麻醉方式列
anesthesia_type_df=operations_df[["op_id","antype"]]
def check_and_duplicates_antype(df):
    """
    首先去重，其次检测是否存在重复的手术编号，然后查看麻醉方式
    """
    df=df.drop_duplicates(subset=["antype","op_id"],keep="first")
    op_id_count=df["op_id"].value_counts()
    duplicates_op_id=op_id_count[op_id_count>1]
    if not duplicates_op_id.empty:
        print(f"重复 op_id:{duplicates_op_id}")
    else:
        print("无重复 op_id")
    print("antype 种类：")
    print(df["antype"].unique())
    return df
anesthesia_type_df=check_and_duplicates_antype(df=anesthesia_type_df)
# 因全身麻醉，自主呼吸可有可无，故取出根据术中是否有呼吸末二氧化碳（呼吸末二氧化碳，为呼吸机指标，若有可确定患者术中无自主呼吸）判断是否存在自主呼吸
op_ids=anesthesia_type_df.loc[anesthesia_type_df["antype"]=="General","op_id"].tolist()
# 取出麻醉方式为全身麻醉的术中数据
vitals_path=base_dir/"temp_data/temp_clean_data/04_vitals_during_anesthesia_time_dup_clean.csv"
vitals_df=pd.read_csv(vitals_path)
vitals_for_judge_R_type=vitals_df[vitals_df["op_id"].isin(op_ids)]
def judge_R_type(item_name):
    """
    如果术中监测项目有氧饱和呼吸末二氧化碳，标签为“no_R"无自主呼吸，若只有氧饱，标签为"have_R"有自主呼吸
    """
    has_spo2="spo2" in item_name
    has_etco2="etco2" in item_name
    if has_spo2 and has_etco2:
        return "no_R"
    if has_spo2 and not has_etco2:
        return "have_R"
    return None
# 按照手术编号分组生成集合后进行判断，同时去除空值行
groups=vitals_for_judge_R_type.groupby("op_id")["item_name"].apply(set)
judge_R_map=groups.apply(judge_R_type)
judge_R_map=judge_R_map.dropna()
# 将麻醉方式为神经阻滞，监护麻醉，局部麻醉的手术记录打上“have_R"标签
anesthesia_type_df['antype_for_R_group']=anesthesia_type_df['op_id'].map(judge_R_map)
have_R_mask=['Neuraxial','MAC','Regional']
anesthesia_type_df.loc[anesthesia_type_df['antype'].isin(have_R_mask),"antype_for_R_group"]="have_R"
anesthesia_type_df=anesthesia_type_df[anesthesia_type_df["antype_for_R_group"].notna()]
print(f"have_R:{len(anesthesia_type_df[anesthesia_type_df["antype_for_R_group"]=="have_R"])}")
print(f"no_R:{len(anesthesia_type_df[anesthesia_type_df["antype_for_R_group"]=="no_R"])}")
anesthesia_type_df.to_csv(base_dir/"temp_data/temp_clean_data/06_anesthesia_type.csv",index=False)
print("文件已保存")
