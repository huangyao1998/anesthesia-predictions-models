"""
术后安全分组模块
目的:将术后分为术后不安全组和安全组，又将安全组按照术后是否使用止痛药物分为有无疼痛组，是否使用消化药物分为是否消化不良组，及是否使用循环药物分为是否循环稳定组
原因：生命安全的优先级高于术后并发症，故先分出术后不安全组，安全组才有资格讨论术后生存质量的改善
"""

import pandas as pd
from pathlib import Path
base_dir=Path(__file__).resolve().parents[2]
save_folder=base_dir/"temp_data/temp_divide_group/temp_safe_groups"
save_folder.mkdir(parents=True,exist_ok=True)
results_save_folder=base_dir/"results"
results_save_folder.mkdir(parents=True,exist_ok=True)
ward_vitals_after_operate_path=base_dir/"temp_data/temp_clean_data/04_ward_vitals_after_operate_time_dup_clean.csv"
ward_vitals_after_operate_df=pd.read_csv(ward_vitals_after_operate_path)
# 将术后术后使用肾透析，体外膜肺氧合，主动脉球囊反博，呼吸机，术后入icu，院内死亡均视为术后不安全组
ward_vitals_after_operate_unsafe_df=ward_vitals_after_operate_df[ward_vitals_after_operate_df["item_name"].isin(["crrt","ecmo","iabp","vent"])].copy()
ward_vitals_after_operate_unsafe_group=ward_vitals_after_operate_unsafe_df[["op_id"]].drop_duplicates(subset="op_id",keep="last")
operate_clean_path=base_dir/"temp_data/temp_clean_data/01_operations_clean.csv"
operate_clean_df=pd.read_csv(operate_clean_path)
icu_time_mask=(operate_clean_df["icuin_time"]>=operate_clean_df["orout_time"])&(operate_clean_df["icuout_time"]<=operate_clean_df["discharge_time"])
in_hospital_death_time_mask=(operate_clean_df["inhosp_death_time"]>=operate_clean_df["orout_time"])&(operate_clean_df["inhosp_death_time"]<=operate_clean_df["discharge_time"])
icu_after_operate=operate_clean_df[icu_time_mask]
death_in_hospital=operate_clean_df[in_hospital_death_time_mask]
unsafe_verification_df=pd.concat([death_in_hospital,icu_after_operate])
unsafe_verification_group=unsafe_verification_df[["op_id"]].drop_duplicates(subset="op_id",keep="last")
ward_vitals_after_operate_unsafe_group=pd.concat([ward_vitals_after_operate_unsafe_group,unsafe_verification_group])
ward_vitals_after_operate_unsafe_group=ward_vitals_after_operate_unsafe_group.drop_duplicates()
ward_vitals_after_operate_unsafe_group.to_csv(save_folder/"ward_vitals_after_operate_safety_unsafe_group.csv",index=False)
print(f"术后不安全组已保存，总数：{len(ward_vitals_after_operate_unsafe_group)}")
# 其余归类为安全组
ward_vitals_after_operate_safe_df=ward_vitals_after_operate_df[~ward_vitals_after_operate_df["op_id"].isin(ward_vitals_after_operate_unsafe_group)].copy()
ward_vitals_after_operate_safe_group=ward_vitals_after_operate_safe_df[["op_id"]].drop_duplicates(subset="op_id",keep="last")
ward_vitals_after_operate_safe_group.to_csv(save_folder/"ward_vitals_after_operate_safety_safe_group.csv",index=False)
print(f"术后安全组总数：{len(ward_vitals_after_operate_safe_group)}")
medications_after_operate_time_path=base_dir/"temp_data/temp_clean_data/04_medications_after_operate_time_dup_clean.csv"
medications_after_operate_time_df=pd.read_csv(medications_after_operate_time_path)
medications_after_operate_time_df["op_id"]=medications_after_operate_time_df["op_id"].astype("int64")
medications_after_operate_time_df=medications_after_operate_time_df[medications_after_operate_time_df["op_id"].isin(ward_vitals_after_operate_safe_group["op_id"])].copy()
safety_groups_medications_category_path=base_dir/"dictionaries/safety_groups_medications_category.csv"
safety_groups_medications_category=pd.read_csv(safety_groups_medications_category_path,encoding="gbk")
# 统计术后安全组多少患者经历疼痛，循环不稳，消化不良等问题，并将其各二分类为2组作为术后分组
# 规则：根据药物目录的分组(safety_groups_medications_category.csv)给术后患者进行分组，若患者使用疼痛药物其label为pain，若有其他药物记录则该患者对应行根据药物名称对应为cycle,digest
group_labels=["pain","cycle","digest"]
for group_label in group_labels:
    label_category=safety_groups_medications_category[safety_groups_medications_category["group"]==group_label]["drug_name"]
    mask=medications_after_operate_time_df["drug_name"].isin(label_category)
    medications_after_operate_time_df.loc[mask,"drug_name"]=group_label
def safe_groups_divide_label(x):
     pain=(x=="pain")
     cycle=(x=="cycle")
     digest=(x=="digest")
     if pain:
        return "pain"
     if cycle:
         return "cycle"
     if digest:
         return "digest"
medications_after_operate_time_df["label"]=medications_after_operate_time_df["drug_name"].transform(safe_groups_divide_label)
# 提取疼痛组（术后有止痛药物使用的op_id),无疼痛组（无止痛药物记录），其余2组有无规则划分如前
safe_pain_df=medications_after_operate_time_df[medications_after_operate_time_df["label"]=="pain"]
safe_cycle_df=medications_after_operate_time_df[medications_after_operate_time_df["label"]=="cycle"]
safe_digest_df=medications_after_operate_time_df[medications_after_operate_time_df["label"]=="digest"]
safe_pain_df=safe_pain_df[["op_id"]].drop_duplicates()
safe_pain_df.to_csv(save_folder/"safe_pain.csv",index=False)
print(f"safe_pain_group已保存，共{len(safe_pain_df)}条")
safe_cycle_df=safe_cycle_df[["op_id"]].drop_duplicates()
safe_cycle_df.to_csv(save_folder/"safe_cycle.csv",index=False)
print(f"safe_cycle_group已保存，共{len(safe_cycle_df)}条")
safe_digest_df=safe_digest_df[["op_id"]].drop_duplicates()
safe_digest_df.to_csv(save_folder/"safe_digest.csv",index=False)
print(f"safe_digest_group已保存，共{len(safe_digest_df)}条")
medications_after_operate_op_id=medications_after_operate_time_df["op_id"].drop_duplicates()
safe_no_pain_df=medications_after_operate_op_id[~medications_after_operate_time_df["op_id"].isin(safe_pain_df["op_id"])].copy()
safe_no_pain_df.to_csv(save_folder/"safe_no_pain.csv",index=False)
print(f"safe_no_pain_group已保存，共{len(safe_no_pain_df)}条")
safe_no_cycle_df=medications_after_operate_op_id[~medications_after_operate_time_df["op_id"].isin(safe_cycle_df["op_id"])].copy()
safe_no_cycle_df.to_csv(save_folder/"safe_no_cycle.csv",index=False)
print(f"safe_no_cycle_group已保存，共{len(safe_no_cycle_df)}条")
safe_no_digest_df=medications_after_operate_op_id[~medications_after_operate_time_df["op_id"].isin(safe_digest_df["op_id"])].copy()
safe_no_digest_df.to_csv(save_folder/"safe_no_digest.csv",index=False)
print(f"safe_no_digest_group已保存，共{len(safe_no_digest_df)}条")




