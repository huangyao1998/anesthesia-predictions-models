import pandas as pd
from pathlib import Path
base_dir=Path(__file__).resolve().parents[2]
operations_path=base_dir/"demo_data/operations.csv"
operations_df=pd.read_csv(operations_path)
anesthesia_type_df=operations_df[["op_id","antype"]]
def check_and_duplicates_antype(df):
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
op_ids=anesthesia_type_df.loc[anesthesia_type_df["antype"]=="General","op_id"].tolist()
vitals_path=base_dir/"temp_data/temp_clean_data/04_vitals_during_anesthesia_time_dup_clean.csv"
vitals_df=pd.read_csv(vitals_path)
vitals_for_judge_R_type=vitals_df[vitals_df["op_id"].isin(op_ids)]
def judge_R_type(item_name):
    has_spo2="spo2" in item_name
    has_etco2="etco2" in item_name
    if has_spo2 and has_etco2:
        return "no_R"
    if has_spo2 and not has_etco2:
        return "have_R"
    return None
groups=vitals_for_judge_R_type.groupby("op_id")["item_name"].apply(set)
judge_R_map=groups.apply(judge_R_type)
judge_R_map=judge_R_map.dropna()
anesthesia_type_df['antype_for_R_group']=anesthesia_type_df['op_id'].map(judge_R_map)
have_R_mask=['Neuraxial','MAC','Regional']
anesthesia_type_df.loc[anesthesia_type_df['antype'].isin(have_R_mask),"antype_for_R_group"]="have_R"
anesthesia_type_df=anesthesia_type_df[anesthesia_type_df["antype_for_R_group"].notna()]
print(f"have_R:{len(anesthesia_type_df[anesthesia_type_df["antype_for_R_group"]=="have_R"])}")
print(f"no_R:{len(anesthesia_type_df[anesthesia_type_df["antype_for_R_group"]=="no_R"])}")
anesthesia_type_df.to_csv(base_dir/"temp_data/temp_clean_data/06_anesthesia_type.csv",index=False)
print("文件已保存")
