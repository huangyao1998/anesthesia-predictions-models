import pandas as pd
from pathlib import Path
import numpy as np
ward_vitals_before_operated_organized_wide_df_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\clean\ward_vitals_before_operate_organized_wide.csv")
ward_vitals_before_operated_organized_wide_df=pd.read_csv(ward_vitals_before_operated_organized_wide_df_path)
df_gcs=ward_vitals_before_operated_organized_wide_df.loc[ward_vitals_before_operated_organized_wide_df["gcs_e"].notna(),["op_id","gcs_e","gcs_m","gcs_v"]]
print(df_gcs[["gcs_e","gcs_m","gcs_v"]].isna().sum())
df_gcs["gcs_t"]=df_gcs["gcs_e"]+df_gcs["gcs_m"]+df_gcs["gcs_v"].fillna(0)
df_gcs["gcs_t"]=df_gcs.apply(lambda row: str(int(row["gcs_t"]))+"T" if pd.isna(row["gcs_v"]) else row["gcs_t"], axis=1)
gcs_t_mapping=df_gcs.set_index("op_id")["gcs_t"].to_dict()
ward_vitals_before_operated_organized_wide_df["gcs_t"]=ward_vitals_before_operated_organized_wide_df["op_id"].map(gcs_t_mapping)
operate_clean_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\clean\operate_clean_total_df.csv")
operate_clean_df=pd.read_csv(operate_clean_path)
icd10_pcs_category_df=operate_clean_df["icd10_pcs"].drop_duplicates()
saver_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis")
ward_vitals_before_operated_organized_wide_df.to_csv(saver_folder/"ward_vitals_before_operated_organized_wide.csv",index=False)
print("文件已保存")
split_df=icd10_pcs_category_df.astype(str).apply(lambda x: pd.Series(list(x)))
for i in range(5):
    chars=split_df[i].dropna()
    digits=chars[chars.str.isdigit()].unique()
    letters=chars[chars.str.isalpha()].unique()
    print(f"第{i+1}位：")
    print(f"数字：{list(digits) if len(digits)>0 else '无'}")
    print(f"字母：{list(letters) if len(letters) > 0 else '无'}")
    print()
combinations=split_df.iloc[:,[1,3]].dropna().apply(lambda x:''.join(x),axis=1)
unique_combos=combinations.unique()
print(list(unique_combos))
icd10_pcs_dict_df_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\icd10_pcs_dict.csv")
icd10_pcs_dict_df=pd.read_csv(icd10_pcs_dict_df_path,encoding="gbk")
icd10_pcs_dict_df[f"col1_val"]=icd10_pcs_dict_df[f"col1_val"].astype(str).str.replace('.0','').str.strip()
dict1=dict(zip(icd10_pcs_dict_df["col1_val"],icd10_pcs_dict_df["col1_key"]))
dict2=dict(zip(icd10_pcs_dict_df["col3_val"],icd10_pcs_dict_df["col3_key"]))
dict3=dict(zip(icd10_pcs_dict_df["col4_val"],icd10_pcs_dict_df["col4_key"]))
dict4=dict(zip(icd10_pcs_dict_df["col5_val"],icd10_pcs_dict_df["col5_key"]))
print(dict3)
operate_clean_df["val1"]=operate_clean_df["icd10_pcs"].str[0]
operate_clean_df["val2"]=operate_clean_df["icd10_pcs"].str[1]
operate_clean_df["val3"]=operate_clean_df["icd10_pcs"].str[2]
operate_clean_df["val4"]=operate_clean_df["icd10_pcs"].str[3]
operate_clean_df["val5"]=operate_clean_df["icd10_pcs"].str[4]
operate_clean_df["val6"]=operate_clean_df["val2"]+operate_clean_df["val4"]
operate_clean_df["trans1"]=operate_clean_df["val1"].map(dict1)
operate_clean_df["trans2"]=operate_clean_df["val3"].map(dict2)
operate_clean_df["trans3"]=operate_clean_df["val6"].map(dict3)
operate_clean_df["trans4"]=operate_clean_df["val5"].map(dict4)
operate_clean_df["icd10_pcs_translated"]=operate_clean_df["trans1"]+operate_clean_df["trans4"]+operate_clean_df["trans3"]+operate_clean_df["trans2"]
icd10_pcs_translated_df=operate_clean_df[["icd10_pcs_translated","icd10_pcs"]]
icd10_pcs_category_df=pd.merge(icd10_pcs_category_df,icd10_pcs_translated_df,on="icd10_pcs",how="left")
icd10_pcs_category_df=icd10_pcs_translated_df.drop_duplicates(subset="icd10_pcs",keep="first")
icd10_pcs_category_df.to_csv(saver_folder/"icd10_pcs_category.csv",index=False)
print("文件已保存")


