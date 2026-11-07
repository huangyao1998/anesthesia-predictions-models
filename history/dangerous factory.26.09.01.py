import pandas as pd
from pathlib import Path
import numpy as np
operate_dangerous_factory_clean_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\operate_dangerous_factory_clean.csv")
operate_dangerous_factory_clean_df=pd.read_csv(operate_dangerous_factory_clean_path,encoding="utf-8")
operate_classification=operate_dangerous_factory_clean_df[["op_id","sex","asa","emop","antype","BMI","grade"]].copy()
operate_classification["asa"]=operate_classification["asa"].map({1:'a',2:'b',3:'c',4:'d',5:'f',6:'g'})
operate_classification["BMI"]=operate_classification["BMI"].round(1)
ward_vitals_before_operate_mean_unique_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\ward_vitals_before_operate_mean_unique.csv")
ward_vitals_before_operate_mean_unique_df=pd.read_csv(ward_vitals_before_operate_mean_unique_path)
ward_vitals_mean_classification=ward_vitals_before_operate_mean_unique_df[["op_id","nibp_dbp_mean","nibp_sbp_mean","rr_mean","hr_mean","spo2_mean"]].copy()
cols1=["nibp_dbp_mean","nibp_sbp_mean","rr_mean","hr_mean","spo2_mean"]
ward_vitals_mean_classification[cols1]=ward_vitals_mean_classification[cols1].round(0).astype("Int64")
ward_vitals_mean_classification.columns=[col.replace("_mean","") for col in ward_vitals_mean_classification.columns]
ward_vitals_before_operated_organized_wide_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\ward_vitals_before_operated_organized_wide.csv")
ward_vitals_before_operated_organized_wide_df=pd.read_csv(ward_vitals_before_operated_organized_wide_path)
ward_vitals_classification=ward_vitals_before_operated_organized_wide_df[["op_id","bt","crrt","ecmo","fio2","hr","iabp","nibp_dbp","nibp_sbp","rr","spo2","gcs_e","gcs_m","gcs_v","vent"]].copy()
cols2=["vent","crrt","iabp","ecmo","gcs_e","gcs_m","fio2","gcs_v"]
ward_vitals_classification[cols2]=ward_vitals_classification[cols2].fillna("0")
ward_vitals_classification["fio2"]=ward_vitals_classification["fio2"].apply(lambda x:1 if x!= 0 else 0)
lab_before_operate_organized_wide_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\lab_before_operate_organized_wide.csv")
lab_before_operate_organized_wide_df=pd.read_csv(lab_before_operate_organized_wide_path)
sex_df=operate_dangerous_factory_clean_df[["op_id","sex"]]
lab_before_operate_organized_wide_df=pd.merge(lab_before_operate_organized_wide_df,sex_df,how="left",on="op_id")
lab_before_operate_organized_wide_df.columns=[col +"_analysis" for col in lab_before_operate_organized_wide_df.columns]
lab_classification=lab_before_operate_organized_wide_df.copy()
lab_before_operate_mean_unique_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\lab_before_operate_mean_unique.csv")
lab_before_operate_mean_unique_df=pd.read_csv(lab_before_operate_mean_unique_path)
lab_before_operate_mean_unique_df.columns=[col.replace("_mean","_analysis") for col in lab_before_operate_mean_unique_df.columns]
lab_mean_classification=lab_before_operate_mean_unique_df.copy()
def apply_label(df,rules_df):
    operate_items=set(rule_df["item"].unique())
    for col in df.columns:
        if col in operate_items:
            item_rules=rules_df[rules_df["item"]==col]
            def get_label(value):
                if pd.isna(value):
                    return None
                for _,row in item_rules.iterrows():
                    rule_type=row["type"]
                    match_value=row["value"]
                    if rule_type=="numeric":
                        lower=row["lower"]
                        upper=row["upper"]
                        if lower<=value<=upper:
                            return row["label"]
                    elif rule_type=="categorical":
                        if str(value)==str(match_value):
                            return row["label"]
                return None
            df[f"{col}_label"]=df[col].apply(get_label)
    return df
rule_df_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\label_rules.csv")
rule_df=pd.read_csv(rule_df_path)
save_folder2=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\classification")
operate_classification=apply_label(operate_classification,rule_df)
operate_classification.loc[(operate_classification["asa"].isna())&(operate_classification["emop"]==1),"asa"]="E"
operate_classification_labeled=apply_label(operate_classification,rule_df)
operate_classification_labeled.to_csv(save_folder2 / "operate_classification_labeled_clean.csv",index=False)
print("文件已保存")
ward_vitals_classification_labeled=apply_label(ward_vitals_classification,rule_df)
ward_vitals_classification_labeled.to_csv(save_folder2 / "ward_vitals_classification_labeled.csv",index=False)
print("文件已保存")
ward_vitals_mean_classification_labeled=apply_label(ward_vitals_mean_classification,rule_df)
ward_vitals_mean_classification_labeled.to_csv(save_folder2/"ward_vitals_mean_classification_labeled.csv",index=False)
print("文件已保存")
def apply_label_lab(df,rules_df):
    operate_items=set(rule_df["item"].unique())
    for col in df.columns:
        if col in operate_items:
            item_rules=rules_df[rules_df["item"]==col]
            def get_label_lab(value,sex_value):
                if pd.isna(value):
                    return None
                for _,row in item_rules.iterrows():
                    rule_type=row["type"]
                    match_value=row["value"]
                    if rule_type=="numeric":
                        lower=row["lower"]
                        upper=row["upper"]
                        if lower<=value<=upper:
                            return row["label"]
                    elif rule_type=="categorical":
                        if str(value)==str(match_value):
                            return row["label"]
                    elif rule_type=="numeric_sex":
                        if sex_value=='F':
                            lower=row["lower_F"]
                            upper=row["upper_F"]
                            if lower <= value <= upper:
                                return row["label"]
                        elif sex_value=='M':
                             lower=row["lower_M"]
                             upper=row["upper_M"]
                             if lower <= value <= upper:
                                return row["label"]
                return None
            df[f"{col}_label"]=df.apply(lambda row: get_label_lab(row[col],row.get("sex_analysis")),axis=1)
    return df
lab_classification_labeled=apply_label_lab(lab_classification,rule_df)
lab_classification_labeled.to_csv(save_folder2/"lab_classification_labeled.csv")
print("文件已保存")
lab_mean_classification_labeled=apply_label_lab(lab_mean_classification,rule_df)
lab_mean_classification_labeled.to_csv(save_folder2/"lab_mean_classification_labeled.csv",index=False)
print("文件已保存")