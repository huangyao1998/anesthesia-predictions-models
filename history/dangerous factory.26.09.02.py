import pandas as pd
from pathlib import Path
import numpy as np
from numpy.random.mtrand import choice
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\classification")
lab_classification_labeled_path=base_dir/"lab_classification_labeled.csv"
lab_mean_classification_labeled_path=base_dir/"lab_mean_classification_labeled.csv"
operate_classification_labeled_path=base_dir/"operate_classification_labeled_clean.csv"
ward_vitals_classification_labeled_path=base_dir/"ward_vitals_classification_labeled.csv"
ward_vitals_mean_classification_labeled_path=base_dir/"ward_vitals_mean_classification_labeled.csv"
lab_classification_labeled_df=pd.read_csv(lab_classification_labeled_path)
lab_mean_classification_labeled_df=pd.read_csv(lab_mean_classification_labeled_path)
operate_classification_labeled_df=pd.read_csv(operate_classification_labeled_path)
ward_vitals_classification_labeled_df=pd.read_csv(ward_vitals_classification_labeled_path)
ward_vitals_mean_classification_labeled_df=pd.read_csv(ward_vitals_mean_classification_labeled_path)
operate_classification_labeled_df=operate_classification_labeled_df.rename(columns={"emop":"emop_label"})
lab_classification_labeled_df=lab_classification_labeled_df.filter(items=["op_id_analysis"]+list(lab_classification_labeled_df.filter(like="_label").columns))
lab_mean_classification_labeled_df=lab_mean_classification_labeled_df.filter(items=["op_id"]+list(lab_mean_classification_labeled_df.filter(like="_label").columns))
operate_classification_labeled_df=operate_classification_labeled_df.filter(items=["op_id"]+list(operate_classification_labeled_df.filter(like="_label").columns))
ward_vitals_classification_labeled_df=ward_vitals_classification_labeled_df.filter(items=["op_id"]+list(ward_vitals_classification_labeled_df.filter(like="_label").columns))
ward_vitals_mean_classification_labeled_df=ward_vitals_mean_classification_labeled_df.filter(items=["op_id"]+list(ward_vitals_mean_classification_labeled_df.filter(like="_label").columns))
lab_cols=["ck_analysis_label","ckmb_analysis_label","hba1c_analysis_label","crp_analysis_label","be_analysis_label","d_dimer_analysis_label",
                   "hco3_analysis_label","ica_analysis_label","lacate_analysis_label","paco2_analysis_label","pao2_analysis_label",
                   "ph_analysis_label","sao2_analysis_label","troponin_i_analysis_label","troponin_t_analysis_label"]
for col in lab_cols:
    max_val=lab_classification_labeled_df[col].max()
    lab_classification_labeled_df[f"{col}_x"]=lab_classification_labeled_df[col].fillna(max_val+1)
    max_val_mean=lab_mean_classification_labeled_df[col].max()
    lab_mean_classification_labeled_df[f"{col}_x"]=lab_mean_classification_labeled_df[col].fillna(max_val_mean+1)
ward_vitals_max_val=ward_vitals_classification_labeled_df["spo2_label"].max()
ward_vitals_classification_labeled_df["spo2_label_x"]=ward_vitals_classification_labeled_df["spo2_label"].fillna(ward_vitals_max_val)
ward_vitals_mean_max_val=ward_vitals_mean_classification_labeled_df["spo2_label"].max()
ward_vitals_mean_classification_labeled_df["spo2_label_x"]=ward_vitals_mean_classification_labeled_df["spo2_label"].fillna(ward_vitals_mean_max_val)
ward_vitals_before_operate_organized_wide_path=(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\clean\ward_vitals_before_operate_organized_wide.csv")
ward_vitals_before_operate_organized_wide_df=pd.read_csv(ward_vitals_before_operate_organized_wide_path)
gcs_v=ward_vitals_before_operate_organized_wide_df['gcs_v']
gcs_e=ward_vitals_before_operate_organized_wide_df['gcs_e']
gcs_m=ward_vitals_before_operate_organized_wide_df['gcs_m']
only_gcs_v_na=gcs_v.isna()&gcs_e.notna()&gcs_m.notna()
ward_vitals_before_operate_organized_wide_df["gcs"]=gcs_m+gcs_v+gcs_e
ward_vitals_before_operate_organized_wide_df.loc[only_gcs_v_na,"gcs"]=16
conditions=[ward_vitals_before_operate_organized_wide_df["gcs"].between(3,80),
            ward_vitals_before_operate_organized_wide_df["gcs"].between(9,12),
            ward_vitals_before_operate_organized_wide_df["gcs"].between(13,15),
            ward_vitals_before_operate_organized_wide_df["gcs"]==16,
            ward_vitals_before_operate_organized_wide_df["gcs"].isna()]
choices=[1,2,3,4,0]
ward_vitals_before_operate_organized_wide_df["gcs_label"]=np.select(conditions,choices,default=np.nan)
gcs_df=ward_vitals_before_operate_organized_wide_df[["op_id","gcs_label"]].copy()
ward_vitals_classification_labeled_df=pd.merge(ward_vitals_classification_labeled_df,gcs_df,on="op_id",how="left")
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory")
lab_classification_labeled_df.to_csv(save_folder/"lab_dangerous_factory.csv",index=False)
lab_mean_classification_labeled_df.to_csv(save_folder/"lab_mean_dangerous_factory.csv",index=False)
operate_classification_labeled_df.to_csv(save_folder/"operate_dangerous_factory.csv",index=False)
ward_vitals_classification_labeled_df.to_csv(save_folder/"ward_vitals_dangerous_factory.csv",index=False)
ward_vitals_mean_classification_labeled_df.to_csv(save_folder/"ward_vitals_mean_dangerous_factory.csv",index=False)
print("文件已保存")
lab_dangerous_factory_path=save_folder/"lab_dangerous_factory.csv"
lab_dangerous_factory_df=pd.read_csv(lab_dangerous_factory_path)
lab_dangerous_factory_df.rename(columns={"op_id_analysis":"op_id"},inplace=True)
lab_dangerous_factory_df.to_csv(save_folder/"lab_dangerous_factory.csv",index=False)
print("列名已修改")
lab_mean_dangerous_factory_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\lab_mean_dangerous_factory.csv")
lab_mean_dangerous_factory=pd.read_csv(lab_mean_dangerous_factory_path)
lab_factory_cols = [col for col in lab_mean_dangerous_factory.columns if "label" in str(col)]
lab_mean_dangerous_factory.rename(columns={col:f"{col}_mean" for col in lab_factory_cols},inplace=True)
lab_mean_dangerous_factory.to_csv(save_folder/"lab_mean_dangerous_factory.csv",index=False)
ward_vitals_mean_dangerous_factory_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\ward_vitals_mean_dangerous_factory.csv")
ward_vitals_mean_dangerous_factory=pd.read_csv(ward_vitals_mean_dangerous_factory_path)
ward_vitals_factory_cols = [col for col in ward_vitals_mean_dangerous_factory.columns if "label" in str(col)]
ward_vitals_mean_dangerous_factory.rename(columns={col:f"{col}_mean" for col in ward_vitals_factory_cols},inplace=True)
ward_vitals_mean_dangerous_factory.to_csv(save_folder/"ward_vitals_mean_dangerous_factory.csv",index=False)
print("列名已修改")
