import pandas as pd
from pathlib import Path
ward_vitals_before_operate_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\ward_vitals_before_operate.csv")
ward_vitals_before_operate_df=pd.read_csv(ward_vitals_before_operate_path)
ward_vitals_before_operate_df=ward_vitals_before_operate_df[ward_vitals_before_operate_df["item_name"].isin(["nibp_sbp","nibp_dbp","rr","hr","spo2","uo"])].copy()
ward_vitals_before_operate_df=ward_vitals_before_operate_df[["op_id","chart_time","item_name","value"]]
ward_vitals_before_operate_df=ward_vitals_before_operate_df.drop_duplicates(subset=["op_id","chart_time","item_name"],keep="last")
ward_vitals_before_operate_df=ward_vitals_before_operate_df.pivot(index=["op_id","chart_time"],columns="item_name",values="value").reset_index()
ward_vitals_before_operate_df=ward_vitals_before_operate_df.sort_values(by=["op_id","chart_time"])
cols_to_smooth=["nibp_sbp","nibp_dbp","rr","hr","spo2","uo"]
for col in cols_to_smooth:
    new_col_name=f"{col}_smooth"
    ward_vitals_before_operate_df[new_col_name]=ward_vitals_before_operate_df.groupby("op_id")[col].rolling(window=5,center=True,min_periods=1).mean().reset_index(level=0,drop=True)###对呼吸手术编号分组后进行平滑去噪
print("smooth is finished")
###对呼吸手术编号分组后进行平滑去噪
ward_vitals_before_operate_smooth_df=ward_vitals_before_operate_df.copy()
ward_vitals_before_operate_mean_df=ward_vitals_before_operate_smooth_df.groupby("op_id").agg(nibp_sbp_mean=("nibp_sbp","mean"),nibp_dbp_mean=("nibp_dbp","mean"),rr_mean=("rr","mean"),hr_mean=("hr","mean"),spo2_mean=("spo2","mean"),uo_mean=("uo","mean")).reset_index()
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\clean")
ward_vitals_before_operate_mean_df.to_csv(save_folder/"ward_vitals_before_operate_mean.csv")
print("ward_vitals_before_operate_mean saved")
ward_vitals_before_operate_mean_unique_df=ward_vitals_before_operate_mean_df[["op_id","nibp_dbp_mean","nibp_sbp_mean","rr_mean","hr_mean","spo2_mean","uo_mean"]].drop_duplicates(subset="op_id",keep="first").reset_index(drop=True)
ward_vitals_before_operate_mean_unique_df.to_csv(save_folder/"ward_vitals_before_operate_mean_unique.csv")
print("ward_vitals_before_operate_mean_unique saved")
lab_before_operate_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\lab_before_operate.csv")
lab_before_operate_df=pd.read_csv(lab_before_operate_path)
lab_before_operate_df=lab_before_operate_df[lab_before_operate_df["item_name"].isin(['glucose','aptt','ptinr','ast','alt','creatinine','platelet','sodium','chloride','wbc','hb','hct','alp','total_bilirubin','potassium','total_protein','bun','phosphorus','calcium','albumin','fibrinogen','ph','pao2','be','paco2','sao2','hco3','crp','lymphocyte','seg','ck','ckmb','troponin_i','lacate','ica','hba1c','troponin_t','d_dimer'])].copy()
lab_before_operate_df=lab_before_operate_df[["op_id","chart_time","item_name","value"]]
lab_before_operate_df=lab_before_operate_df.drop_duplicates(subset=["op_id","chart_time","item_name"],keep="last")
lab_before_operate_df=lab_before_operate_df.pivot(index=["op_id","chart_time"],columns="item_name",values="value").reset_index()
lab_before_operate_df=lab_before_operate_df.sort_values(by=["op_id","chart_time"])
cols_to_smooth=['glucose','aptt','ptinr','ast','alt','creatinine','platelet','sodium','chloride','wbc','hb','hct','alp','total_bilirubin','potassium','total_protein','bun','phosphorus','calcium','albumin','fibrinogen','ph','pao2','be','paco2','sao2','hco3','crp','lymphocyte','seg','ck','ckmb','troponin_i','lacate','ica','hba1c','troponin_t','d_dimer']
for col in cols_to_smooth:
    new_col_name=f"{col}_smooth"
    lab_before_operate_df[new_col_name]=lab_before_operate_df.groupby("op_id")[col].rolling(window=5,center=True,min_periods=1).mean().reset_index(level=0,drop=True)###对呼吸手术编号分组后进行平滑去噪
print("smooth is finished")
lab_before_operate_smooth_df=lab_before_operate_df.copy()
mean_columns={col:"mean" for col in cols_to_smooth}
lab_before_operate_mean_df=lab_before_operate_smooth_df.groupby("op_id").agg(mean_columns)
lab_before_operate_mean_df.columns=[f"{col}_mean" for col in lab_before_operate_mean_df.columns]
lab_before_operate_mean_df=lab_before_operate_mean_df.reset_index(drop=False)
lab_before_operate_mean_df.to_csv(save_folder/"lab_before_operate_mean.csv")
print("lab_before_operate_mean saved")
mean_cols_list=[f"{col}_mean" for col in cols_to_smooth]
lab_before_operate_mean_unique_df=lab_before_operate_mean_df.drop_duplicates(subset="op_id",keep="first").reset_index(drop=True)
lab_before_operate_mean_unique_df.to_csv(save_folder/"lab_before_operate_mean_unique.csv")
print("lab_before_operate_mean_unique saved")



