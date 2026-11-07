import pandas as pd
from pathlib import Path
from tqdm import tqdm
import numpy as np
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory")
operate_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\data（origin）\operations.csv")
operate_df=pd.read_csv(operate_path)
operate_dangerous_factory_df=operate_df[["op_id","subject_id","age","sex","weight","height","asa","emop","antype","icd10_pcs"]]
operate_dangerous_factory_df.to_csv(save_folder/"operate_dangerous_factory.csv",index=False)
print("operate_dangerous_factory saved")
time_before_operate_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\time_before_operate.csv")
time_before_operate_df=pd.read_csv(time_before_operate_path)
orin_time_df=time_before_operate_df[["op_id","orin_time"]]
orin_time_df=orin_time_df.copy()
orin_time_df["orin_time"]=orin_time_df["orin_time"].astype("Int64")
orin_time_df["op_id"]=orin_time_df["op_id"].astype("Int64")
lab_before_operate_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\lab_before_operate.csv")
lab_before_operate_df=pd.read_csv(lab_before_operate_path)
ward_vitals_before_operate_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\ward_vitals_before_operate.csv")
ward_vitals_before_operate_df=pd.read_csv(ward_vitals_before_operate_path)
dfs={"ward_vitals_before_operate":ward_vitals_before_operate_df,"lab_before_operate":lab_before_operate_df}
for df_name, df in dfs.items():
    df["op_id"]=df["op_id"].astype("Int64")
    df["chart_time"]=df["chart_time"].astype("Int64")
    df_sorted=df.sort_values(["op_id","item_name","chart_time"]).reset_index(drop=True)
    id_in_df=df_sorted["op_id"].unique()
    orin_time_df_id=orin_time_df[orin_time_df["op_id"].isin(id_in_df)]
    results=[]
    for (id_val,item_name_val),group in tqdm(df_sorted.groupby(["op_id","item_name"]),desc="group"):
        orin_time_val=orin_time_df_id[orin_time_df_id["op_id"]==id_val]["orin_time"].values
        if len(orin_time_val)==0:
            continue
        times=group["chart_time"].values
        chart_time_matched_rows=[]
        for orin_time in orin_time_val:
            idx=np.searchsorted(times,orin_time,side="right")-1
            if idx>=0:
                row=group.iloc[idx].copy()
                row["orin_time"]=orin_time
                chart_time_matched_rows.append(row)
        if chart_time_matched_rows:
            matched_result=pd.DataFrame(chart_time_matched_rows)
            matched_result=matched_result.drop_duplicates(["op_id","item_name","orin_time"],keep="first")
            results.append(matched_result)
    final_result=pd.concat(results,ignore_index=True) if results else pd.DataFrame()
    final_result.to_csv(save_folder/f"{df_name}_organized.csv",index=False)
    final_result_povit=final_result[["op_id","item_name","orin_time"]].copy()
    final_result_wide=final_result.pivot(index=['op_id','orin_time'],columns='item_name',values='value').reset_index()
    final_result_wide.to_csv(save_folder/f"{df_name}_organized_wide.csv",index=False)
    print(f"{df_name}  is over")
