import pandas as pd
from pathlib import Path
######读取无监测文件和评分安全文件，合并其op_id为术后恢复质量组
recover_no_monitor_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\groups（after operate）\no_monitor.csv")
recover_mews_safe_group_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\groups（after operate）\mews_safe_group.csv")
recover_no_monitor_df=pd.read_csv(recover_no_monitor_path)
recover_mews_safe_group_df=pd.read_csv(recover_mews_safe_group_path)
recover_quality_group=pd.concat([recover_mews_safe_group_df,recover_no_monitor_df])
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\recover_quality")
recover_quality_group.to_csv(save_folder / "recover_quality_group.csv")
recover_quality_op_ids=recover_quality_group["op_id"]
###在术后实验室数据文件、术后药物文件、术后病房检测文件中筛选出术后恢复质量组的op_id的相关检测数据
###读取实验室检测和药物文件筛选
lab_after_operate_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\lab_after_operate.csv")
medications_after_operate_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\medications_after_operate.csv")
lab_after_operate_df=pd.read_csv(lab_after_operate_path)
medications_after_operate_df=pd.read_csv(medications_after_operate_path)
###在术后实验室数据文件中筛选出术后恢复质量组的op_id的相关检测数据
lab_recover_df=lab_after_operate_df[lab_after_operate_df["op_id"].isin(recover_quality_op_ids)]
lab_recover_df.to_csv(save_folder / "lab_recover.csv",index=False)
print("lab_recover.csv saved")
###在术后药物文件中筛选出术后恢复质量组的op_id的相关检测数据
medications_recover_df=medications_after_operate_df[medications_after_operate_df["op_id"].isin(recover_quality_op_ids)]
medications_recover_df.to_csv(save_folder / "medications_recover.csv",index=False)
print("medications_recover.csv saved")
###创建术后实验室数据文件中检验项目目录文件
lab_category_recover_df=lab_recover_df[["item_name"]].drop_duplicates()
lab_item_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\recover_quality\lab_items.csv")
lab_item_df=pd.read_csv(lab_item_path,encoding="gbk")
lab_category_recover_df=lab_category_recover_df.merge(lab_item_df,on="item_name",how="left")
lab_category_recover_df.to_csv(save_folder / "lab_category_recover.csv",index=False)
print("lab_category_recover.csv saved")
###创建术后药物数据文件中药物目录文件
medications_category_recover_df=medications_recover_df[["drug_name"]].drop_duplicates()
medications_items_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\recover_quality\medications_items.csv")
medications_items_df=pd.read_csv(medications_items_path,encoding="gbk")
medications_category_recover_df=medications_category_recover_df.merge(medications_items_df,on="drug_name",how="left")
medications_category_recover_df.to_csv(save_folder / "medications_category_recover.csv",index=False)
print("medications_category_recover.csv saved")
###对于术后病房监测文件只需提取术后恢复质量组的op_id和氧饱，尿量、氧流量有关数据即可
ward_vitals_after_operate_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\ward_vitals_after_operate.csv")
ward_vitals_after_operate_df=pd.read_csv(ward_vitals_after_operate_path)
recover_ward_vitals_df=ward_vitals_after_operate_df[ward_vitals_after_operate_df["item_name"].isin(["spo2","uo","fio2"])]
recover_ward_vitals_df.to_csv(save_folder / "recover_ward_vitals.csv",index=False)
print("recover_ward_vitals.csv saved")
