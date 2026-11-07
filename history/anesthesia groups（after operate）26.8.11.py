import pandas as pd
from pathlib import Path
###导入术后药物目录文件
recover_medications_category_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\recover_quality\medications_category_recover.csv")
recover_medications_category_df=pd.read_csv(recover_medications_category_path,encoding="gbk")
###提取出整理后药物分组为pain的药物，生成一个疼痛药物子目录
pain_medications_category_df=recover_medications_category_df[recover_medications_category_df["group"]=="pain"]
pain_save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\recover_quality\pain")
pain_medications_category_df.to_csv(pain_save_folder/"pain_medications_category.csv",index=False)
print("pain_medications_category.csv saved")
pain_drugs=set(pain_medications_category_df["drug_name"])###提取疼痛药物目录的药物名称列生成一个集合
###导入术后药物数据文件
recover_medications_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\recover_quality\medications_recover.csv")
recover_medications_df=pd.read_csv(recover_medications_path)
recover_medications_df["has_pain_target"]=recover_medications_df["drug_name"].isin(pain_drugs)###将使用疼痛药物目录里的药物的行打上“has_pain_target"的标签
recover_medications_df["op_id_has_pain_target"]=recover_medications_df.groupby("op_id")["has_pain_target"].transform("any")###按照op_id分组后如果在该op_id下找到“has_pain_target"的标签就给该op_id打上”op_id_has_pain_target"的标签
recover_quality_pain_df=recover_medications_df[recover_medications_df["op_id_has_pain_target"]].drop(["has_pain_target","op_id_has_pain_target"],axis=1)####筛选出有标签的op_id生成使用疼痛药物组
recover_quality_no_pain_df=recover_medications_df[~recover_medications_df["op_id_has_pain_target"]].drop(["has_pain_target","op_id_has_pain_target"],axis=1)####筛选出没有标签的op_id生成使用未疼痛药物组
###保存这2个组别，同时提取出这2个组边的op_id列生成组文件放入分组文件夹
recover_quality_no_pain_df.to_csv(pain_save_folder/"recover_quality_no_pain.csv",index=False)
print("recover_quality_no_pain.csv saved")
recover_quality_pain_df.to_csv(pain_save_folder/"recover_quality_pain.csv",index=False)
print("recover_quality_pain.csv saved")
pain_group=recover_quality_pain_df[["op_id"]].drop_duplicates()
pain_group.to_csv(pain_save_folder/"pain_group.csv",index=False)
print("pain_group.csv saved")
no_pain_group=recover_quality_no_pain_df[["op_id"]].drop_duplicates()
no_pain_group.to_csv(pain_save_folder/"no_pain_group.csv",index=False)
print("no_pain_group.csv saved")
###以下为寻找使用呕吐药物组，逻辑及代码结构同疼痛组
vomit_medications_category_df=recover_medications_category_df[recover_medications_category_df["group"]=="zt"]
vomit_save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\recover_quality\vomit")
vomit_medications_category_df.to_csv(vomit_save_folder/"vomit_medications_category.csv",index=False)
print("vomit_medications_category.csv saved")
vomit_drugs=set(vomit_medications_category_df["drug_name"])
recover_medications_df["has_vomit_target"]=recover_medications_df["drug_name"].isin(vomit_drugs)
recover_medications_df["op_id_has_vomit_target"]=recover_medications_df.groupby("op_id")["has_vomit_target"].transform("any")
recover_quality_vomit_df=recover_medications_df[recover_medications_df["op_id_has_vomit_target"]].drop(["has_vomit_target","op_id_has_vomit_target"],axis=1)
recover_quality_no_vomit_df=recover_medications_df[~recover_medications_df["op_id_has_vomit_target"]].drop(["has_vomit_target","op_id_has_vomit_target"],axis=1)
recover_quality_vomit_df.to_csv(vomit_save_folder/"recover_quality_vomit.csv",index=False)
print("recover_quality_vomit.csv saved")
recover_quality_no_vomit_df.to_csv(vomit_save_folder/"recover_quality_no_vomit.csv",index=False)
print("recover_quality_no_vomit.csv saved")
vomit_group=recover_quality_vomit_df[["op_id"]].drop_duplicates()
vomit_group.to_csv(vomit_save_folder/"vomit_group.csv",index=False)
print("vomit_group.csv saved")
no_vomit_group=recover_quality_no_pain_df[["op_id"]].drop_duplicates()
no_vomit_group.to_csv(vomit_save_folder/"no_vomit_group.csv",index=False)
print("no_vomit_group.csv saved")
###以下为寻找使用消化药物组，逻辑及代码结构同疼痛组
digest_medications_category_df=recover_medications_category_df[recover_medications_category_df["group"]=="digest"]
digest_save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\recover_quality\digest")
digest_medications_category_df.to_csv(digest_save_folder/"digest_medications_category.csv",index=False)
print("digest_medications_category.csv saved")
digest_drugs=set(digest_medications_category_df["drug_name"])
recover_medications_df["has_digest_target"]=recover_medications_df["drug_name"].isin(digest_drugs)
recover_medications_df["op_id_has_digest_target"]=recover_medications_df.groupby("op_id")["has_digest_target"].transform("any")
recover_quality_digest_df=recover_medications_df[recover_medications_df["op_id_has_digest_target"]].drop(["has_digest_target","op_id_has_digest_target"],axis=1)
recover_quality_no_digest_df=recover_medications_df[~recover_medications_df["op_id_has_digest_target"]].drop(["has_digest_target","op_id_has_digest_target"],axis=1)
recover_quality_digest_df.to_csv(digest_save_folder/"recover_quality_digest.csv",index=False)
print("recover_quality_digest.csv saved")
recover_quality_no_digest_df.to_csv(digest_save_folder/"recover_quality_no_digest.csv",index=False)
print("recover_quality_no_digest.csv saved")
digest_group=recover_quality_digest_df[["op_id"]].drop_duplicates()
digest_group.to_csv(digest_save_folder/"digest_group.csv",index=False)
print("digest_group.csv saved")
no_digest_group=recover_quality_no_digest_df[["op_id"]].drop_duplicates()
no_digest_group.to_csv(digest_save_folder/"no_digest_group.csv",index=False)
print("no_digest_group.csv saved")
###以下为寻找使用精神药物组，逻辑及代码结构同疼痛组
spirit_medications_category_df=recover_medications_category_df[recover_medications_category_df["group"]=="spirit"]
spirit_save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\recover_quality\spirit")
spirit_medications_category_df.to_csv(spirit_save_folder/"spirit_medications_category.csv",index=False)
print("spirit_medications_category.csv saved")
spirit_drugs=set(spirit_medications_category_df["drug_name"])
recover_medications_df["has_spirit_target"]=recover_medications_df["drug_name"].isin(spirit_drugs)
recover_medications_df["op_id_has_spirit_target"]=recover_medications_df.groupby("op_id")["has_spirit_target"].transform("any")
recover_quality_spirit_df=recover_medications_df[recover_medications_df["op_id_has_spirit_target"]].drop(["has_spirit_target","op_id_has_spirit_target"],axis=1)
recover_quality_no_spirit_df=recover_medications_df[~recover_medications_df["op_id_has_spirit_target"]].drop(["has_spirit_target","op_id_has_spirit_target"],axis=1)
recover_quality_spirit_df.to_csv(spirit_save_folder/"recover_quality_spirit.csv",index=False)
print("recover_quality_spirit.csv saved")
recover_quality_no_spirit_df.to_csv(spirit_save_folder/"recover_quality_no_spirit.csv",index=False)
print("recover_quality_no_spirit.csv saved")
spirit_group=recover_quality_spirit_df[["op_id"]].drop_duplicates()
spirit_group.to_csv(spirit_save_folder/"spirit_group.csv",index=False)
print("spirit_group.csv saved")
no_spirit_group=recover_quality_no_spirit_df[["op_id"]].drop_duplicates()
no_spirit_group.to_csv(spirit_save_folder/"no_spirit_group.csv",index=False)
print("no_spirit_group.csv saved")
###以下为是否吸氧组，逻辑及代码结构同疼痛组，数据来源于术后监测数据表
recover_ward_vitals_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\recover_quality\recover_ward_vitals.csv")
recover_ward_vitals_df=pd.read_csv(recover_ward_vitals_path)
recover_respiratory_fio2_df=recover_ward_vitals_df[recover_ward_vitals_df["item_name"]=="fio2"]
respiratory_saver_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\recover_quality\respiratory")
recover_respiratory_fio2_df.to_csv(respiratory_saver_folder/"recover_respiratory_fio2.csv",index=False)
print("recover_respiratory_fio2.csv saved")
recover_respiratory_fio2_group=recover_respiratory_fio2_df[["op_id"]].drop_duplicates()
recover_respiratory_fio2_group.to_csv(respiratory_saver_folder/"recover_respiratory_fio2_group.csv",index=False)
print("recover_respiratory_fio2_groups.csv saved")
recover_respiratory_spo2_df=recover_ward_vitals_df[recover_ward_vitals_df["item_name"]=="spo2"]
recover_respiratory_no_fio2_df=recover_respiratory_spo2_df[~recover_respiratory_spo2_df["op_id"].isin(recover_respiratory_fio2_group)]
recover_respiratory_no_fio2_df.to_csv(respiratory_saver_folder/"recover_respiratory_no_fio2.csv",index=False)
print("recover_respiratory_no_fio2.csv saved")
recover_respiratory_no_fio2_group=recover_respiratory_no_fio2_df[["op_id"]].drop_duplicates()
recover_respiratory_no_fio2_group.to_csv(respiratory_saver_folder/"recover_respiratory_no_fio2_group.csv",index=False)
print("recover_respiratory_no_fio2_group.csv saved")