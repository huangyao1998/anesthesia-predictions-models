import pandas as pd
from pathlib import Path
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")###建立公共读取文件路径（术中）
lab_operating_item_category_path=base_dir/"lab_operating_item_category.csv"###读取实验室目录文件路径（术中）
medications_operating_drug_category_path=base_dir/"medications_operating_drug_category.csv"###读取药物目录文件路径（术中）
vitals_operating_item_category_path=base_dir/"vitals_operating_item_category.csv"###读取手术室检测项目目录文件路径（术中）
lab_operating_item_category_df=pd.read_csv(lab_operating_item_category_path)###读取手术室实验室项目目录文件（术中）
medications_operating_drug_category_df=pd.read_csv(medications_operating_drug_category_path)###读取手术室药物目录文件（术中）
vitals_operating_item_category_df=pd.read_csv(vitals_operating_item_category_path)####读取手术室检验项目文件（术中）
lab_items_path=base_dir/"lab_items（totally）.csv"###读取实验室目录文件（总）
medications_item_path=base_dir/"medications_items（totally）.csv"###读取手术药物目录文件（总）
vitals_item_path=base_dir/"vitals_items（totally）.csv"##读取检测项目目录文件（总）
lab_items_df=pd.read_csv(lab_items_path,encoding="gbk")###读取实验室目录文件（总）
medications_item_df=pd.read_csv(medications_item_path,encoding="gbk")###读取手术药物目录文件（总）
vitals_item_df=pd.read_csv(vitals_item_path,encoding="gbk")##读取检测项目目录文件（总）
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")###建立储存路径
name_lookup_lab=lab_items_df[["item_name","中文"]]###在实验室数据目录总表中提取术中实验室数据用于匹配的列
lab_operating_item_category_df=lab_operating_item_category_df.merge(name_lookup_lab,on="item_name",how="left")###术中实验室目录和实验室总目录进行匹配获取中文列
lab_operating_item_category_df.to_csv(save_folder/"lab_operating_item_category.csv",index=False)###保存
print("lab_operating_item_category_df已保存")
name_lookup_medications=medications_item_df[["drug_name","中文"]]###在使用药物数据目录总表中提取术中药物数据字典用于匹配的列
medications_operating_drug_category_df=medications_operating_drug_category_df.merge(name_lookup_medications,on="drug_name",how="left")##术中药物目录和实验室总目录进行匹配获取中文列
medications_operating_drug_category_df.to_csv(save_folder/"medications_operating_drug_category.csv",index=False)
print("medications_operating_drug_category.csv已保存")
name_lookup_vitals=vitals_item_df[["item_name","中文"]]####在检测数据目录总表中提取术中实验室数据用于匹配的列
vitals_operating_item_category_df=vitals_operating_item_category_df.merge(name_lookup_vitals,on="item_name",how="left")###术中检测目录和检测总目录进行匹配获取中文列
vitals_operating_item_category_df.to_csv(save_folder/"vitals_operating_item_category.csv",index=False)
print("vitals_operating_item_category_df已保存")
###获取术中的item_name及drug_name的目录
