import pandas as pd
from pathlib import Path
medications_operating_drug_category_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\medications_operating_drug_category.csv")
medications_operating_drug_category_df=pd.read_csv(medications_operating_drug_category_path,encoding="gbk")###读取术中药物文件路径
medications_operating_drug_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\medications_operating.csv")
medications_operating_drug_df=pd.read_csv(medications_operating_drug_path,encoding="gbk")###读取术中药物文件
atc_lookup_medications=medications_operating_drug_df[["drug_name","atc_code"]].drop_duplicates(subset="drug_name",keep="first")###对药物文件中drug_name还有atc_code相同的行进行去重
medications_operating_drug_category=medications_operating_drug_category_df.merge(atc_lookup_medications,on="drug_name",how="left")###和术中药物目录进行匹配，补充atc_code
medications_operating_act_category_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\medications_act_category_total.csv")
medications_operating_act_category_df=pd.read_csv(medications_operating_act_category_path,encoding="gbk")###读取atc总目录文件
atc_category=medications_operating_act_category_df[["atc_code","medications_category"]]###读取atc总目录中用于匹配的行
medications_operating_drug_category=medications_operating_drug_category.merge(atc_category,on="atc_code",how="left")###基于atc_code进行匹配
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")
medications_operating_drug_category.to_csv(save_folder/"medications_operating_drug_category.csv",index=False)##保存
print("文件已保存")
#补上atc_code和药物分类