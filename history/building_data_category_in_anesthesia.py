"""
生成麻醉期间数据目录模块
负责提取麻醉期间的实验室检查数据、手术室数据及药物数据的具体项目组成目录
"""
import pandas as pd
from pathlib import Path
# 读取术中药物，术中手术室数据、术中实验室检验数据文件
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")
medications_operating_path=base_dir/"medications_operating.csv"
lab_operating_path=base_dir/"lab_operating.csv"
vitals_operating_path=base_dir/"vitals_operating.csv"
medications_operating_df=pd.read_csv(medications_operating_path)
lab_operating_df=pd.read_csv(lab_operating_path)
vitals_operating_df=pd.read_csv(vitals_operating_path)
# 设立2个字典是因为术中药物文件的药物名称列名是drug_name,而其余2个检测项目名称是item_name
dfs1={"lab_operating":lab_operating_df,"vitals_operating":vitals_operating_df}
dfs2={"medications_operating":medications_operating_df}
def check_items(dfs1):
    """用于提取item_name，组成术中实验室数据和术中手术室数据目录"""
    for name,df in dfs1.items():
     item_list=df["item_name"].unique()
     num=df["item_name"].nunique()
     print(f"{name}:")
     print(item_list)
     print(f"{name} has {num} unique items")
     my_list=item_list.tolist()
     pd.DataFrame(my_list,columns=["item_name"]).to_csv(f"{name}_item_category.csv",index=False,encoding="utf-8")
     print(f"{name}_item_category已保存")
check_items(dfs1)
def check_items(dfs2):
    """用于提取drug_name，组成术中药物目录"""
    for name,df in dfs2.items():
        item_list=df["drug_name"].unique()
        num=df["drug_name"].nunique()
        print(f"{name}:")
        print(item_list)
        print(f"{name} has {num} unique drugs")
        my_list=item_list.tolist()
        pd.DataFrame(my_list, columns=["drug_name"]).to_csv(f"{name}_drug_category.csv", index=False, encoding="utf-8")###提取“drug_name”列，生成目录文件
        print(f"{name}_drug_category已保存")
check_items(dfs2)
