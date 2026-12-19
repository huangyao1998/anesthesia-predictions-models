"""
生成麻醉时间段内数据目录模块
负责提取麻醉期间的实验室检查数据、手术室数据及药物数据的具体项目组成目录
"""
import pandas as pd
from pathlib import Path
base_dir=Path(__file__).resolve().parents[2]
save_folder=base_dir/"dictionaries"
save_folder.mkdir(parents=True,exist_ok=True)
# 设立2个字典是因为术中药物文件的药物名称列名是drug_name,而其余2个检测项目名称是item_name
def check_items_for_item_name(df,name):
    """用于提取item_name，组成术中实验室数据和术中手术室数据目录"""
    item_list=df["item_name"].unique()
    num=df["item_name"].nunique()
    print(f"{name}:")
    print(item_list)
    print(f"{name} has {num} unique items")
    pd.DataFrame(item_list,columns=["item_name"]).to_csv(save_folder/f"{name}_category.csv",index=False,encoding="utf-8")
    print(f"{name}_item_category已保存")
def check_items_for_drug_name(df,name):
    """用于提取drug_name，组成术中药物目录"""
    item_list=df[["drug_name","atc_code"]].drop_duplicates(subset="drug_name")
    num=df["drug_name"].nunique()
    print(f"{name}:")
    print(item_list)
    print(f"{name} has {num} unique drugs")
    pd.DataFrame(item_list).to_csv(save_folder/f"{name}_category.csv", index=False, encoding="utf-8")
    print(f"{name}_drug_category已保存")
for file_path in base_dir.glob("temp_data/temp_clean_data/*04*.csv"):
    df=pd.read_csv(file_path)
    name="_".join(Path(file_path.name).stem.split("_")[1:])
    if "medications" in name:
        dictionary_df=check_items_for_drug_name(df,name)
    else:
        dictionary_df=check_items_for_item_name(df,name)
