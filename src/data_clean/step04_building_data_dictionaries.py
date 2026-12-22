"""
生成各时间段内数据目录模块
负责提取各期间的实验室检查数据、手术室数据及药物数据的具体项目组成目录
注：获取中文名称的总表为之前整理数据时人工整理，无代码，以放入results文件夹
"""
import pandas as pd
from pathlib import Path
base_dir=Path(__file__).resolve().parents[2]
save_folder=base_dir/"dictionaries"
save_folder.mkdir(parents=True,exist_ok=True)
def check_items_for_item_name(df,name):
    """用于提取item_name，组成实验室数据和手术室数据目录"""
    item_list=df["item_name"].unique()
    num=df["item_name"].nunique()
    print(f"{name}:")
    print(item_list)
    print(f"{name} has {num} unique items")
    pd.DataFrame(item_list,columns=["item_name"]).to_csv(save_folder/f"{name}_category.csv",index=False,encoding="utf-8")
    print(f"{name}_item_category已保存")
def check_items_for_drug_name(df,name):
    """用于提取drug_name，组成药物目录"""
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
# 将每个分表和对应总表合并，以生成含中文译名的目录
for file_path in base_dir.glob("dictionaries/*.csv"):
    df=pd.read_csv(file_path)
    name=file_path.name
    if "labs" in name:
        total_item_df_path=base_dir/"results/lab_items_totally.csv"
        df_category=pd.read_csv(total_item_df_path,encoding="gbk")
        df=df.merge(df_category,on="item_name",how="left")
        df.to_csv(save_folder/f"{name}",index=False,encoding="gbk")
        print(f"{name}文件已保存")
    if "vitals_during" in name:
        total_item_df_path=base_dir/"results/vitals_items_totally.csv"
        df_category=pd.read_csv(total_item_df_path,encoding="gbk")
        df=df.merge(df_category,on="item_name",how="left")
        df.to_csv(save_folder / f"{name}", index=False, encoding="gbk")
        print(f"{name}文件已保存")
    if "ward_vitals" in name:
        total_item_df_path=base_dir/"results/ward_vitals_items_totally.csv"
        df_category=pd.read_csv(total_item_df_path,encoding="gbk")
        df=df.merge(df_category,on="item_name",how="left")
        df.to_csv(save_folder / f"{name}", index=False, encoding="gbk")
        print(f"{name}文件已保存")
    if "medications" in name:
        total_item_df_path=base_dir/"results/medications_items_totally.csv"
        df_category=pd.read_csv(total_item_df_path,encoding="gbk")
        df=df.merge(df_category,on="drug_name",how="left")
        df.to_csv(save_folder / f"{name}", index=False, encoding="gbk")
        print(f"{name}文件已保存")


