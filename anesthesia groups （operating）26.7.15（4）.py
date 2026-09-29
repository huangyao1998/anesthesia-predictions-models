import pandas as pd
from pathlib import Path
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")###建立公共读取文件路径
medications_operating_path=base_dir/"medications_operating.csv"###读取术药物文件路径
lab_operating_path=base_dir/"lab_operating.csv"###读取术中实验室数据文件路径
vitals_operating_path=base_dir/"vitals_operating.csv"###读取术中手术室数据路径
medications_operating_df=pd.read_csv(medications_operating_path)###读取术中药物表格
lab_operating_df=pd.read_csv(lab_operating_path)###读取术中实验室数据表格
vitals_operating_df=pd.read_csv(vitals_operating_path)###读取术中手术室数据表格
dfs1={"lab_operating":lab_operating_df,"vitals_operating":vitals_operating_df}###将术中手术室、和实验室表格及其文件名构建键值对，存放于df1字典中
dfs2={"medications_operating":medications_operating_df}###将药物表格及文件名构建键值对单独存放于另一个字典
def check_items(dfs1):###定义一个函数，用来检验df1字典中文件的item_name并将其item_name提取构建目录
    for name,df in dfs1.items():###遍历每个键值对，name取文件名，df取文件
     item_list=df["item_name"].unique()###项表表格储存所有不同的检验项目
     num=df["item_name"].nunique()###统计不同检验项目的数量
     print(f"{name}:")###打印是哪个文件
     print(item_list)###打印有哪些项目
     print(f"{name} has {num} unique items")###打印该文件共有多少个不同的检验项目
     my_list=item_list.tolist()###转列表（可不用）
     pd.DataFrame(my_list,columns=["item_name"]).to_csv(f"{name}_item_category.csv",index=False,encoding="utf-8")###提取“item_name”列，生成目录文件
     print(f"{name}_item_category已保存")
check_items(dfs1)
def check_items(dfs2):###定义一个函数，用来检验df2字典中文件的drug_name并将其item_name提取构建目录
    for name,df in dfs2.items():##遍历每个键值对，name取文件名，df取文件
        item_list=df["drug_name"].unique()###项表表格储存所有不同的药物名称
        num=df["drug_name"].nunique()
        print(f"{name}:")##打印是哪个文件
        print(item_list)###打印有哪些药物
        print(f"{name} has {num} unique drugs")##打印该文件共有多少种不同的药物
        my_list=item_list.tolist()###转列表（可不用）
        pd.DataFrame(my_list, columns=["drug_name"]).to_csv(f"{name}_drug_category.csv", index=False, encoding="utf-8")###提取“drug_name”列，生成目录文件
        print(f"{name}_drug_category已保存")
check_items(dfs2)
##将整理好的表格数据分类整理好，构思之后如何分组