"""
麻醉时间段数据核实模块
负责对麻醉期间的数据（术中实验室检验数据，术中手术室数据，术中药物数据）是否重复和是否在麻醉时间段内进行核实
"""
import pandas as pd
from pathlib import Path
base_dir=Path(__file__).resolve().parents[2]
# 对麻醉时间段内数据进行去重
def duplicates_data(df,name,path):
    """
    # 判断是否存在重复数据
    # 重复数据进行去重，保存
    :param df: 进行去重的数据文件
    :param name: 进行去重的数据文件的名称
    :param path: 存储路径
    :return: 去重后数据进行存储（03_xxx_dup.csv)
    """
    dup_mask=df.duplicated(keep=False)
    dup_count=dup_mask.sum()
    new_name = name.replace("02", "03")
    if dup_count>0:
        print(f"{name} has {dup_count} duplicate rows")
        df.drop_duplicates()
        df.to_csv(path/f"{new_name}_dup.csv",encoding="utf-8",index=False)
    else:
        print(f"{name} has no duplicate rows")
        df.to_csv(path/f"{new_name}_dup.csv",encoding="utf-8",index=False)
# 检测数据是否在麻醉时间段内
def check_chart_time_during_anesthesia(df,name,path):
    """
    # 判断chart_time是否在麻醉时间段
    # 保留在麻醉时间段内的数据，删除不在时间段内的数据
    :param df: 进行判断的数据文件
    :param name: 进行判断的数据文件的名称
    :param path: 存储路径
    :return: 去重后数据进行存储（03_xxx_dup.csv)
    """
    right_chart_time=(df['anstart_time']<=df['chart_time'])&(df['chart_time']<=df['anend_time'])
    right_df=df[right_chart_time].copy()
    error_row=df[~right_chart_time]
    print(f"{name} has {len(right_df)} right rows,{len(error_row)} error rows")
    new_name=name.replace("03","04")
    right_df.to_csv(path/f"{new_name}_clean.csv",encoding="utf-8",index=False)
def check_chart_time_after_operate(df,name,path):
    """
    # 判断chart_time是否在麻醉时间段
    # 保留在麻醉时间段内的数据，删除不在时间段内的数据
    :param df: 进行判断的数据文件
    :param name: 进行判断的数据文件的名称
    :param path: 存储路径
    :return: 去重后数据进行存储（03_xxx_dup.csv)
    """
    right_chart_time=(df['orout_time']<df['chart_time'])&(df['chart_time']<df['discharge_time'])
    right_df=df[right_chart_time].copy()
    error_row=df[~right_chart_time]
    print(f"{name} has {len(right_df)} right rows,{len(error_row)} error rows")
    new_name=name.replace("03","04")
    right_df.to_csv(path/f"{new_name}_clean.csv",encoding="utf-8",index=False)
def check_chart_time_before_operate(df,name,path):
    """
    # 判断chart_time是否在麻醉时间段
    # 保留在麻醉时间段内的数据，删除不在时间段内的数据
    :param df: 进行判断的数据文件
    :param name: 进行判断的数据文件的名称
    :param path: 存储路径
    :return: 去重后数据进行存储（03_xxx_dup.csv)
    """
    right_chart_time=(df['admission_time']<df['chart_time'])&(df['chart_time']<df['orin_time'])
    right_df=df[right_chart_time].copy()
    error_row=df[~right_chart_time]
    print(f"{name} has {len(right_df)} right rows,{len(error_row)} error rows")
    new_name=name.replace("03","04")
    right_df.to_csv(path/f"{new_name}_clean.csv",encoding="utf-8",index=False)
#调包程序存储文件
path=base_dir/"temp_data"/"temp_clean_data"
path.mkdir(parents=True,exist_ok=True)
for file_path in base_dir.glob("temp_data/temp_clean_data/*02*.csv"):
    df=pd.read_csv(file_path)
    name=Path(file_path.name).stem
    df=duplicates_data(df,name,path)
    print(f"{name}_dup文件已保存")
for file_path in base_dir.glob("temp_data/temp_clean_data/*03*.csv"):
    if "during_anesthesia" in file_path.name:
        df=pd.read_csv(file_path)
        name=Path(file_path.name).stem
        df=check_chart_time_during_anesthesia(df,name,path)
        print(f"{name}_clean文件已保存")
    elif "after_operate" in file_path.name:
        df=pd.read_csv(file_path)
        name=Path(file_path.name).stem
        df=check_chart_time_after_operate(df,name,path)
        print(f"{name}_clean文件已保存")
    else:
        df=pd.read_csv(file_path)
        name=Path(file_path.name).stem
        df = check_chart_time_before_operate(df, name, path)
        print(f"{name}_clean文件已保存")
