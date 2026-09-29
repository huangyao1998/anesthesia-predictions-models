import pandas as pd
from pathlib import Path
from tqdm import tqdm
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")###构建打开路径
file_names={"medications_operating":"medications_operating.csv","lab_operating":"lab_operating.csv","vitals_operating":"vitals_operating.csv"}###建立字典：取用文件名字，以备后续使用
dfs={}###建立空字典
for name,filename in file_names.items():###取用文件名，即要使用的名字
    file_path=base_dir/filename###读取文件路径
    df=pd.read_csv(file_path,encoding="utf-8")###读取文件
    dfs[str(file_path)]=df###将该表格和名称以键值对的形式存进字典
def duplicates_and_save(dfs,encoding="utf-8",index=False):####定义一个函数，用途为去重和保存
    for path,df in tqdm(dfs.items(),desc="checking df processes"):###显示处理到那个文件
        dup_mask=df.duplicated(keep=False)###把数据完全相同的行去除
        dup_count=dup_mask.sum()###计算重复行数
        if dup_count>0:###如果有重复
            print(f"{Path(path).name} has {dup_count} duplicate rows")###打印文件，重复行数数量
        else:###如果没有，打印没有
            print(f"{Path(path).name} has no duplicate rows")
        df.drop_duplicates(inplace=True)###去重
        df.to_csv(path,encoding=encoding,index=index)###保存
        print(f"{Path(path).name}having {len(df)} rows")###打印去重后数量
duplicates_and_save(dfs,encoding="utf-8")###调用函数
###检查术中数据文件中是否有重复数据，有就删除且覆盖原文件