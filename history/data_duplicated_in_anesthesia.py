"""
麻醉期间数据去重模块
负责对麻醉期间的数据（术中实验室检验数据，术中手术室数据，术中药物数据）进行去重处理
"""
import pandas as pd
from pathlib import Path
from tqdm import tqdm
# 构建去重后文件储存路径
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")
# 建立字典储存准备去重的麻醉期间数据文件
file_names=("medications_operating.csv","lab_operating.csv","vitals_operating.csv")
dfs={}
for filename in file_names:
    file_path=base_dir/filename
    df=pd.read_csv(file_path,encoding="utf-8")
    dfs[str(file_path)]=df
def duplicates_and_save(dfs,encoding="utf-8",index=False):
    """检测麻醉期间数据文件是否有重复项"""
    for path,df in tqdm(dfs.items(),desc="checking df processes"):
        dup_mask=df.duplicated(keep=False)
        dup_count=dup_mask.sum()
        if dup_count>0:
            print(f"{Path(path).name} has {dup_count} duplicate rows")
        else:
            print(f"{Path(path).name} has no duplicate rows")
        df.drop_duplicates(inplace=True)
        df.to_csv(path,encoding=encoding,index=index)
        print(f"{Path(path).name}having {len(df)} rows")
duplicates_and_save(dfs,encoding="utf-8")
