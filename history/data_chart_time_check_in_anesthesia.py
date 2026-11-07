"""
麻醉期间数据检查时间核实模块
负责对麻醉期间的数据（术中实验室检验数据，术中手术室数据，术中药物数据）是否在麻醉时间段内进行核实
"""
import pandas as pd
from pathlib import Path
from tqdm import tqdm
# 读取麻醉期间数据文件已备批量处理
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")
medications_operating_path=base_dir/"medications_operating.csv"
lab_operating_path=base_dir/"lab_operating.csv"
vitals_operating_path=base_dir/"vitals_operating.csv"
medications_operating_df=pd.read_csv(medications_operating_path)
lab_operating_df=pd.read_csv(lab_operating_path)
vitals_operating_df=pd.read_csv(vitals_operating_path)
dfs={"medications_operating":medications_operating_df,"lab_operating":lab_operating_df,"vitals_operating":vitals_operating_df}
def check_chart_time(dfs):
    """核实麻醉期间数据文件中的chart_time是否确实在麻醉期间"""
    for name, df in dfs.items():
        has_error=False
        error_indices=[]
        for row in tqdm(df.itertuples(),total=len(df),desc=f"{name}"):
            idx=row.index
            t,t1,t2=row.chart_time,row.anstart_time,row.anend_time
            if not(t1<=t<=t2):
                has_error=True
                error_indices.append(idx)
                print(f"having error:{df.loc[idx].to_dict()}")
            if not has_error:
                continue
            else:
                print(f"having error:find {len(error_indices)} rows")
check_chart_time(dfs)
