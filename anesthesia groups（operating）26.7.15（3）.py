import pandas as pd
from pathlib import Path
from tqdm import tqdm
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")
medications_operating_path=base_dir/"medications_operating.csv"###读取术中药物表格路径
lab_operating_path=base_dir/"lab_operating.csv"###读取术中实验室数据表格路径
vitals_operating_path=base_dir/"vitals_operating.csv"###读取术中检测数据表格
medications_operating_df=pd.read_csv(medications_operating_path)###读取术中药物表格
lab_operating_df=pd.read_csv(lab_operating_path)###读取术中实验室数据表格
vitals_operating_df=pd.read_csv(vitals_operating_path)###读取术中检测数据表格
dfs={"medications_operating":medications_operating_df,"lab_operating":lab_operating_df,"vitals_operating":vitals_operating_df}###建立字典，存储文件名和文件键值对
def check_chart_time(dfs):###定义一个函数，用途检测每个项目的检测时间确实在麻醉期间
    for name, df in dfs.items():###取每一个表格进行判断
        checked=["chart_time","anstart_time","anend_time"]###检测所要用的列：项目操作时间：chart_time，麻醉开始和结束时间：anstart/anend_time
        has_error=False###所有行的布尔判断先全部假设为“false”
        error_indices=[]###建立一个空集用于存储不在麻醉时间内的检测数据
        for row in tqdm(df.itertuples(),total=len(df),desc=f"{name}"):###加上进度条，显示检测到哪个文件
            idx=row.index###取行索引
            t,t1,t2=row.chart_time,row.anstart_time,row.anend_time###取值，t取该行索引对应的chart_time，t1为麻醉开始时间，t2为麻醉结束时间
            if not(t1<=t<=t2):###如果chart_time不在麻醉时间范围内
                has_error=True###将布尔判断的结果改为true
                error_indices.append(idx)###将该索引存入error_indices的集合
                print(f"having error:{df.loc[idx].to_dict()}")###打印错误行
            if not has_error:
                continue###如果没有就跳过
            else:
                print(f"having error:find {len(error_indices)} rows")###打印总共有多少错误行
check_chart_time(dfs)###调用函数
###确保chart_time都在麻醉时间范围内