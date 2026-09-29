import pandas as pd
from scipy.stats import chi2_contingency
from pathlib import Path
import glob
import os
from functools import reduce
all_results = []
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory")
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\total")
dfs=[]
files=glob.glob(os.path.join(base_dir,"*.csv"))
for file in files:
    file_name=os.path.basename(file)
    df=pd.read_csv(file)
    dfs.append(df)
total_df=reduce(lambda left,right:pd.merge(left,right,on="op_id",how="outer"),dfs)
id_col=[c for c in total_df.columns if c=="op_id"]
group_cols=[c for c in total_df.columns if c.endswith("_group")]
other_cols=[c for c in total_df.columns if  c not in id_col+group_cols]
total_df=total_df[id_col+group_cols+other_cols]
total_df.to_csv(os.path.join(save_folder,"total_factory_dangerous.csv"),index=False)
print("文件已保存")
