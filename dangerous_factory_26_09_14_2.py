import pandas as pd
from pathlib import Path
import os
import glob
import re
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\total")
files=glob.glob(os.path.join(base_dir,"*group*.csv"))
for file in files:
    file_name=os.path.splitext(os.path.basename(file))[0]
    df=pd.read_csv(file)
    pattern=re.compile(r'^.*_label(_[^_]+)?$')
    label_cols=[c for c in df.columns
                if pattern.fullmatch(c) and not c.endswith('_label_mean')]
    to_drop=[]
    for label_col in label_cols:
        mean_col=f'{label_col}_mean'
        if mean_col not in df.columns:
            continue
        if df[label_col].equals(df[mean_col]):
            to_drop.append(mean_col)
    df=df.drop(columns=to_drop)
    print(f"{file_name}已删除的mean列：",to_drop)
    df.to_csv(base_dir/f"{file_name}.csv",index=False)