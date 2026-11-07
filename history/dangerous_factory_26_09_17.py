import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path
import os
import glob
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\lasso")
files=glob.glob(os.path.join(base_dir,'*for_lasso.csv'))
for file in files:
    file_name=os.path.splitext(os.path.basename(file))[0]
    df=pd.read_csv(file)
    group_col=df.columns[1]
    factory_cols=[col for col in df.columns if "label" in str(col)]
    tranin_df,test_df=train_test_split(df,test_size=0.2,stratify=df[group_col],random_state=42)
    tranin_df.to_csv(base_dir/f'{file_name}_train.csv',index=False)
    test_df.to_csv(base_dir/f'{file_name}_test.csv',index=False)
    print(f"{file_name} :tranin：{len(tranin_df)}/test:{len(test_df)}")