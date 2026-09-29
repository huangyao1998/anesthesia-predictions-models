import pandas as pd
from pathlib import Path
import numpy as np
operate_abnormal_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\clean\operate_dangerous_factory_abnormal.csv")
operate_abnormal_df=pd.read_csv(operate_abnormal_path)
operate_normal_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\clean\operate_dangerous_factory_dropna_normal.csv")
operate_normal_df=pd.read_csv(operate_normal_path)
operate_abnormal_df['BMI']=np.nan
operate_clean_total_df=pd.concat([operate_abnormal_df,operate_normal_df],ignore_index=True)
saver_folder=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\clean')
operate_clean_total_df.to_csv(saver_folder / "operate_clean_total_df.csv",index=False)
print('文件已保存')
