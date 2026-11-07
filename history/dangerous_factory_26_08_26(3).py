import pandas as pd
from pathlib import Path
operate_clean_path=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\clean\operate_clean_total_df.csv')
operate_clean_df=pd.read_csv(operate_clean_path,encoding="gb18030",encoding_errors="ignore")
icd_category_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\icd10_pcs_category （grade）.csv")
icd_category_df=pd.read_csv(icd_category_path,encoding="gb18030",encoding_errors="ignore")
icd_category_df=icd_category_df[["icd10_pcs","grade"]]
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis")
operate_clean_df=pd.merge(operate_clean_df,icd_category_df,how="left",on="icd10_pcs")
operate_clean_df.to_csv(save_folder/"operate_dangerous_factory_clean.csv",index=False)
print("文件已保存")