import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\lasso")
R_df_path=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\lasso\R_group_for_lasso.csv')
R_df=pd.read_csv(R_df_path)
r_df_for_lasso_general=R_df[R_df['antype_label']==0]
r_df_for_lasso_ungeneral=R_df[R_df['antype_label']!=0]
files={'r_df_for_lasso_general':r_df_for_lasso_general,'r_df_for_lasso_ungeneral':r_df_for_lasso_ungeneral}
for f_name,file in files.items():
    df=file.copy()
    group_col=df.columns[1]
    factory_cols=[col for col in df.columns if "label" in str(col)]
    tranin_df,test_df=train_test_split(df,test_size=0.2,stratify=df[group_col],random_state=42)
    tranin_df.drop('antype_label',axis=1)
    test_df.drop('antype_label',axis=1)
    tranin_df.to_csv(base_dir/f'{f_name}_train.csv',index=False)
    test_df.to_csv(base_dir/f'{f_name}_test.csv',index=False)
    print(f"{f_name} :tranin：{len(tranin_df)}/test:{len(test_df)}")