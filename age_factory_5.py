from pathlib import Path
import pandas as pd
from age_factory_1 import rcs_analysis_binary
from age_factory_6 import rcs_analysis_multiclass
age_dir=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\after_operate\age_factory')
for df_file_path in age_dir.glob('*for_age.csv'):
    if "unsafe" in df_file_path.name:
        continue
    df=pd.read_csv(df_file_path)
    outcome_col=df.columns[1]
    name=outcome_col
    age_col='age'
    exclude_cols=['op_id',outcome_col,'age']
    covariate_cols=[col for col in df.columns if col not in exclude_cols]
    L1_age_outcomes=rcs_analysis_binary(df,outcome_col,age_col,covariate_cols,n_knots=4,plot=True,name=f'{name}',
                                        save_path=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\after_operate\age_factory'))
    print(f"dealing with {df_file_path.name}")
for df_file_path in age_dir.glob('*for_age.csv'):
    if "unsafe"  not in df_file_path.name:
        continue
    df=pd.read_csv(df_file_path)
    outcome_col=df.columns[1]
    age_col='age'
    exclude_cols=['op_id',outcome_col,'age']
    covariate_cols=[col for col in df.columns if col not in exclude_cols]
    L1_age_outcomes=rcs_analysis_multiclass(df,outcome_col,age_col,covariate_cols,n_knots=4,plot=True,name='unsafe',
                                            save_path=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\after_operate\age_factory'))
    print(f"dealing with {df_file_path.name}")