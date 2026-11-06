from pathlib import Path
import pandas as pd
operate_dir=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia_models_2.0\operating')
after_operate_dir=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia_models_2.0\after_operate')
def delect_age_operate(df_name,operate_dir):
    df_path=operate_dir/f'{df_name}_model_2.0_final.csv'
    df=pd.read_csv(df_path)
    df=df.drop(columns=['age'])
    df.to_csv(operate_dir/f'{df_name}_model_2.0_final.csv',index=False)
operate_mask=['ca_L2_df_for','R_general_0vs1_df_for_vs_1','R_general_0vs1_df_for_vs_2',
             'R_general_0vs1_df_for_vs_3','R_general_0vs1_df_for_vs_4']