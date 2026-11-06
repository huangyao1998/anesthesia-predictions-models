from pathlib import Path
import pandas as pd
from age_factory_1 import rcs_analysis_binary
age_dir=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice_2.0\ca_group\ca_L1')
for df_file_path in age_dir.glob('*for_age.csv'):
    df=pd.read_csv(df_file_path)
    df=df[df["ca_group"].isin([0,2,3])]
    df['ca_group']=df['ca_group'].replace({2: 1, 0: 1})
    df["ca_group"]=df['ca_group'].replace({3: 0})
    outcome_col=df.columns[1]
    name=outcome_col
    age_col='age'
    exclude_cols=['op_id',outcome_col,'age']
    covariate_cols=[col for col in df.columns if col not in exclude_cols]
    L1_age_outcomes=rcs_analysis_binary(df,outcome_col,age_col,covariate_cols,n_knots=4,plot=True,name=f'{name}',
                                        save_path=age_dir)
    print(f"dealing with {df_file_path.name}")