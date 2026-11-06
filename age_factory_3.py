from pathlib import Path
import pandas as pd
from age_factory_1 import rcs_analysis_binary
age_dir=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\operating\age_factory')
save_path=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\operating\age_factory')
for L1_file_path in age_dir.glob('*L1_df_for_age.csv'):
    L1_df=pd.read_csv(L1_file_path)
    outcome_col=L1_df.columns[1]
    name=outcome_col
    age_col='age'
    exclude_cols=['op_id',outcome_col,'age']
    L1_covariate_cols=[col for col in L1_df.columns if col not in exclude_cols]
    L1_df[f'{outcome_col}']=(L1_df[f'{outcome_col}']==L1_df[f'{outcome_col}'].max()).astype(int)
    L1_age_outcomes=rcs_analysis_binary(L1_df,outcome_col,age_col,L1_covariate_cols,n_knots=4,plot=True,name=f'{name}_L1',
                                        save_path=save_path)
    print(f"dealing with {L1_file_path.name}")
for L2_file_path in age_dir.glob('*L2_df_for_age.csv'):
    if 'ph_L2'in L2_file_path.name:
        continue
    L2_df=pd.read_csv(L2_file_path)
    outcome_col=L2_df.columns[1]
    L2_df=L2_df[L2_df[f'{outcome_col}']!=L2_df[f'{outcome_col}'].max()].copy()
    L2_df[f'{outcome_col}']=(L2_df[outcome_col]==L2_df[outcome_col].max()).astype(int)
    name=outcome_col
    age_col='age'
    exclude_cols=['op_id',outcome_col,'age']
    L2_covariate_cols=[col for col in L2_df.columns if col not in exclude_cols]
    L2_age_outcomes=rcs_analysis_binary(L2_df,outcome_col,age_col,L2_covariate_cols,n_knots=4,plot=True,name=f'{name}_L2',
                                        save_path=save_path)
    print(f"dealing with {L2_file_path.name}")
for i in [1,2,3,4]:
    for mbp_file_path in age_dir.glob(f'mbp_0_vs_{i}_df_for_age.csv'):
        mbp_df=pd.read_csv(mbp_file_path)
        outcome_col=mbp_df.columns[1]
        mbp_df=mbp_df[mbp_df[f'{outcome_col}'].isin([0,i])]
        mbp_df[f'{outcome_col}'] = (mbp_df[outcome_col] == mbp_df[outcome_col].max()).astype(int)
        name=outcome_col
        age_col='age'
        exclude_cols=['op_id',outcome_col,'age']
        mbp_covariate_cols=[col for col in mbp_df.columns if col not in exclude_cols]
        mbp_age_outcomes=rcs_analysis_binary(mbp_df,outcome_col,age_col,mbp_covariate_cols,n_knots=4,plot=True,name=f'mbp_0_vs_{i}',
                                             save_path=save_path)
        print(f"dealing with {mbp_file_path.name}")
for i in [1,2,3,4,5,6]:
    for ph_file_path in age_dir.glob(f'ph_L2_0vs{i}_df_for_age.csv'):
        ph_df=pd.read_csv(ph_file_path)
        outcome_col=ph_df.columns[1]
        ph_df=ph_df[ph_df[f'{outcome_col}'].isin([0,i])]
        ph_df[f'{outcome_col}'] = (ph_df[outcome_col] == ph_df[outcome_col].max()).astype(int)
        name=outcome_col
        age_col='age'
        exclude_cols=['op_id',outcome_col,'age']
        ph_covariate_cols=[col for col in ph_df.columns if col not in exclude_cols]
        ph_age_outcomes=rcs_analysis_binary(ph_df,outcome_col,age_col,ph_covariate_cols,n_knots=4,plot=True,name=f'ph_L2_0vs{i}',
                                            save_path=save_path)
        print(f"dealing with {ph_file_path.name}")
for i in [1,2,3,4]:
    for R_general_file_path in age_dir.glob(f'R_general_0vs{i}_df_for_age.csv'):
        R_general_df=pd.read_csv(R_general_file_path)
        outcome_col=R_general_df.columns[1]
        R_general_df=R_general_df[ R_general_df[f'{outcome_col}'].isin([0,i])]
        R_general_df[f'{outcome_col}'] = ( R_general_df[outcome_col] ==  R_general_df[outcome_col].max()).astype(int)
        name=outcome_col
        age_col='age'
        exclude_cols=['op_id',outcome_col,'age']
        R_general_covariate_cols=[col for col in R_general_df.columns if col not in exclude_cols]
    try:
        R_general_age_outcomes=rcs_analysis_binary(R_general_df,outcome_col,age_col,R_general_covariate_cols,n_knots=4,plot=True,name=f'R_general_0vs{i}',
                                                   save_path=save_path)
    except Exception as e:
        print(f"attention!!!,{R_general_file_path.name} is error,skip,factory:{e}")
        continue
    print(f"dealing with {R_general_file_path.name}")
for R_ungeneral_file_path in age_dir.glob(f'R_ungeral_df_for_age.csv'):
        R_ungeneral_df = pd.read_csv(R_ungeneral_file_path)
        outcome_col = R_ungeneral_df.columns[1]
        name = outcome_col
        age_col = 'age'
        exclude_cols = ['op_id', outcome_col, 'age']
        R_ungeneral_covariate_cols = [col for col in R_ungeneral_df.columns if col not in exclude_cols]
        R_ungeneral_age_outcomes = rcs_analysis_binary(R_ungeneral_df, outcome_col, age_col, R_ungeneral_covariate_cols,
                                                     n_knots=4, plot=True, name=f'R_ungeneral',
                                                    save_path=save_path)
        print(f"dealing with {R_ungeneral_file_path.name}")


