import pandas as pd
from pathlib import Path
train_dir=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\lasso')
base_dir=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia_models_3.0\operating')
age_df_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\operate_dangerous_factory.csv")
age_df=pd.read_csv(age_df_path)
def add_age(age_df,df_prefix,dict_prefix,base_dir):
    df_path=train_dir / f'{df_prefix}_for_lasso_train.csv'
    dict_df_path=base_dir / f'{dict_prefix}_dangerous_factory.csv'
    dict_df=pd.read_csv(dict_df_path)
    df=pd.read_csv(df_path)
    age_df=age_df[['op_id','age']]
    features=dict_df['feature'].tolist()
    group_col=df.columns[1]
    df_feature=['op_id',group_col]+[c for c in features if c not in ('age')]
    df=df[df_feature]
    df_for_age=df.merge(age_df,on='op_id',how='left')
    if df_for_age['age'].isnull().any()==True:
        missing_rate=df_for_age['age'].isnull().sum()/len(df_for_age['age'])
        print("Missing rate:",missing_rate)
        if missing_rate<=0.05:
            df_for_age['age']=df_for_age['age'].fillna(df_for_age['age'].median())
        elif missing_rate>0.05:
            df_for_age=df_for_age.dropna(subset=['age'])
            df_for_age.to_csv(base_dir / f"{dict_prefix}_df_for_age.csv", index=False)
    else:
        print(f"{dict_prefix} No missing op_id")
        df_for_age.to_csv(base_dir / f"{dict_prefix}_df_for_age.csv",index=False)
tasks=[('ph_group','ph_group_L2_0vs6'),('R_general_group','R_general_0vs1'),('R_general_group','R_general_0vs2'),('R_general_group','R_general_0vs3'),
       ('R_general_group','R_genreal_0vs4'),
       ('R_ungeneral_group','R_group_ungeral'),('ca_group','ca_L1_group'),('ca_group','ca_L2_group'),('glu_group','glu_L1_group'),('glu_group','glu_L2_group'),('k_group','k_L1_group'),('k_group','k_L2_group'),
       ('lac_group','lac_L1_group'),('lac_group','lac_L2_group'),
        ('mbp_group','mbp_0_vs_1'),('mbp_group','mbp_0_vs_2'),('mbp_group','mbp_0_vs_3'),('mbp_group','mbp_0_vs_4'),
       ('ph_group','ph_group_L1'),('ph_group','ph_group_L2_0vs1'),
       ('ph_group','ph_group_L2_0vs2'),('ph_group','ph_group_L2_0vs3'),('ph_group','ph_group_L2_0vs4'),('ph_group','ph_group_L2_0vs5'),]
for df_pref,dict_pref in tasks:
    add_age(age_df=age_df,df_prefix=df_pref,dict_prefix=dict_pref,base_dir=base_dir)
    print(f'{dict_pref} done')