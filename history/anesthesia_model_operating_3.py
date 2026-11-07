from pathlib import Path
import pandas as pd
test_base_dir=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\lasso')
model_base_dir=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia_models\operating')
age_df_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\operate_dangerous_factory.csv")
age_df=pd.read_csv(age_df_path)
def add_age(age_df,df_prefix,dict_prefix,model_base_dir,test_base_dir):
    test_df_path=test_base_dir / f'{df_prefix}_group_for_lasso_test.csv'
    model_df_path=model_base_dir / f'{dict_prefix}_df_for_model_1.0.csv'
    model_df=pd.read_csv(model_df_path)
    test_df=pd.read_csv(test_df_path)
    model_df=model_df.loc[:,~model_df.columns.str.contains('^Unnamed')]
    age_df=age_df[['op_id','age']]
    features=[ c  for c in model_df.columns if c not in ('age, age_lin')]
    test_df_feature=[c for c in features]
    test_df=test_df[test_df_feature]
    print(test_df.columns)
    print(age_df.columns)
    test_df_for_age=test_df.merge(age_df,on='op_id',how='left')
    if test_df_for_age['age'].isnull().any()==True:
        missing_rate=test_df_for_age['age'].isnull().sum()/len(test_df_for_age['age'])
        print("Missing rate:",missing_rate)
        if missing_rate<=0.05:
            test_df_for_age['age']=test_df_for_age['age'].fillna(test_df_for_age['age'].median())
        elif missing_rate>0.05:
            test_df_for_age=test_df_for_age.dropna(subset=['age'])
            test_df_for_age.to_csv(model_base_dir / f"{dict_prefix}_df_test.csv", index=False)
    else:
        print(f"{dict_prefix} No missing op_id")
        test_df_for_age.to_csv(model_base_dir / f"{dict_prefix}_df_test.csv",index=False)
tasks=[('ca','ca_L1'),('ca','ca_L2'),('glu','glu_L1'),('glu','glu_L2'),('k','k_L1'),('k','k_L2'),('lac','lac_L1'),('lac','lac_L2'),
        ('mbp','mbp_0_vs_1'),('mbp','mbp_0_vs_2'),('mbp','mbp_0_vs_3'),('mbp','mbp_0_vs_4'),('ph','ph_L1'),('ph','ph_L2_0vs1'),
       ('ph','ph_L2_0vs2'),('ph','ph_L2_0vs3'),('ph','ph_L2_0vs4'),('ph','ph_L2_0vs5'),('ph','ph_L2_0vs6'),
       ('R_general','R_general_0vs1'),('R_general','R_general_0vs2'),('R_general','R_general_0vs3'),('R_general','R_general_0vs4'),
       ('R_ungernal','R_ungeral')]
for df_pref,dict_pref in tasks:
    add_age(age_df=age_df,df_prefix=df_pref,dict_prefix=dict_pref,model_base_dir=model_base_dir,test_base_dir=test_base_dir)
    print(f'{dict_pref} done')
