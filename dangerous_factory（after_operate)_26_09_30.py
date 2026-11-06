import pandas as pd
from pathlib import Path
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory（after operate）\lasso")
judge_digest_path=base_dir/"judge_digest_df_filled.csv"
judge_digest_df=pd.read_csv(judge_digest_path)
digest_delete_cols=['be_analysis_label','ck_analysis_label','ckmb_analysis_label','d_dimer_analysis_label','hba1c_analysis_label',
                'hco3_analysis_label','ica_analysis_label','lacate_analysis_label',
                'paco2_analysis_label','pao2_analysis_label','ph_analysis_label','sao2_analysis_label','troponin_i_analysis_label',
                'troponin_t_analysis_label','creatinine_analysis_label_mean','hb_analysis_label_mean',
                'hct_analysis_label_mean','ck_analysis_label_mean','ck_analysis_label_x_mean','spo2_label','spo2_label_mean']
judge_pain_path=base_dir/'judge_pain_df_filled.csv'
judge_pain_df=pd.read_csv(judge_pain_path)
pain_delete_cols=['albumin_analysis_label' 'alp_analysis_label' 'alt_analysis_label''aptt_analysis_label' 'ast_analysis_label' 'be_analysis_label'
                        'bun_analysis_label' 'calcium_analysis_label' 'chloride_analysis_label''ck_analysis_label' 'ckmb_analysis_label' 'creatinine_analysis_label'
                        'crp_analysis_label' 'd_dimer_analysis_label' 'fibrinogen_analysis_label''glucose_analysis_label' 'hb_analysis_label' 'hba1c_analysis_label'
                        'hco3_analysis_label' 'hct_analysis_label' 'ica_analysis_label''lacate_analysis_label' 'lymphocyte_analysis_label'
                        'paco2_analysis_label' 'pao2_analysis_label' 'ph_analysis_label''phosphorus_analysis_label' 'platelet_analysis_label'
                        'potassium_analysis_label' 'ptinr_analysis_label' 'sao2_analysis_label''seg_analysis_label' 'sodium_analysis_label'
                        'total_bilirubin_analysis_label' 'total_protein_analysis_label''troponin_i_analysis_label' 'troponin_t_analysis_label'
                        'wbc_analysis_label' 'creatinine_analysis_label_mean''hb_analysis_label_mean' 'hct_analysis_label_mean'
                        'ck_analysis_label_mean' 'ck_analysis_label_x_mean' 'spo2_label''spo2_label_mean']
judge_respiratory_path=base_dir/'judge_respiratory_df_filled.csv'
judge_respiratory_df=pd.read_csv(judge_respiratory_path)
respiratory_delete_cols=['d_dimer_analysis_label' 'hba1c_analysis_label' 'ica_analysis_label''lacate_analysis_label' 'troponin_i_analysis_label' 'troponin_t_analysis_label'
                        'creatinine_analysis_label_mean''hb_analysis_label_mean' 'hct_analysis_label_mean'
                        'ck_analysis_label_mean' 'ck_analysis_label_x_mean' ]
judge_safe_L1_path=base_dir/'judge_safe_L1_df_filled.csv'
judge_safe_L1_df=pd.read_csv(judge_safe_L1_path)
safe_L1_delete_cols=['ck_analysis_label','ckmb_analysis_label','d_dimer_analysis_label','hba1c_analysis_label',
                'ica_analysis_label','lacate_analysis_label','troponin_i_analysis_label',
                'troponin_t_analysis_label','creatinine_analysis_label_mean','hb_analysis_label_mean',
                'hct_analysis_label_mean','ck_analysis_label_mean','ck_analysis_label_x_mean']
judge_spirit_path=base_dir/'judge_spirit_df_filled.csv'
judge_spirit_df=pd.read_csv(judge_spirit_path)
spirit_delete_cols=['be_analysis_label' 'ck_analysis_label' 'ckmb_analysis_label' 'd_dimer_analysis_label' 'ica_analysis_label''lacate_analysis_label' 'troponin_i_analysis_label' 'troponin_t_analysis_label'
                        'creatinine_analysis_label_mean''hb_analysis_label_mean' 'hct_analysis_label_mean'
                        'ck_analysis_label_mean' 'ck_analysis_label_x_mean']
judge_unsafety_L2_path=base_dir/'judge_unsafety_L2_df_filled.csv'
judge_unsafety_L2_df=pd.read_csv(judge_unsafety_L2_path)
unsafety_L2_delete_cols=['d_dimer_analysis_label','hba1c_analysis_label',
                'ica_analysis_label','lacate_analysis_label',
                'troponin_t_analysis_label','creatinine_analysis_label_mean','hb_analysis_label_mean',
                'hct_analysis_label_mean','ck_analysis_label_mean','ck_analysis_label_x_mean']
judge_vomit_path=base_dir/'judge_vomit_df_filled.csv'
judge_vomit_df=pd.read_csv(judge_vomit_path)
vomit_delete_cols=['albumin_analysis_label' 'alp_analysis_label' 'alt_analysis_label''aptt_analysis_label' 'ast_analysis_label' 'be_analysis_label'
                        'bun_analysis_label' 'calcium_analysis_label' 'chloride_analysis_label''ck_analysis_label' 'ckmb_analysis_label' 'creatinine_analysis_label'
                        'crp_analysis_label' 'd_dimer_analysis_label' 'fibrinogen_analysis_label''glucose_analysis_label' 'hb_analysis_label' 
                        'hco3_analysis_label' 'hct_analysis_label' 'ica_analysis_label''lacate_analysis_label' 'lymphocyte_analysis_label'
                        'paco2_analysis_label' 'pao2_analysis_label' 'ph_analysis_label''phosphorus_analysis_label' 'platelet_analysis_label'
                        'potassium_analysis_label' 'ptinr_analysis_label' 'sao2_analysis_label''seg_analysis_label' 'sodium_analysis_label'
                        'total_bilirubin_analysis_label' 'total_protein_analysis_label''troponin_i_analysis_label' 'troponin_t_analysis_label'
                        'wbc_analysis_label' 'creatinine_analysis_label_mean''hb_analysis_label_mean' 'hct_analysis_label_mean'
                        'ck_analysis_label_mean' 'ck_analysis_label_x_mean' 'spo2_label''spo2_label_mean']
delete_dict={'judge_digest':(judge_digest_df,digest_delete_cols),'judge_pain':(judge_pain_df,pain_delete_cols),'judge_respiratory':(judge_respiratory_df,respiratory_delete_cols),
             'judge_safe_L1':(judge_safe_L1_df,safe_L1_delete_cols),'judge_spirit':(judge_spirit_df,spirit_delete_cols),'judge_unsafety_L2':(judge_unsafety_L2_df,unsafety_L2_delete_cols),
             'judge_vomit':(judge_vomit_df,vomit_delete_cols)}
for fname,(df,delete_cols) in delete_dict.items():
    print(f"dealing with {fname}")
    deal_df=df.copy()
    deal_df.drop(columns=delete_cols,inplace=True,errors="ignore")
    for  col in deal_df.columns:
      deal_df[col]=deal_df[col].fillna(deal_df[col].max()+1)
      deal_df.to_csv(base_dir/f'{fname}_for_lasso.csv',index=False)
    print(f"{fname}_for_lasso.csv created")