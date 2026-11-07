import pandas as pd
from pathlib import Path
after_operate_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\after_operate")
save_folder=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\after_operate\age_factory')
group_dicts={}
for group_dir in after_operate_dir.glob('*group*'):
    for csv_file in group_dir.rglob('*.csv'):
        name=csv_file.name
        folder_path=csv_file.parent
        if folder_path not in group_dicts:
            group_dicts[folder_path]={}
        if 'feature_branch'in name:
            group_dicts[folder_path]['branch']=pd.read_csv(csv_file)
        elif 'feature_total' in name:
            group_dicts[folder_path]['total']=pd.read_csv(csv_file)
    saved_list=[]
    empty_list=[]
    for folder_path,inner_dict in group_dicts.items():
        df = inner_dict['branch']
        df['feature'] = df['feature'].astype(str).str.split('_analysis_label').str[0]+'_analysis_label'
        group_dicts[csv_file.parent]['branch'] = df
        folder_name=folder_path.name
        name_prefix = folder_name.replace('_group', '')
        merged_list=pd.merge(inner_dict['branch'],inner_dict['total'],on='feature',how="inner")[['feature']].drop_duplicates()
        if merged_list.empty:
            empty_list.append(name_prefix)
        merged_list=merged_list.to_csv(save_folder/f'{name_prefix}_dangerous_factory.csv',index=False,encoding='utf-8-sig')
        saved_list.append(name_prefix)
print(f'attention!,{empty_list} no feature')
print(f"{saved_list} saved")