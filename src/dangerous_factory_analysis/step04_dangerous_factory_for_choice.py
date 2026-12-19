from pathlib import Path
import pandas as pd
base_dir=Path(__file__).resolve().parents[2]
save_folder=base_dir/"temp_data/temp_dangerous_factory_anaylisis"
for dangerous_factory_path in base_dir.glob('temp_data/temp_dangerous_factory_anaylisis/*.csv'):
    if "train_for_model" in dangerous_factory_path.stem:
        df=pd.read_csv(dangerous_factory_path)
        name=dangerous_factory_path.stem.split('groups')[0]+"groups"
        if "safety" in dangerous_factory_path.stem:
            df=df[["op_id","group","age","antype","asa","spo2","wbc","crp","emop","creatinine","nibp_sbp","nibp_dbp","nibp_mbp","fibrinogen"]]
            df.to_csv(save_folder/f"{name}_dangerous_factory_train.csv",index=False)
            print(f"{name}_dangerous_factory_train.csv已保存")
        if "ph" in dangerous_factory_path.stem:
            df=df[["op_id","group","age","creatinine","spo2","hco3","crp","glucose","potassium","ph","ica","hb","hct","antype","emop","asa"]]
            df.to_csv(save_folder/f"{name}_dangerous_factory_train.csv",index=False)
            print(f"{name}_dangerous_factory_train.csv已保存")
        if "pain" in dangerous_factory_path.stem:
            df=df[["op_id","group","age","ica","wbc","crp","hba1c","antype","asa","emop","ph","spo2","seg","lymphocyte"]]
            df.to_csv(save_folder/f"{name}_dangerous_factory_train.csv",index=False)
            print(f"{name}_dangerous_factory_train.csv已保存")
        if "no_R" in dangerous_factory_path.stem:
            df=df[["op_id","group","age","spo2","hr","asa","hct","hb","creatinine","antype","bun","vent","nibp_sbp","nibp_mbp","nibp_dbp","rr","fio2"]]
            df.to_csv(save_folder/f"{name}_dangerous_factory_train.csv",index=False)
            print(f"{name}_dangerous_factory_train.csv已保存")
        if "mbp" in dangerous_factory_path.stem:
            df=df[["op_id","group","age","antype","nibp_dbp","nibp_sbp","nibp_mbp","bun","creatinine","sex","hr","potassium","hb","hct","ecmo","asa","iabp","ica","ck","ckmb",
                   "BMI"]]
            df.to_csv(save_folder/f"{name}_dangerous_factory_train.csv",index=False)
            print(f"{name}_dangerous_factory_train.csv已保存")
        if "have_R" in dangerous_factory_path.stem:
            df=df[["op_id","group","age","spo2","hr","asa","hct","hb","creatinine","antype","bun","vent","nibp_sbp","nibp_mbp","nibp_dbp","rr","fio2"]]
            df.to_csv(save_folder / f"{name}_dangerous_factory_train.csv", index=False)
            print(f"{name}_dangerous_factory_train.csv已保存")
        if "digest" in dangerous_factory_path.stem:
            df=df[["op_id","group","age","ica","asa","chloride","antype","albumin","antype","alp","ast","potassium","total_bilirubin"]]
            df.to_csv(save_folder / f"{name}_dangerous_factory_train.csv", index=False)
            print(f"{name}_dangerous_factory_train.csv已保存")
        if "cycle" in dangerous_factory_path.stem:
            df=df[["op_id","group","age","antype","creatinine","bun","asa","emop","potassium","ica","spo2","nibp_sbp","nibp_dbp","nibp_mbp"]]
            df.to_csv(save_folder / f"{name}_dangerous_factory_train.csv", index=False)
            print(f"{name}_dangerous_factory_train.csv已保存")
for dangerous_factory_path in base_dir.glob('temp_data/temp_dangerous_factory_anaylisis/*.csv'):
    if "test_for_model" in dangerous_factory_path.stem:
        df=pd.read_csv(dangerous_factory_path)
        name=dangerous_factory_path.stem.split('groups')[0]+"groups"
        if "safety" in dangerous_factory_path.stem:
            df=df[["op_id","group","age","antype","asa","spo2","wbc","crp","emop","creatinine","nibp_sbp","nibp_dbp","nibp_mbp","fibrinogen"]]
            df.to_csv(save_folder/f"{name}_dangerous_factory_test.csv",index=False)
            print(f"{name}_dangerous_factory_test.csv已保存")
        if "ph" in dangerous_factory_path.stem:
            df=df[["op_id","group","age","creatinine","spo2","hco3","crp","glucose","potassium","ph","ica","hb","hct","antype","emop","asa"]]
            df.to_csv(save_folder/f"{name}_dangerous_factory_test.csv",index=False)
            print(f"{name}_dangerous_factory_test.csv已保存")
        if "pain" in dangerous_factory_path.stem:
            df=df[["op_id","group","age","ica","wbc","crp","hba1c","antype","asa","emop","ph","spo2","seg","lymphocyte"]]
            df.to_csv(save_folder/f"{name}_dangerous_factory_test.csv",index=False)
            print(f"{name}_dangerous_factory_test.csv已保存")
        if "no_R" in dangerous_factory_path.stem:
            df=df[["op_id","group","age","spo2","hr","asa","hct","hb","creatinine","antype","bun","vent","nibp_sbp","nibp_mbp","nibp_dbp","rr","fio2"]]
            df.to_csv(save_folder/f"{name}_dangerous_factory_test.csv",index=False)
            print(f"{name}_dangerous_factory.csv已保存")
        if "mbp" in dangerous_factory_path.stem:
            df=df[["op_id","group","age","antype","nibp_dbp","nibp_sbp","nibp_mbp","bun","creatinine","sex","hr","potassium","hb","hct","ecmo","asa","iabp","ica","ck","ckmb",
                   "BMI"]]
            df.to_csv(save_folder/f"{name}_dangerous_factory_test.csv",index=False)
            print(f"{name}_dangerous_factory_test.csv已保存")
        if "have_R" in dangerous_factory_path.stem:
            df=df[["op_id","group","age","spo2","hr","asa","hct","hb","creatinine","antype","bun","vent","nibp_sbp","nibp_mbp","nibp_dbp","rr","fio2"]]
            df.to_csv(save_folder / f"{name}_dangerous_factory_test.csv", index=False)
            print(f"{name}_dangerous_factory_test.csv已保存")
        if "digest" in dangerous_factory_path.stem:
            df=df[["op_id","group","age","ica","asa","chloride","antype","albumin","antype","alp","ast","potassium","total_bilirubin"]]
            df.to_csv(save_folder / f"{name}_dangerous_factory_test.csv", index=False)
            print(f"{name}_dangerous_factory_test.csv已保存")
        if "cycle" in dangerous_factory_path.stem:
            df=df[["op_id","group","age","antype","creatinine","bun","asa","emop","potassium","ica","spo2","nibp_sbp","nibp_dbp","nibp_mbp"]]
            df.to_csv(save_folder / f"{name}_dangerous_factory_test.csv", index=False)
            print(f"{name}_dangerous_factory_test.csv已保存")