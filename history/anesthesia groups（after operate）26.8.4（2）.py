import pandas as pd
from pathlib import Path
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\mews")###读取公共路径
###以下为读取文件
bt_label_path=base_dir / "bt_label.csv"
bt_label_df=pd.read_csv(bt_label_path)
rr_label_path=base_dir / "rr_label.csv"
rr_label_df=pd.read_csv(rr_label_path)
hr_label_path=base_dir / "hr_label.csv"
hr_label_df=pd.read_csv(hr_label_path)
sbp_label_path=base_dir / "sbp_label.csv"
sbp_label_df=pd.read_csv(sbp_label_path)
###以下为重命名相关列，以便之后操作
bt_label_df_rename=bt_label_df.rename(columns={"max_value":"bt","label":"bt_label"})
rr_label_df_rename=rr_label_df.rename(columns={"avg_value":"rr","label":"rr_label"})
hr_label_df_rename=hr_label_df.rename(columns={"avg_value":"hr","label":"hr_label"})
sbp_label_df_rename=sbp_label_df.rename(columns={"avg_value":"sbp","label":"sbp_label"})
###合并表格以便相加评分
merged_bt_rr=pd.merge(bt_label_df_rename,rr_label_df_rename,on=["op_id","time"],how="outer")
merged_bt_rr_hr=pd.merge(merged_bt_rr,hr_label_df_rename,on=["op_id","time"],how="outer")
merged_total=pd.merge(merged_bt_rr_hr,sbp_label_df_rename,on=["op_id","time"],how="outer")
###如果某个评分在某个时刻空缺，补充评分为0，同时对分数进行相加计算总分
for col in ["bt_label","rr_label","hr_label","sbp_label"]:
    merged_total[col]=merged_total[col].fillna(0)
merged_total["total_label"]=merged_total["bt_label"]+merged_total["rr_label"]+merged_total["hr_label"]+merged_total["sbp_label"]
merged_total_df=merged_total[["op_id","time","bt_label","rr_label","hr_label","sbp_label","total_label"]]
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\mews")
merged_total_df.to_csv(save_folder / "mews_total.csv",index=False)
print("files are saved")
###以下为筛选出每个时刻的总分都小于4分的为安全组，这部分数据用于进行术后恢复质量分组，大于4分的为不安全组，加强生命体征监测
filter_mask=merged_total_df.groupby("op_id")["total_label"].transform(lambda x:(x<=4).all())
mews_unsafe_df=merged_total_df[~filter_mask]
mews_safe_df=merged_total_df[filter_mask]
###以下为保存文件
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\mews")
mews_unsafe_df.to_csv(save_folder / "mews_unsafe.csv",index=False)
save_folder2=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\recover_quality")
mews_safe_df.to_csv(save_folder2 / "mews_safe.csv",index=False)
print("files are saved")
###以下为提取op_id生成新表，保存入分组文件
mews_safe_group=mews_safe_df[["op_id"]].copy()
mews_safe_group=mews_safe_group.drop_duplicates()
mews_unsafe_group=mews_unsafe_df[["op_id"]].copy()
mews_unsafe_group=mews_unsafe_group.drop_duplicates()
save_folder3=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\groups（after operate）")
mews_unsafe_group.to_csv(save_folder3/"mews_unsafe_group.csv",index=False)
mews_safe_group.to_csv(save_folder3/"mews_safe_group.csv",index=False)
print("files are saved")