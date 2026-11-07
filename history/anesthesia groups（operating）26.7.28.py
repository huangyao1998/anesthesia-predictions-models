import numpy as np
import pandas as pd
from pathlib import Path
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")###建立读取路径
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\acid-base_operating")###建立存储路径
save_folder1=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")
lab_operating_path=base_dir/"lab_operating.csv"###读取术中监测数据文件路径
lab_operating_df=pd.read_csv(lab_operating_path)###读取术中检测数据文件
lab_operating_df["op_id"]=lab_operating_df["op_id"].astype(int)###将术中监测数据文件的op_id格式统一化
lab_operating_paco2_df=lab_operating_df[lab_operating_df["item_name"]=="paco2"]###提取术中的paco2数据
lab_operating_paco2_df=lab_operating_paco2_df.drop_duplicates(subset=["op_id","chart_time"],keep="first")###去重
print("lab_operating_paco2_df已生成")
lab_operating_hco3_df=lab_operating_df[lab_operating_df["item_name"]=="hco3"]###提取术中的hco3数据
lab_operating_hco3_df=lab_operating_hco3_df.drop_duplicates(subset=["op_id","chart_time"],keep="first")###去重
print("lab_operating_hco3_df已生成")
lab_operating_ph_df=lab_operating_df[lab_operating_df["item_name"]=="ph"]###提取术中的hco3数据
lab_operating_ph_df=lab_operating_ph_df.drop_duplicates(subset=["op_id","chart_time"],keep="first")###去重
print("lab_operating_ph_df已生成")
acid_base_operating_merge_df1=lab_operating_ph_df.merge(lab_operating_paco2_df,on=["op_id","chart_time"],how="inner")###合并paco2和ph表
acid_base_operating_total_df=acid_base_operating_merge_df1.merge(lab_operating_hco3_df,on=["op_id","chart_time"],how="inner")###合并paco2、ph、hco3
acid_base_operating_total_df=acid_base_operating_total_df.rename(columns={"value_x":"ph","value_y":"paco2","value":"hco3","value_x_x":"ph"})###给相应列改名，以便之后操作
acid_base_operating_df=acid_base_operating_total_df[["op_id","subject_id","chart_time","anstart_time","anend_time","paco2","hco3","ph"]]
acid_base_operating_df = acid_base_operating_df.sort_values("chart_time").drop_duplicates(subset="op_id", keep="first")
op_id_count = len(acid_base_operating_total_df["op_id"].unique())  ###查看op_id数
###提取相应列生成酸碱总表
acid_base_operating_df.to_csv(save_folder1/"acid_base_operating.csv",index=False)###保存
print("acid_base_operating.csv saving")
print(f"acid_base_operating.csv having {len(acid_base_operating_df)} rows")
print(f"acid_base_operating.csv having {op_id_count} op_ids")
df=acid_base_operating_df.copy()
ph_bad=(df["ph"]<7.35)|(df["ph"]>7.45)###设定ph不正常条件，任意ph测量值不在正常范围内
hco3_bad=~df["hco3"].between(22,27)###设定hco3不正常条件，任意hco3测量值不在正常范围内
paco2_bad = ~df["paco2"].between(35, 45)###设定paco2不正常条件，任意paco2测量值不在正常范围内
conditions=[(~ph_bad)&(~hco3_bad) &(~paco2_bad), (ph_bad)& (hco3_bad) & (paco2_bad),(ph_bad)& (hco3_bad) & (~paco2_bad),
            (ph_bad)& (hco3_bad) & (~paco2_bad),(ph_bad)& (~hco3_bad) & (~paco2_bad),(~ph_bad)&(hco3_bad) &(paco2_bad),
            (~ph_bad)&(hco3_bad) &(~paco2_bad), (~ph_bad)&(~hco3_bad) &(paco2_bad)]###如果三组均正常 ###如果ph不正常  ###hco3不正常和paco2正常###hco3正常和paco2不正常###hco3和paco2不正常
labels=["ph_normal","ph_bad_both_bad", "ph_bad_with_hco3_bad","ph_bad_with_paco2_bad",
        "ph_bad_with_none","both_attention","attention_hco3","attention_paco2"]###标签：正常 ###hco3和paco2也不正常 ###标签：三者均不正常###标签：ph和hco3不正常，paco2正常 ###标签：ph和paco2不正常，hco3正常
df["group_label"]=np.select(conditions,labels,default="unknown")
acid_base_operating_df_add_group_label=df.copy()
###以下为按照标签拆分文件
ph_normal_df=acid_base_operating_df_add_group_label[acid_base_operating_df_add_group_label["group_label"]=="ph_normal"].drop("group_label",axis=1)
ph_attention_paco2_df=acid_base_operating_df_add_group_label[acid_base_operating_df_add_group_label["group_label"]=="attention_paco2"].drop("group_label",axis=1)
ph_attention_hco3_df=acid_base_operating_df_add_group_label[acid_base_operating_df_add_group_label["group_label"]=="attention_hco3"].drop("group_label",axis=1)
ph_attention_both_df=acid_base_operating_df_add_group_label[acid_base_operating_df_add_group_label["group_label"]=="both_attention"].drop("group_label",axis=1)
ph_bad_both_bad_df=acid_base_operating_df_add_group_label[acid_base_operating_df_add_group_label["group_label"]=="ph_bad_both_bad"].drop("group_label",axis=1)
ph_bad_with_hco3_bad_df=acid_base_operating_df_add_group_label[acid_base_operating_df_add_group_label["group_label"]=="ph_bad_with_hco3_bad"].drop("group_label",axis=1)
ph_bad_with_paco2_bad_df=acid_base_operating_df_add_group_label[acid_base_operating_df_add_group_label["group_label"]=="ph_bad_with_paco2_bad"].drop("group_label",axis=1)
ph_bad_with_none_df=acid_base_operating_df_add_group_label[acid_base_operating_df_add_group_label["group_label"]=="ph_bad_with_none"].drop("group_label",axis=1)
###保存并检测行数是否正确
ph_normal_df.to_csv(save_folder/"ph_normal.csv",index=False)
print(f"ph_normal.csv saving,having{len(ph_normal_df)} rows")
ph_attention_paco2_df.to_csv(save_folder/"ph_attention_paco2.csv",index=False)
print(f"ph_attention_paco2.csv saving,having{len(ph_attention_paco2_df)} rows")
ph_attention_hco3_df.to_csv(save_folder/"ph_attention_hco3.csv",index=False)
print(f"ph_attention_hco3.csv saving,having{len(ph_attention_hco3_df)} rows")
ph_attention_both_df.to_csv(save_folder/"ph_attention_both.csv",index=False)
print(f"ph_attention_both.csv saving,having{len(ph_attention_both_df)} rows")
ph_bad_both_bad_df.to_csv(save_folder/"ph_bad_both_bad.csv",index=False)
print(f"ph_bad_both_bad.csv saving,having{len(ph_bad_both_bad_df)} rows")
ph_bad_with_hco3_bad_df.to_csv(save_folder/"ph_bad_with_hco3_bad.csv",index=False)
print(f"ph_bad_with_hco3.csv saving,having{len(ph_bad_with_hco3_bad_df)} rows")
ph_bad_with_paco2_bad_df.to_csv(save_folder/"ph_bad_with_paco2_bad.csv",index=False)
print(f"ph_bad_with_paco2.csv saving,having{len(ph_bad_with_paco2_bad_df)} rows")
ph_bad_with_none_df.to_csv(save_folder/"ph_bad_with_none.csv",index=False)
print(f"ph_bad_with_none.csv saving,having{len(ph_bad_with_none_df)} rows")
save_folder2=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\groups\acid_base groups")
ph_normal_group=ph_normal_df.drop_duplicates(subset="op_id",keep="first")
ph_normal_group.to_csv(save_folder2/"ph_normal_group.csv",index=False)
print(f"ph_normal_group.csv saving,having{len(ph_normal_group)} op_ids")
ph_attention_paco2_group=ph_attention_paco2_df.drop_duplicates(subset="op_id",keep="first")
ph_attention_paco2_group.to_csv(save_folder2/"ph_attention_paco2_group.csv",index=False)
print(f"ph_attention_paco2_group.csv saving,having{len(ph_attention_paco2_group)} op_ids")
ph_attention_hco3_group=ph_attention_hco3_df.drop_duplicates(subset="op_id",keep="first")
ph_attention_hco3_group.to_csv(save_folder2/"ph_attention_hco3_group.csv",index=False)
print(f"ph_attention_hco3_group.csv saving,having{len(ph_attention_hco3_group)} op_ids")
ph_attention_both_group=ph_attention_both_df.drop_duplicates(subset="op_id",keep="first")
ph_attention_both_group.to_csv(save_folder2/"ph_attention_both_group.csv",index=False)
print(f"ph_attention_both_group saving,having{len(ph_attention_both_group)} op_ids")
ph_bad_both_bad_group=ph_bad_both_bad_df.drop_duplicates(subset="op_id",keep="first")
ph_bad_both_bad_group.to_csv(save_folder2/"ph_bad_both_bad_group.csv",index=False)
print(f"ph_bad_both_bad_group saving,having{len(ph_bad_both_bad_group)} op_ids")
ph_bad_with_hco3_bad_group=ph_bad_with_hco3_bad_df.drop_duplicates(subset="op_id",keep="first")
ph_bad_with_hco3_bad_group.to_csv(save_folder2/"ph_bad_with_hco3_bad_group.csv",index=False)
print(f"ph_bad_with_hco3_bad_group saving,having{len(ph_bad_with_hco3_bad_group)} op_ids")
ph_bad_with_paco2_bad_group=ph_bad_with_paco2_bad_df.drop_duplicates(subset="op_id",keep="first")
ph_bad_with_paco2_bad_group.to_csv(save_folder2/"ph_bad_with_paco2_bad_group.csv",index=False)
print(f"ph_bad_with_paco2_group saving,having{len(ph_bad_with_paco2_bad_group)} op_ids")
ph_bad_with_none_group=ph_bad_with_none_df.drop_duplicates(subset="op_id",keep="first")
ph_bad_with_none_group.to_csv(save_folder2/"ph_bad_with_none_group.csv",index=False)
print(f"ph_bad_with_none_group saving,having{len(ph_bad_with_none_group)} op_ids")


