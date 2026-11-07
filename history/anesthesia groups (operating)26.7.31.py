import pandas as pd
from pathlib import Path
import numpy as np
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")###建立读取路径
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\ca_operating")###建立存储路径
lab_operating_path=base_dir/"lab_operating.csv"###读取术中实验室数据文件路径
lab_operating_df=pd.read_csv(lab_operating_path)###读取术中实验室数据文件
lab_operating_df["op_id"]=lab_operating_df["op_id"].astype(int)###将术中实验室数据文件的op_id格式统一化
lab_operating_ca_df=lab_operating_df[lab_operating_df["item_name"]=="calcium"]###提取术中的钙离子数据
lab_operating_ca_df=lab_operating_ca_df.drop_duplicates(subset=["op_id","chart_time"],keep="first")###去重
lab_operating_ca_df=lab_operating_ca_df.rename(columns={"value":"calcium"})###将value列的直接命名为钙离子，即可删除item_name列，因为item_name列的值就是乳酸
lab_operating_ca_df=lab_operating_ca_df[["op_id","subject_id","chart_time","calcium"]]###提取需要的列
ca_operating_df=lab_operating_ca_df.copy()
ca_operating_df.to_csv(save_folder/"ca_operating.csv",index=False)###保存
print(f"ca_operating_df已生成,having{len(ca_operating_df)} rows")
ca_operating_ids_count=len(ca_operating_df["op_id"].unique())###统计op_id数量
print(f"ca_operating_ids having {ca_operating_ids_count} ids")
ca_group_max=ca_operating_df.groupby("op_id")["calcium"].transform("max")###按照op_id分组后，提取每组的钾离子的最大
ca_group_min=ca_operating_df.groupby("op_id")["calcium"].transform("min")###按照op_id分组后，提取每组的钾离子的最小值
ca_condition_mix=(ca_group_max>10.4)&(ca_group_min<8.4)###如果最大值大于正常值最高限，最小值小于正常值最低限，标签：混合
ca_condition_high=(ca_group_max>10.4)&(ca_group_min>=8.4)##如果最大值大于正常值最高限，最小值高于正常值最低限，标签：高
ca_condition_low=(ca_group_min<8.4)&(ca_group_max<=10.4)##如果最大值小于正常值最高限，最小值低于正常值最低限，标签：低
ca_operating_df['group_label']=np.select(condlist=[ca_condition_mix, ca_condition_high,ca_condition_low],choicelist=["ca_mix","ca_high","ca_low"],default="ca_normal")###余下如果最大值小于正常值最高限，最小值大于正常值最低限，标签：正常
ca_operating_df_add_group_label=ca_operating_df.copy()
ca_normal_df=ca_operating_df_add_group_label[ca_operating_df_add_group_label["group_label"]=="ca_normal"].drop("group_label",axis=1)###按照标签拆分文件
ca_high_df=ca_operating_df_add_group_label[ca_operating_df_add_group_label["group_label"]=="ca_high"].drop("group_label",axis=1)###按照标签拆分文件
ca_low_df=ca_operating_df_add_group_label[ca_operating_df_add_group_label["group_label"]=="ca_low"].drop("group_label",axis=1)###按照标签拆分文件
ca_mix_df=ca_operating_df_add_group_label[ca_operating_df_add_group_label["group_label"]=="ca_mix"].drop("group_label",axis=1)###按照标签拆分文件
###以下为储存并检查文件
ca_normal_df.to_csv(save_folder/"ca_normal.csv",index=False)
print(f"ca_normal.csv saving,having{len(ca_normal_df)} rows")
ca_high_df.to_csv(save_folder/"ca_high.csv",index=False)
print(f"k_high.csv saving,having{len(ca_high_df)} rows")
ca_low_df.to_csv(save_folder/"ca_low.csv",index=False)
print(f"ca_low.csv saving,having{len(ca_low_df)} rows")
ca_mix_df.to_csv(save_folder/"ca_mix.csv",index=False)
print(f"ca_normal.csv saving,having{len(ca_mix_df)} rows")
save_folder2=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\groups\ca_groups")
ca_normal_group=ca_normal_df.drop_duplicates(subset="op_id",keep="first")
ca_normal_group.to_csv(save_folder2/"ca_normal_group.csv",index=False)
print(f"ca_normal_group saving,having{len(ca_normal_group)} op_ids")
ca_high_group=ca_high_df.drop_duplicates(subset="op_id",keep="first")
ca_high_group.to_csv(save_folder2/"ca_high_group.csv",index=False)
print(f"ca_high_group saving,having{len(ca_high_group)} op_ids")
ca_low_group=ca_low_df.drop_duplicates(subset="op_id",keep="first")
ca_low_group.to_csv(save_folder2/"ca_low_group.csv",index=False)
print(f"ca_low_group saving,having{len(ca_low_group)} op_ids")
ca_mix_group=ca_mix_df.drop_duplicates(subset="op_id",keep="first")
ca_mix_group.to_csv(save_folder2/"ca_mix_group.csv",index=False)
print(f"ca_mix_group saving,having{len(ca_mix_group)} op_ids")
#步骤同上对血红蛋白进行分组
save_folder3=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\hb_operating")
lab_operating_hb_df=lab_operating_df[lab_operating_df["item_name"]=="hb"]
lab_operating_hb_df=lab_operating_hb_df.drop_duplicates(subset=["op_id","chart_time"],keep="first")
lab_operating_hb_df=lab_operating_hb_df.rename(columns={"value":"hb"})
lab_operating_hb_df=lab_operating_hb_df[["op_id","subject_id","chart_time","hb"]]
hb_operating_df=lab_operating_hb_df.copy()
###判断条件有所不同，按照op_id分组后，将hb值在手术期间出现小于7的op_id标记为注意，###根据标记进行打标签
hb_operating_df["is_attention"]=hb_operating_df.groupby("op_id")["hb"].transform(lambda x:(x<7).any())
hb_operating_df["group_label"]=np.where(hb_operating_df["is_attention"],"hb_attention","hb_normal")
hb_operating_df_add_group_label=hb_operating_df.copy()
hb_operating_df.to_csv(save_folder3/"hb_operating.csv",index=False)
print(f"hb_operating_df已生成,having{len(hb_operating_df)} rows")
hb_operating_ids_count=len(hb_operating_df["op_id"].unique())
print(f"hb_operating_ids having {hb_operating_ids_count} ids")
hb_normal_df=hb_operating_df_add_group_label[hb_operating_df_add_group_label["group_label"]=="hb_normal"].drop("group_label",axis=1)
hb_attention_df=hb_operating_df_add_group_label[hb_operating_df_add_group_label["group_label"]=="hb_attention"].drop("group_label",axis=1)
hb_normal_df.to_csv(save_folder3/"hb_normal.csv",index=False)
print(f"hb_normal.csv saving,having{len(hb_normal_df)} rows")
hb_attention_df.to_csv(save_folder3/"hb_attention.csv",index=False)
print(f"hb_attention.csv saving,having{len(hb_attention_df)} rows")
save_folder4=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\groups\hb_groups")
hb_normal_group=hb_normal_df.drop_duplicates(subset="op_id",keep="first")
hb_normal_group.to_csv(save_folder4/"hb_normal_group.csv",index=False)
print(f"hb_normal_group saving,having{len(hb_normal_group)} op_ids")
hb_attention_group=hb_attention_df.drop_duplicates(subset="op_id",keep="first")
hb_attention_group.to_csv(save_folder4/"hb_attention_group.csv",index=False)
print(f"hb_attention_group saving,having{len(hb_attention_group)} op_ids")
#血小板分组和打标签逻辑同血红蛋白
save_folder5=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\plt_operating")
lab_operating_plt_df=lab_operating_df[lab_operating_df["item_name"]=="platelet"]
lab_operating_plt_df=lab_operating_plt_df.drop_duplicates(subset=["op_id","chart_time"],keep="first")
lab_operating_plt_df=lab_operating_plt_df.rename(columns={"value":"platelet"})
lab_operating_plt_df=lab_operating_plt_df[["op_id","subject_id","chart_time","platelet"]]
plt_operating_df=lab_operating_plt_df.copy()
plt_operating_df.to_csv(save_folder5/"plt_operating.csv",index=False)
print(f"plt_operating_df已生成,having{len(plt_operating_df)} rows")
plt_operating_ids_count=len(plt_operating_df["op_id"].unique())
print(f"plt_operating_ids having {plt_operating_ids_count} ids")
plt_operating_df["is_attention"]=plt_operating_df.groupby("op_id")["platelet"].transform(lambda x:(x<50).any())
plt_operating_df["group_label"]=np.where(plt_operating_df["is_attention"],"plt_attention","plt_normal")
plt_operating_df_add_group_label=plt_operating_df.copy()
plt_normal_df=plt_operating_df_add_group_label[plt_operating_df_add_group_label["group_label"]=="plt_normal"].drop("group_label",axis=1)
plt_attention_df=plt_operating_df_add_group_label[plt_operating_df_add_group_label["group_label"]=="plt_attention"].drop("group_label",axis=1)
plt_normal_df.to_csv(save_folder5/"plt_normal.csv",index=False)
print(f"plt_normal.csv saving,having{len(plt_normal_df)} rows")
plt_attention_df.to_csv(save_folder5/"plt_attention.csv",index=False)
print(f"plt_attention.csv saving,having{len(plt_attention_df)} rows")
save_folder6=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\groups\plt_groups")
plt_normal_group=plt_normal_df.drop_duplicates(subset="op_id",keep="first")
plt_normal_group.to_csv(save_folder6/"plt_normal_group.csv",index=False)
print(f"plt_normal_group saving,having{len(plt_normal_group)} op_ids")
plt_attention_group=plt_attention_df.drop_duplicates(subset="op_id",keep="first")
plt_attention_group.to_csv(save_folder6/"plt_attention_group.csv",index=False)
print(f"plt_attention_group saving,having{len(plt_attention_group)} op_ids")