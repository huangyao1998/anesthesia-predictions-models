import pandas as pd
from pathlib import Path
import numpy as np
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")###建立读取路径
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\lac_operating")###建立存储路径
lab_operating_path=base_dir/"lab_operating.csv"###读取术中实验室数据文件路径
lab_operating_df=pd.read_csv(lab_operating_path)###读取术中实验室数据文件
lab_operating_df["op_id"]=lab_operating_df["op_id"].astype(int)###将术中实验室数据文件的op_id格式统一化
lab_operating_lac_df=lab_operating_df[lab_operating_df["item_name"]=="lacate"]###提取术中的乳酸数据
lab_operating_lac_df=lab_operating_lac_df.drop_duplicates(subset=["op_id","chart_time"],keep="first")###去重
lab_operating_lac_df=lab_operating_lac_df.rename(columns={"value":"lacate"})###将value列的直接命名为乳酸，即可删除item_name列，因为item_name列的值就是乳酸
lab_operating_lac_df=lab_operating_lac_df[["op_id","subject_id","chart_time","lacate"]]###提取需要的列
lac_operating_df=lab_operating_lac_df.copy()
lac_operating_df.to_csv(save_folder/"lac_operating.csv",index=False)###保存
print(f"lac_operating_df已生成,having{len(lac_operating_df)} rows")
lac_operating_ids_count=len(lac_operating_df["op_id"].unique())###统计op_id数量
print(f"lac_operating_ids having {lac_operating_ids_count} ids")
lac_operating_df["is_attention"]=lac_operating_df.groupby("op_id")["lacate"].transform(lambda x:(x>=2).any())###将乳酸值在手术期间出现大于2的op_id标记为注意
lac_operating_df["group_label"]=np.where(lac_operating_df["is_attention"],"lac_attention","lac_normal")###根据标记进行打标签
lac_operating_df_add_group_label=lac_operating_df.copy()
lac_normal_df=lac_operating_df_add_group_label[lac_operating_df_add_group_label["group_label"]=="lac_normal"].drop("group_label",axis=1)###按照标签拆分文件
lac_attention_df=lac_operating_df_add_group_label[lac_operating_df_add_group_label["group_label"]=="lac_attention"].drop("group_label",axis=1)###按照标签拆分文件
###以下为储存并检查文件
lac_normal_df.to_csv(save_folder/"lac_normal.csv",index=False)
print(f"lac_normal.csv saving,having{len(lac_normal_df)} rows")
lac_attention_df.to_csv(save_folder/"lac_attention.csv",index=False)
print(f"lac_attention.csv saving,having{len(lac_attention_df)} rows")
save_folder2=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\groups\lac_groups")
lac_normal_group=lac_normal_df.drop_duplicates(subset="op_id",keep="first")
lac_normal_group.to_csv(save_folder2/"lac_normal_group.csv",index=False)
print(f"lac_normal_group saving,having{len(lac_normal_group)} op_ids")
lac_attention_group=lac_attention_df.drop_duplicates(subset="op_id",keep="first")
lac_attention_group.to_csv(save_folder2/"lac_attention_group.csv",index=False)
print(f"lac_attention_group saving,having{len(lac_attention_group)} op_ids")
#步骤同上对钾离子进行分组
save_folder3=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\k_operating")
lab_operating_k_df=lab_operating_df[lab_operating_df["item_name"]=="potassium"]
lab_operating_k_df=lab_operating_k_df.drop_duplicates(subset=["op_id","chart_time"],keep="first")
lab_operating_k_df=lab_operating_k_df.rename(columns={"value":"potassium"})
lab_operating_k_df=lab_operating_k_df[["op_id","subject_id","chart_time","potassium"]]
k_operating_df=lab_operating_k_df.copy()
k_operating_df.to_csv(save_folder3/"k_operating.csv",index=False)
print(f"k_operating_df已生成,having{len(k_operating_df)} rows")
k_operating_ids_count=len(k_operating_df["op_id"].unique())
print(f"k_operating_ids having {k_operating_ids_count} ids")
###判断条件有所不同，按照op_id分组后，提取每组的钾离子的最大、最小值
k_group_max=k_operating_df.groupby("op_id")["potassium"].transform("max")
k_group_min=k_operating_df.groupby("op_id")["potassium"].transform("min")
k_condition_mix=(k_group_max>5.5)&(k_group_min<3.5)###如果最大值大于正常值最高限，最小值小于正常值最低限，标签：混合
k_condition_high=(k_group_max>5.5)&(k_group_min>=3.5)##如果最大值大于正常值最高限，最小值高于正常值最低限，标签：高
k_condition_low=(k_group_min<3.5)&(k_group_max<=5.5)##如果最大值小于正常值最高限，最小值低于正常值最低限，标签：低
k_operating_df['group_label']=np.select(condlist=[k_condition_mix, k_condition_high,k_condition_low],choicelist=["k_mix","k_high","k_low"],default="k_normal")###余下如果最大值小于正常值最高限，最小值大于正常值最低限，标签：正常
k_operating_df_add_group_label=k_operating_df.copy()
k_normal_df=k_operating_df_add_group_label[k_operating_df_add_group_label["group_label"]=="k_normal"].drop("group_label",axis=1)
k_high_df=k_operating_df_add_group_label[k_operating_df_add_group_label["group_label"]=="k_high"].drop("group_label",axis=1)
k_low_df=k_operating_df_add_group_label[k_operating_df_add_group_label["group_label"]=="k_low"].drop("group_label",axis=1)
k_mix_df=k_operating_df_add_group_label[k_operating_df_add_group_label["group_label"]=="k_mix"].drop("group_label",axis=1)
k_normal_df.to_csv(save_folder3/"k_normal.csv",index=False)
print(f"k_normal.csv saving,having{len(k_normal_df)} rows")
k_high_df.to_csv(save_folder3/"k_high.csv",index=False)
print(f"k_high.csv saving,having{len(k_high_df)} rows")
k_low_df.to_csv(save_folder3/"k_low.csv",index=False)
print(f"k_low.csv saving,having{len(k_low_df)} rows")
k_mix_df.to_csv(save_folder3/"k_mix.csv",index=False)
print(f"k_normal.csv saving,having{len(k_mix_df)} rows")
save_folder4=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\groups\k_groups")
k_normal_group=k_normal_df.drop_duplicates(subset="op_id",keep="first")
k_normal_group.to_csv(save_folder4/"k_normal_group.csv",index=False)
print(f"k_normal_group saving,having{len(k_normal_group)} op_ids")
k_low_group=k_low_df.drop_duplicates(subset="op_id",keep="first")
k_low_group.to_csv(save_folder4/"k_low_group.csv",index=False)
print(f"k_low_group saving,having{len(k_low_group)} op_ids")
k_high_group=k_high_df.drop_duplicates(subset="op_id",keep="first")
k_high_group.to_csv(save_folder4/"k_high_group.csv",index=False)
print(f"k_high_group saving,having{len(k_high_group)} op_ids")
k_mix_group=k_mix_df.drop_duplicates(subset="op_id",keep="first")
k_mix_group.to_csv(save_folder4/"k_mix_group.csv",index=False)
print(f"k_mix_group saving,having{len(k_mix_group)} op_ids")
###步骤同上对钾离子进行分组
save_folder5=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\glu_operating")
lab_operating_glu_df=lab_operating_df[lab_operating_df["item_name"]=="glucose"]
lab_operating_glu_df=lab_operating_glu_df.drop_duplicates(subset=["op_id","chart_time"],keep="first")
lab_operating_glu_df=lab_operating_glu_df.rename(columns={"value":"glucose"})
lab_operating_glu_df=lab_operating_glu_df[["op_id","subject_id","chart_time","glucose"]]
glu_operating_df=lab_operating_glu_df.copy()
glu_operating_df.to_csv(save_folder5/"glu_operating.csv",index=False)
print(f"glu_operating_df已生成,having{len(glu_operating_df)} rows")
glu_operating_ids_count=len(glu_operating_df["op_id"].unique())
print(f"glu_operating_ids having {glu_operating_ids_count} ids")
###判断逻辑同钾离子判断逻辑
glu_group_max=glu_operating_df.groupby("op_id")["glucose"].transform("max")
glu_group_min=glu_operating_df.groupby("op_id")["glucose"].transform("min")
glu_condition_mix=(glu_group_max>180)&(glu_group_min<70)
glu_condition_high=(glu_group_max>180)&(glu_group_min>=70)
glu_condition_low=(glu_group_min<70)&(glu_group_max<=180)
glu_operating_df['group_label']=np.select(condlist=[glu_condition_mix, glu_condition_high,glu_condition_low],choicelist=["glu_mix","glu_high","glu_low"],default="glu_normal")
glu_operating_df_add_group_label=glu_operating_df.copy()
glu_normal_df=glu_operating_df_add_group_label[glu_operating_df_add_group_label["group_label"]=="glu_normal"].drop("group_label",axis=1)
glu_high_df=glu_operating_df_add_group_label[glu_operating_df_add_group_label["group_label"]=="glu_high"].drop("group_label",axis=1)
glu_low_df=glu_operating_df_add_group_label[glu_operating_df_add_group_label["group_label"]=="glu_low"].drop("group_label",axis=1)
glu_mix_df=glu_operating_df_add_group_label[glu_operating_df_add_group_label["group_label"]=="glu_mix"].drop("group_label",axis=1)
glu_normal_df.to_csv(save_folder5/"glu_normal.csv",index=False)
print(f"glu_normal.csv saving,having{len(glu_normal_df)} rows")
glu_high_df.to_csv(save_folder5/"glu_high.csv",index=False)
print(f"glu_high.csv saving,having{len(glu_high_df)} rows")
glu_low_df.to_csv(save_folder5/"glu_low.csv",index=False)
print(f"glu_low.csv saving,having{len(glu_low_df)} rows")
glu_mix_df.to_csv(save_folder5/"glu_mix.csv",index=False)
print(f"glu_mix.csv saving,having{len(glu_mix_df)} rows")
save_folder6=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\groups\glu_groups")
glu_normal_group=glu_normal_df.drop_duplicates(subset="op_id",keep="first")
glu_normal_group.to_csv(save_folder6/"glu_normal_group.csv",index=False)
print(f"glu_normal_group saving,having{len(glu_normal_group)} op_ids")
glu_low_group=glu_low_df.drop_duplicates(subset="op_id",keep="first")
glu_low_group.to_csv(save_folder6/"glu_low_group.csv",index=False)
print(f"glu_low_group saving,having{len(glu_low_group)} op_ids")
glu_high_group=glu_high_df.drop_duplicates(subset="op_id",keep="first")
glu_high_group.to_csv(save_folder6/"glu_high_group.csv",index=False)
print(f"glu_high_group saving,having{len(glu_high_group)} op_ids")
glu_mix_group=glu_mix_df.drop_duplicates(subset="op_id",keep="first")
glu_mix_group.to_csv(save_folder6/"glu_mix_group.csv",index=False)
print(f"glu_mix_group saving,having{len(glu_mix_group)} op_ids")