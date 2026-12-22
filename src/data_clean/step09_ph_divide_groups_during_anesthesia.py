"""
术中血气分组模块
目的：将术中血压按照分组规则分组
"""
import pandas as pd
from pathlib import Path
import numpy as np
base_dir=Path(__file__).resolve().parents[2]
ph_clean_path=base_dir/"temp_data/temp_clean_data/07_acid_base_during_anesthesia_clean.csv"
ph_clean_df=pd.read_csv(ph_clean_path)
op_id_number=ph_clean_df["op_id"].unique()
save_folder=base_dir/"temp_data/temp_divide_group/temp_ph_groups"
save_folder.mkdir(parents=True,exist_ok=True)
def ph_group_during_anesthesia(df):
    """
    根据临床规则将术中血气分为血气正常组，呼吸性酸中毒，呼吸性碱中毒，代谢性酸中毒，代谢性碱中毒，混合性酸碱中毒 5类
    """
    ph_ok1=(df["ph"]>=7.35)
    ph_ok2=(df["ph"]<=7.45)
    paco2_ok1=(df["paco2"]>=35)
    paco2_ok2=(df["paco2"]<=45)
    hco3_ok1=(df["hco3"]>=22)
    hco3_ok2=(df["hco3"]<=29)
    conditions=[ph_ok2 & ph_ok1 & paco2_ok1 & paco2_ok2 & hco3_ok1 & hco3_ok2,(~ph_ok1) & paco2_ok1 & paco2_ok2 & hco3_ok1 & hco3_ok2,
                (~ph_ok1) & (~paco2_ok2),(~ph_ok1) & (~hco3_ok1),(~ph_ok2) & (~paco2_ok1),(~ph_ok2) & (~hco3_ok2),(~ph_ok2) & paco2_ok1 & paco2_ok2 & hco3_ok1 & hco3_ok2]
    choices=["normal",False,"R_acid","M_acid","R_base","M_base",False]
    return np.select(conditions,choices,default="acid_base_mix")
# 对呼吸性酸中毒，呼吸性碱中毒，代谢性酸中毒，代谢性碱中毒通过代偿公式判断是否混入混合性酸碱中毒
ph_clean_df["tag"]=ph_group_during_anesthesia(ph_clean_df)
ph_clean_df=ph_clean_df[ph_clean_df["tag"]!=False].copy()
cond_R_acid=(ph_clean_df["tag"]=="R_acid")&((ph_clean_df["hco3"]>=21+0.4*(ph_clean_df["paco2"]-40))&
(ph_clean_df["hco3"]<=27+0.4*(ph_clean_df["paco2"]-40)))
cond_M_acid=(ph_clean_df["tag"]=="M_acid")&((ph_clean_df["paco2"]>=1.5*ph_clean_df["hco3"]+6)&
(ph_clean_df["paco2"]<=1.5*ph_clean_df["hco3"]+10))
cond_R_base=(ph_clean_df["tag"]=="R_base")&(ph_clean_df["hco3"]>=21.5-2*(40-ph_clean_df["paco2"])/10)&(
ph_clean_df["hco3"]>=26.5-2*(40-ph_clean_df["paco2"])/10)
cond_M_base=(ph_clean_df["tag"]=="M_base")&(ph_clean_df["paco2"]>=35+0.9*(ph_clean_df["hco3"]-24))&(
ph_clean_df["paco2"]<=45+0.9*(ph_clean_df["hco3"]-24))
ph_clean_df["tag"]=np.where((ph_clean_df["tag"]=="normal")|cond_M_base|cond_R_base|cond_M_acid|cond_R_acid,ph_clean_df["tag"],"acid_base_mix")
ph_normal_df=ph_clean_df[ph_clean_df["tag"]=="normal"].copy()
# 保存各分组文件
ph_normal_df=ph_normal_df[["op_id"]].drop_duplicates(subset=["op_id"],keep="first")
ph_normal_df.to_csv(save_folder/"ph_normal_group.csv",index=False)
print(f"ph_normal_group已保存，有{len(ph_normal_df)}条")
ph_R_acid_df=ph_clean_df[ph_clean_df["tag"]=="R_acid"].copy()
ph_R_acid_df=ph_R_acid_df[["op_id"]].drop_duplicates(subset=["op_id"],keep="first")
ph_R_acid_df.to_csv(save_folder/"ph_R_acid_group.csv",index=False)
print(f"ph_R_acid_group已保存，有{len(ph_R_acid_df)}条")
ph_M_acid_df=ph_clean_df[ph_clean_df["tag"]=="M_acid"].copy()
ph_M_acid_df=ph_M_acid_df[["op_id"]].drop_duplicates(subset=["op_id"],keep="first")
ph_M_acid_df.to_csv(save_folder/"ph_M_acid_group.csv",index=False)
print(f"ph_M_acid_group已保存，有{len(ph_M_acid_df)}条")
ph_R_base_df=ph_clean_df[ph_clean_df["tag"]=="R_base"].copy()
ph_R_base_df=ph_R_base_df[["op_id"]].drop_duplicates(subset=["op_id"],keep="first")
ph_R_base_df.to_csv(save_folder/"ph_R_base_group.csv",index=False)
print(f"ph_R_base_group已保存，有{len(ph_R_base_df)}条")
ph_M_base_df=ph_clean_df[ph_clean_df["tag"]=="M_base"].copy()
ph_M_base_df=ph_M_base_df[["op_id"]].drop_duplicates(subset=["op_id"],keep="first")
ph_M_base_df.to_csv(save_folder/"ph_M_base_group.csv",index=False)
print(f"ph_M_base_group已保存，有{len(ph_M_base_df)}条")
ph_mix_df=ph_clean_df[ph_clean_df["tag"]=="acid_base_mix"].copy()
ph_mix_df=ph_mix_df[["op_id"]].drop_duplicates(subset=["op_id"],keep="first")
ph_mix_df.to_csv(save_folder/"ph_mix_group.csv",index=False)
print(f"ph_mix_group已保存，有{len(ph_mix_df)}条")
# 检查分支后数据量和分组前是否匹配
if len(op_id_number)==len(ph_normal_df)+len(ph_R_acid_df)+len(ph_M_acid_df)+len(ph_R_base_df)+len(ph_M_base_df)+len(ph_mix_df):
    print("数据量匹配")
else:
     print("数据量不匹配")
