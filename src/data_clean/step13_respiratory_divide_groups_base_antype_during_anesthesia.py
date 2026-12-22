"""
术中呼吸分组（基于麻醉方式）模块
目的：将术中呼吸基于麻醉方式按照分组规则分组
"""
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore",category=FutureWarning)
base_dir=Path(__file__).resolve().parents[2]
have_R_path=base_dir/"temp_data/temp_clean_data/06_have_R_smooth.csv"
no_R_path=base_dir/"temp_data/temp_clean_data/06_no_R_smooth.csv"
have_R_smooth_df=pd.read_csv(have_R_path)
have_R_smooth_df=have_R_smooth_df.sort_values(by=["op_id","chart_time"])
have_R_op_id_number=have_R_smooth_df['op_id'].nunique()
print("have_R_op_id rows number：")
print(have_R_op_id_number)
no_R_smooth_df=pd.read_csv(no_R_path)
no_R_smooth_df=no_R_smooth_df.sort_values(by=["op_id","chart_time"])
no_R_op_id_number=no_R_smooth_df['op_id'].nunique()
print("no_R_op_id rows number：")
print(no_R_op_id_number)
save_folder=base_dir/"temp_data/temp_divide_group/temp_R_groups"
save_folder.mkdir(parents=True,exist_ok=True)
def get_have_R_groups_label(x):
    """
    有自主呼吸分组规则：
    1.若该手术记录中血氧饱和度高全部高于95定义为正常
    2.若该手术记录中血氧饱和度只要有1条记录小于等于95定义为不正常
    """
    spo2_ok = (x > 95).all()
    if spo2_ok:
        return "normal"
    else:
        return "unnormal"
have_R_smooth_df["R_groups_label"]=have_R_smooth_df.groupby("op_id")["spo2_smooth"].transform(get_have_R_groups_label)
have_R_normal=have_R_smooth_df[have_R_smooth_df["R_groups_label"]=="normal"].drop("R_groups_label",axis=1)
have_R_unnormal=have_R_smooth_df[have_R_smooth_df["R_groups_label"]=="unnormal"].drop("R_groups_label",axis=1)
have_R_normal_df=have_R_normal[["op_id"]].drop_duplicates(subset=["op_id"],keep="first")
have_R_normal_df.to_csv(save_folder/"02_have_R_normal.csv",index=False)
print(f"have_R_normal.csv已保存,共{len(have_R_normal_df)}rows")
have_R_unnormal_df=have_R_unnormal[["op_id"]].drop_duplicates(subset=["op_id"],keep="first")
have_R_unnormal_df.to_csv(save_folder/"02_have_R_unnormal.csv",index=False)
print(f"have_R_unnormal.csv已保存,共{len(have_R_unnormal_df)}rows")
have_R_total_op_id_number=len(have_R_normal_df)+len(have_R_unnormal_df)
# 检查分组后数据量是否匹配
if have_R_total_op_id_number==have_R_op_id_number:
    print("数据量匹配")
else:
    print("数据量不匹配")
def get_no_R_groups_label(group_df):
    """
    无自主呼吸分组规则：
    1.若该手术记录中血氧饱和度高全部高于95且呼吸末二氧化碳在30-45范围内定义为正常
    2.若该手术记录中血氧饱和度只要有1条记录小于等于95定义为不正常
    3.若该手术记录中血氧饱和度高于95但呼吸末二氧化碳不在30-45范围内定义为注意呼吸末二氧化碳（该不定义为不正常是因为其风险程度小于氧饱下降）
    """
    x=group_df["spo2_smooth"]
    y=group_df["etco2_smooth"]
    etco2_cond_low=((y<30).astype(int).rolling(window=3).sum()==3).any()
    etco2_cond_high=(y>45).any()
    spo2_ok = (x > 95).all()
    etco2_ok = not(etco2_cond_low or etco2_cond_high)
    if spo2_ok:
        if etco2_ok:
            return "normal"
        else:
            return "etco2_attention"
    else:
        return "unnormal"
group_labels=no_R_smooth_df.groupby("op_id").apply(get_no_R_groups_label)
no_R_smooth_df["R_groups_label"]=no_R_smooth_df["op_id"].map(group_labels)
no_R_normal=no_R_smooth_df[no_R_smooth_df["R_groups_label"]=="normal"].drop("R_groups_label",axis=1)
no_R_unnormal=no_R_smooth_df[no_R_smooth_df["R_groups_label"]=="unnormal"].drop("R_groups_label",axis=1)
no_R_etco2_attention=no_R_smooth_df[no_R_smooth_df["R_groups_label"]=="etco2_attention"].drop("R_groups_label",axis=1)
no_R_normal_df=no_R_normal[["op_id"]].drop_duplicates(subset=["op_id"],keep="first")
no_R_normal_df.to_csv(save_folder/"02_no_R_normal.csv",index=False)
print(f"02_no_R_normal.csv已保存,共{len(no_R_normal_df)}rows")
no_R_unnormal_df=no_R_unnormal[["op_id"]].drop_duplicates(subset=["op_id"],keep="first")
no_R_unnormal_df.to_csv(save_folder/"02_no_R_unnormal.csv",index=False)
print(f"02_no_R_unnormal.csv已保存,共{len(no_R_unnormal_df)}rows")
no_R_etco2_attention_df=no_R_etco2_attention[["op_id"]].drop_duplicates(subset=["op_id"],keep="first")
no_R_etco2_attention_df.to_csv(save_folder/"02_no_R_etco2_attention.csv",index=False)
print(f"02_no_R_etco2_attention.csv已保存,共{len(no_R_etco2_attention_df)}rows")
no_R_total_op_id_number=len(no_R_normal_df)+len(no_R_unnormal_df)+len(no_R_etco2_attention_df)
# 检查分组后数据量是否匹配
if no_R_total_op_id_number==no_R_op_id_number:
    print("数据量匹配")
else:
    print("数据量不匹配")







