import pandas as pd
from pathlib import Path
import numpy as np
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")###建立读取路径
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\respiratory_operating")###建立存储路径
vitals_operating_path=base_dir/"vitals_operating.csv"###读取术中监测数据文件路径
vitals_operating_df=pd.read_csv(vitals_operating_path)###读取术中检测数据文件
vitals_operating_df["op_id"]=vitals_operating_df["op_id"].astype(int)###将术中监测数据文件的op_id格式统一化
respiratory_operating_spo2_df=vitals_operating_df[vitals_operating_df["item_name"]=="spo2"]###提取术中的spo2数据
respiratory_operating_spo2_df=respiratory_operating_spo2_df.drop_duplicates(subset=["op_id","chart_time"],keep="first")###去重
print("respiratory_operating_spo2_df已生成")
respiratory_operating_etco2_df=vitals_operating_df[vitals_operating_df["item_name"]=="etco2"]###提取术中的etco2数据
respiratory_operating_etco2_df=respiratory_operating_etco2_df.drop_duplicates(subset=["op_id","chart_time"],keep="first")###去重
print("respiratory_operating_etco2_df已生成")
respiratory_operating_pplat_df=vitals_operating_df[vitals_operating_df["item_name"]=="pplat"]###提取术中的pplat数据
respiratory_operating_pplat_df=respiratory_operating_pplat_df.drop_duplicates(subset=["op_id","chart_time"],keep="first")###去重
print("respiratory_operating_pplat_df已生成")
operations_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\operations.csv")###读取手术文件路径
operations_df=pd.read_csv(operations_path)###读取手术文件
operations_antype_df=operations_df[["op_id","subject_id","antype"]]###提取手术id和手术类型
operations_antype_df=operations_antype_df.copy()
operations_antype_df["antype"]=np.where(operations_antype_df["antype"]=="General",1,0)###有自主呼吸为0，无自主呼吸为1
operations_antype_df=operations_antype_df.drop_duplicates(subset="op_id",keep="first")###去重
respiratory_operating_df_merge_id_spo2=respiratory_operating_spo2_df.merge(operations_antype_df,on=["op_id"],how="left")###将手术类型的值根据op_id赋给SPO2表
respiratory_operating_df_merge_etco2_pplat=respiratory_operating_etco2_df.merge(respiratory_operating_pplat_df,on=["op_id","chart_time"],how="inner")###将pplat和etco2这2个表通过op_id合并
respiratory_operating_df=respiratory_operating_df_merge_id_spo2.merge(respiratory_operating_df_merge_etco2_pplat,on=["op_id","chart_time"],how="left")###将合并的表格（pplat合并etco2)和spo2表格合并
antype_1_count=(respiratory_operating_df["antype"]==1).sum()###计算无自主呼吸的麻醉的op_id总数
print("antype_1_count",antype_1_count)
antype_1_nan_count=((respiratory_operating_df["antype"]==1)&(respiratory_operating_df["item_name_y"].isna())).sum()###检测无自主呼吸麻醉条件下缺失的数据量
print("antype_1_nan_count",antype_1_nan_count)
antype_0_count=(respiratory_operating_df["antype"]==0).sum()###计算有自主呼吸的麻醉的op_id总数
print("antype_0_count",antype_0_count)
antype_0_nan_count=((respiratory_operating_df["antype"]==0)&(respiratory_operating_df["item_name_y"].isna())).sum()###检测有自主呼吸麻醉条件下缺失的数据量
print("antype_0_nan_count",antype_0_nan_count)
respiratory_operating_df=respiratory_operating_df[~((respiratory_operating_df["antype"]==1)&(respiratory_operating_df["item_name_y"].isna()))|((respiratory_operating_df["antype"]==0)&(respiratory_operating_df["item_name_y"].notna()))]###提取出在有麻醉分类下无缺失数据的数据
respiratory_operating_df=respiratory_operating_df.copy()
respiratory_operating_df.to_csv(save_folder/"respiratory_operating.csv",index=False)###命名为呼吸总表，并保存该文件
print(f"respiratory_operating.csv已保存,共{len(respiratory_operating_df)}rows")
op_ids_count=len(respiratory_operating_df["op_id"].unique())###提取有麻醉方式和呼吸数据的op_id
print("respiratory_operating.csv having op_ids_count",op_ids_count)
def get_respiratory_groups_label(group):####获取分组标签
    type=group['antype'].iloc[0]
    if  type==0:###当麻醉情况为有自主呼吸时
        return "normal" if (group["value"]>=95).all() else "bad"###如果氧饱值在整场手术中都大于等于95，标签为normal，否则为bad
    elif type==1:###当麻醉情况为无自主呼吸时
        if (group["value"]<95).any():##如果氧饱值在整场手术中都小于95，标签为bad
            return "bad"
        etco2_ok=(group['value_x'].between(35,45)).all()###设置etco2正常的范围
        pplat_ok=(group["value_y"].between(15,20)).all()###设置pplat正常的范围
        if etco2_ok and pplat_ok:###当余下的数据即全麻条件下氧饱大于等于95的op_id中，如果etco2和pplat均正常
            return "normal"###打标签正常
        elif not etco2_ok and pplat_ok:###如果etco2不正常和pplat正常
            return "etco2_attention"###打标签注意etco2
        elif etco2_ok and not pplat_ok:###如果etco2正常和pplat不正常
            return "pplat_attention"###打标签注意pplat
        else:###如果二者均不正常
            return "both_attention"###打标签注意pplat
    else:
        return "unknown"###出现额外情况打上标签unknown
label_series=respiratory_operating_df.groupby("op_id").apply(get_respiratory_groups_label)###按op_id分组后逐一匹配标签
respiratory_operating_df["group_label"]=respiratory_operating_df["op_id"].map(label_series)###将标签的值赋给呼吸总表的group_label列
respiratory_operating_df_add_group_label=respiratory_operating_df.copy()
respiratory_bad_df=respiratory_operating_df_add_group_label[respiratory_operating_df_add_group_label["group_label"]=="bad"].drop("group_label",axis=1)###按照标签拆分文件
respiratory_etco2_attention_df=respiratory_operating_df_add_group_label[respiratory_operating_df_add_group_label["group_label"]=="etco2_attention"].drop("group_label",axis=1)###按照标签拆分文件
respiratory_normal_df=respiratory_operating_df_add_group_label[respiratory_operating_df_add_group_label["group_label"]=="normal"].drop("group_label",axis=1)###按照标签拆分文件
respiratory_pplat_attention_df=respiratory_operating_df_add_group_label[respiratory_operating_df_add_group_label["group_label"]=="pplat_attention"].drop("group_label",axis=1)###按照标签拆分文件
respiratory_both_attention_df=respiratory_operating_df_add_group_label[respiratory_operating_df_add_group_label["group_label"]=="both_attention"].drop("group_label",axis=1)###按照标签拆分文件
respiratory_unkonwn_df=respiratory_operating_df_add_group_label[respiratory_operating_df_add_group_label["group_label"]=="unkown"].drop("group_label",axis=1)###按照标签拆分文件
respiratory_bad_df.to_csv(save_folder/"respiratory_bad.csv",index=False)
print(f"respiratory_bad.csv已保存,共{len(respiratory_bad_df)}rows")
respiratory_etco2_attention_df.to_csv(save_folder/"respiratory_etco2_attention.csv",index=False)
print(f"respiratory_etco2_attention.csv已保存，共{len(respiratory_etco2_attention_df)}rows")
respiratory_normal_df.to_csv(save_folder/"respiratory_normal_df.csv",index=False)
print(f"respiratory_normal_df.csv以保存，共{len(respiratory_normal_df)}rows")
respiratory_pplat_attention_df.to_csv(save_folder/"respiratory_pplat_df.csv",index=False)
print(f"respiratory_pplat_df.csv以保存，共{len(respiratory_pplat_attention_df)}rows")
respiratory_both_attention_df.to_csv(save_folder/"respiratory_normal_df.csv",index=False)
print(f"respiratory_both_attention_df以保存，共{len(respiratory_both_attention_df)}rows")
respiratory_unkonwn_df.to_csv(save_folder/"respiratory_unknow_df.csv",index=False)
print(f"respiratory_unknow_df以保存，共{len(respiratory_unkonwn_df)}rows")
save_folder2=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\groups\respiratory groups")####后续只保留op_id便于下一步操作
respiratory_normal_group=respiratory_normal_df[["op_id","subject_id_x_x"]].drop_duplicates(subset="op_id",keep="last")
respiratory_normal_group.to_csv(save_folder2/"respiratory_normal_group.csv",index=False)
print(f"respiratory_normal_group.csv saving,having{len(respiratory_normal_group)}rows")
respiratory_bad_group=respiratory_bad_df[["op_id","subject_id_x_x"]].drop_duplicates(subset="op_id",keep="last")
respiratory_bad_group.to_csv(save_folder2/"respiratory_bad_group.csv",index=False)
print(f"respiratory_bad_group.csv saving,having{len(respiratory_bad_group)}rows")
respiratory_etco2_attention_group=respiratory_etco2_attention_df[["op_id","subject_id_x_x"]].drop_duplicates(subset="op_id",keep="last")
respiratory_etco2_attention_group.to_csv(save_folder2/"respiratory_etco2_attention_group.csv",index=False)
print(f"respiratory_etco2_attention_group.csv saving,having{len(respiratory_etco2_attention_group)}rows")
respiratory_pplat_attention_group=respiratory_pplat_attention_df[["op_id","subject_id_x_x"]].drop_duplicates(subset="op_id",keep="last")
respiratory_pplat_attention_group.to_csv(save_folder2/"respiratory_pplat_attention_group.csv",index=False)
print(f"respiratory_pplat_attention_group.csv saving,having{len(respiratory_pplat_attention_group)}rows")
respiratory_both_attention_group=respiratory_both_attention_df[["op_id","subject_id_x_x"]].drop_duplicates(subset="op_id",keep="last")
respiratory_both_attention_group.to_csv(save_folder2/"respiratory_both_attention_group.csv",index=False)
print(f"respiratory_both_attention_group.csv saving,having{len(respiratory_both_attention_group)}rows")

