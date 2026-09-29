import pandas as pd
from pathlib import Path
from tqdm import tqdm
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")###建立读取文件的路径
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\cycle_operating")###建立存储文件的路径
vitals_operating_path=base_dir/"vitals_operating.csv"###读取术中监测数据文件路径
vitals_operating_df=pd.read_csv(vitals_operating_path)###读取术中检测数据文件
vitals_operating_df["op_id"]=vitals_operating_df["op_id"].astype(int)###将术中监测数据文件的op_id格式统一化
cycle_vitals_operating_mbp_df=vitals_operating_df[vitals_operating_df["item_name"].isin(["nibp_mbp","art_mbp"])]###提取术中的平均动脉压数据
cycle_mbp_operating_concat_df=cycle_vitals_operating_mbp_df###重命名，方便后续辨别
cycle_mbp_operating_df=cycle_mbp_operating_concat_df.sort_values("item_name",key=lambda x:x.map({"nibp_mbp":0,"art_mbp":1}),ascending=False).drop_duplicates(subset=["op_id","chart_time"],keep="first")###排序，将有创动脉压排在无创动脉压之前，若同一手术在同一时间下二者兼有，保留有创动脉压
print("cycle_mbp_operating_df已生成")
cycle_vitals_operating_hr_df=vitals_operating_df[vitals_operating_df["item_name"]=="hr"]###提取术中和心率有关的文件
cycle_hr_operating_concat_df=cycle_vitals_operating_hr_df###重命名，方便后续辨别
cycle_hr_operating_df=cycle_hr_operating_concat_df.drop_duplicates(subset=["op_id","chart_time"],keep="first")###对数据进行去重
print("cycle_hr_operating_df已生成")
cycle_operating_df=cycle_mbp_operating_df.merge(cycle_hr_operating_df,on=["op_id","chart_time"],how="left")###将心率数据表和平均动脉压数据表进行拼接为术中循环数据总表，以便后续进行筛选
cycle_operating_df.to_csv(save_folder/"cycle_operating.csv",index=False)
print(f"cycle_operating.csv已保存,共{len(cycle_operating_df)}rows")
def get_cycle_groups_label(x):###定义一个函数用于在循环这样子目录下进行分组
    mbp_bad_down=(x["value_x"]<60).any()
    mbp_bad_up=(x["value_x"]>110).any()###筛选条件一：在一场手术中，平均动脉压是否有至少一个记录不在正常范围内
    if mbp_bad_down:
        if mbp_bad_up:
            return "mbp_bad_mix"
        else:
            return "mbp_bad_down"###如果不在，打上标签平均动脉压差组
    if mbp_bad_up:
        return "mbp_bad_up"
    hr_bad=((x["value_y"]<60)|(x["value_y"]>110)).any()###将平均动脉压差组筛选完成后，对余下数据行使筛选条件二：在一场手术中，心率是否有至少一个记录不在正常范围内
    return"hr_attention" if hr_bad else "normal"###如果mbp在正常范围内，hr不在正常范围内，打上标签注意心率，如果mbp、hr在正常范围内打上标签正常
tqdm.pandas(desc="dealing  cycle groups")###加载进度条
group_labels=cycle_operating_df.groupby("op_id").progress_apply(get_cycle_groups_label).rename("cycle_groups_label")###将术中循环数据总表按照op_id分组后，并重命名cycle_groups_label列用于存储分组标签
cycle_operating_df_with_labels=cycle_operating_df.merge(group_labels,on="op_id")###将标签列赋予循环总表
###按照标签拆分文件
mbp_bad_down_df=cycle_operating_df_with_labels[cycle_operating_df_with_labels["cycle_groups_label"]=="mbp_bad_down"].drop("cycle_groups_label",axis=1)
mbp_bad_mix_df=cycle_operating_df_with_labels[cycle_operating_df_with_labels["cycle_groups_label"]=="mbp_bad_mix"].drop("cycle_groups_label",axis=1)
mbp_bad_up_df=cycle_operating_df_with_labels[cycle_operating_df_with_labels["cycle_groups_label"]=="mbp_bad_up"].drop("cycle_groups_label",axis=1)#
mbp_normal_hr_attention_df=cycle_operating_df_with_labels[cycle_operating_df_with_labels["cycle_groups_label"]=="hr_attention"].drop("cycle_groups_label",axis=1)###按照标签拆分文件
mbp_normal_df=cycle_operating_df_with_labels[cycle_operating_df_with_labels["cycle_groups_label"]=="normal"].drop("cycle_groups_label",axis=1)###按照标签拆分文件
mbp_bad_down_df.to_csv(save_folder/"mbp_bad_down.csv",index=False)
print(f"mbp_bad_down.csv已保存,共{len(mbp_bad_down_df)}rows")
mbp_bad_up_df.to_csv(save_folder/"mbp_bad_up.csv",index=False)
print(f"mbp_bad_up.csv已保存,共{len(mbp_bad_up_df)}rows")
mbp_normal_hr_attention_df.to_csv(save_folder/"mbp_normal_hr_attention.csv",index=False)
print(f"mbp_normal_hr_attention.csv已保存，共{len(mbp_normal_hr_attention_df)}rows")
mbp_bad_mix_df.to_csv(save_folder/"mbp_bad_mix.csv",index=False)
print(f"mbp_bad_mix.csv以保存，共{len(mbp_normal_df)}rows")
mbp_normal_df.to_csv(save_folder/"mbp_normal.csv",index=False)
print(f"mbp_normal.csv以保存，共{len(mbp_normal_df)}rows")
medications_operating_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\medications_operating.csv")###建立药物文件读取路径
medications_operating_df=pd.read_csv(medications_operating_path)###读取药物文件
medications_operating_df["op_id"]=medications_operating_df["op_id"].astype(int)###将术中监测数据文件的op_id格式统一化
cycle_vitals_operating_deal_df=vitals_operating_df[vitals_operating_df["item_name"].isin(["nepi","dopai","dobui","ntgi","epii","eph","phe","epi","vaso"])]###筛选出术中监测表格使用升压或者降压药物的记录,命名为术中处理表
cycle_medications_operating_deal_df=medications_operating_df[medications_operating_df["drug_name"].isin(["epinephrine","norepinephrine","phenylephrine","vasopressin","nicardipine","labetalol","dopamine","milrinone","nimodipine","s-amlodipine","verapamil","diltiazem","amlodipine","nebivolol","telmisartan","losartan potassium","dobutamine","nitroglycerin","carvedilol","amiodarone","irbesartan","naftopidil","isosorbide dinitrate","valsartan","bisoprolol","flecainide","digoxin","midodrine","cilnidipine","candesartan cilexitil","ephedrine","atropine","propranolol","esmolol","ramipril","isoproterenol","adenosine","nifedipine","perindopril arginine","metoprolol"])][["op_id","subject_id","chart_time","drug_name","route","anstart_time","anend_time"]]###筛选出术中监测表格使用升压或者降压药物的记录
def get_cycle_vitals_deal_label(x):###定义一个函数对术中处理表中使用药物的op_id进行分组
    down_bp=((x["item_name"]=="ntgi")).all()###设置条件一:如果该op_id只使用过降压药
    if down_bp:
        return "down_bp"###打上降血压标签
    up_bp=((x["item_name"].isin(["dopai","dobui","nepi","epii","eph","phe","epi","vaso"]))).all()###设置条件二:如果该op_id只使用过升压药
    return "up_bp" if up_bp else "mix_bp"###打上升压药物标签,余下药物混合使用的op_id打上混合处理血压标签
vitals_deal_labels=cycle_vitals_operating_deal_df.groupby("op_id").apply(get_cycle_vitals_deal_label).rename("cycle_vitals_deal_label")###将术中处理表按照op_id分组后，并重命名cycle_vitals_deal_label列用于存储分组标签
cycle_vitals_operating_deal_df_with_labels=cycle_vitals_operating_deal_df.merge(vitals_deal_labels,on="op_id")###将标签赋予术中处理表
down_bp_df=cycle_vitals_operating_deal_df_with_labels[cycle_vitals_operating_deal_df_with_labels["cycle_vitals_deal_label"]=="down_bp"].drop("cycle_vitals_deal_label",axis=1)###按照标签拆分文件
up_bp_df=cycle_vitals_operating_deal_df_with_labels[cycle_vitals_operating_deal_df_with_labels["cycle_vitals_deal_label"]=="up_bp"].drop("cycle_vitals_deal_label",axis=1)###按照标签拆分文件
mix_bp_df=cycle_vitals_operating_deal_df_with_labels[cycle_vitals_operating_deal_df_with_labels["cycle_vitals_deal_label"]=="mix_bp"].drop("cycle_vitals_deal_label",axis=1)###按照标签拆分文件
down_bp_df.to_csv(save_folder/"vitals_operating_deal_down_bp.csv",index=False)
print(f"vitals_operating_down_bp.csv已保存，having{len(down_bp_df)}rows")
up_bp_df.to_csv(save_folder/"vitals_operating_deal_up_bp.csv",index=False)
print(f"vitals_operating_up_bp.csv已保存，having{len(up_bp_df)}rows")
mix_bp_df.to_csv(save_folder/"vitals_operating_deal_mix_bp.csv",index=False)
print(f"vitals_operating_mix_bp.csv已保存，having{len(mix_bp_df)}rows")
def get_cycle_medications_deal_label(x):###定义一个函数对术中药物表格中使用药物的op_id进行分组
    down_bp=((x["drug_name"].isin(["nicardipine","labetalol","milrinone","nimodipine","s-amlodipine","verapamil","diltiazem","amlodipine","nebivolol","telmisartan","losartan potassium","nitroglycerin","carvedilol","irbesartan","naftopidil","isosorbide dinitrate","valsartan","bisoprolol","cilnidipine","candesartan cilexitil","propranolol","esmolol","ramipril","nifedipine","perindopril arginine","metoprolol"]))).all()###设置条件一:如果该op_id只使用过降压药
    if down_bp:
        return "down_bp"###打上降血压标签
    heart=((x["drug_name"].isin(["amiodarone","flecainide",	"digoxin","atropine","adenosine"]))).all()###设置条件二:如果该op_id只使用过心律失常药
    if heart:
        return "heart"###打上心脏标签
    up_bp=((x["drug_name"].isin(["epinephrine",	"norepinephrine","phenylephrine","vasopressin","dopamine","dobutamine","midodrine","ephedrine","isoproterenol"]))).all()###设置条件三:如果该op_id只使用过升压药物
    return "up_bp" if up_bp else "mix_medications"###打上升压标签,余下药物混合使用的op_id打上混合药物标签
medications_deal_labels=cycle_medications_operating_deal_df.groupby("op_id").apply(get_cycle_medications_deal_label).rename("cycle_medications_deal_label")###将术中药物表按照op_id分组后，并重命名cycle_medication_deal_label列用于存储分组标签
cycle_medications_operating_deal_df_with_labels=cycle_medications_operating_deal_df.merge(medications_deal_labels,on="op_id")###将标签赋予术中药物表
medications_down_bp_df=cycle_medications_operating_deal_df_with_labels[cycle_medications_operating_deal_df_with_labels["cycle_medications_deal_label"]=="down_bp"].drop("cycle_medications_deal_label",axis=1)###按照标签拆分文件
medications_up_bp_df=cycle_medications_operating_deal_df_with_labels[cycle_medications_operating_deal_df_with_labels["cycle_medications_deal_label"]=="up_bp"].drop("cycle_medications_deal_label",axis=1)###按照标签拆分文件
medications_heart_df=cycle_medications_operating_deal_df_with_labels[cycle_medications_operating_deal_df_with_labels["cycle_medications_deal_label"]=="heart"].drop("cycle_medications_deal_label",axis=1)###按照标签拆分文件
medications_mix_medications_df=cycle_medications_operating_deal_df_with_labels[cycle_medications_operating_deal_df_with_labels["cycle_medications_deal_label"]=="mix medications"].drop("cycle_medications_deal_label",axis=1)###按照标签拆分文件
medications_down_bp_df.to_csv(save_folder/"medications_operating_deal_down_bp.csv",index=False)
print(f"medications_operating_down_bp.csv已保存，having{len(medications_down_bp_df)}rows")
medications_up_bp_df.to_csv(save_folder/"medications_operating_deal_up_bp.csv",index=False)
print(f"medications_operating_up_bp.csv已保存，having{len(medications_up_bp_df)}rows")
medications_mix_medications_df.to_csv(save_folder/"medications_operating_deal_mix_medications.csv",index=False)
print(f"medications_operating_mix_medications.csv已保存，having{len(medications_mix_medications_df)}rows")
medications_heart_df.to_csv(save_folder/"medications_operating_deal_heart.csv",index=False)
print(f"medications_operating_heart_medications.csv已保存，having{len(medications_heart_df)}rows")
save_folder2=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\groups\cycle groups")
down_bp_df1=down_bp_df[["op_id","subject_id"]]###将术中检测表中有降压药物处理的op_id和subject_id提取出来
down_bp_df2=medications_down_bp_df[["op_id","subject_id"]]###将术中药物表中有降压药物处理的op_id和subject_id提取出来
cycle_down_bp_repetition=pd.concat([down_bp_df1,down_bp_df2],ignore_index=True)###将术中检测表中有降压药物处理的op_id和术中药物表格中使用降压药物的op_id拼接为一个表格
cycle_down_bp_unclean=cycle_down_bp_repetition.drop_duplicates(subset="op_id",keep="first")###去重处理`###去重处理`
up_bp_df1=up_bp_df[["op_id","subject_id"]]###将术中检测表中有升压药物处理的op_id和subject_id提取出来
up_bp_df2=medications_up_bp_df[["op_id","subject_id"]]###将术中药物表中有升压药物处理的op_id和subject_id提取出来
cycle_up_bp_repetition=pd.concat([up_bp_df1,up_bp_df2],ignore_index=True)##将术中检测表中有升压药物处理的op_id和术中药物表格中使用升压药物的op_id拼接为一个表格
cycle_up_bp_unclean=cycle_up_bp_repetition.drop_duplicates(subset="op_id",keep="first")###去重处理`
medications_heart_repetition_df=medications_heart_df[["op_id","subject_id"]].drop_duplicates(subset="op_id",keep="first")###将术中药物表中有心律失常处理的op_id提取出来并进行去重处理
cycle_heart_unclean=medications_heart_repetition_df[["op_id","subject_id"]]###将术中药物表中有心律失常处理的op_id,subject_id列提取出来生成一个新的表格
up_down_heart_mix_concat_ids=pd.concat([cycle_up_bp_unclean["op_id"],cycle_down_bp_unclean["op_id"],cycle_heart_unclean["op_id"],mix_bp_df["op_id"]],ignore_index=True)###将所有表格的op_id拼接在一起
up_down_heart_mix_ids=up_down_heart_mix_concat_ids[up_down_heart_mix_concat_ids.duplicated(keep=False)].unique()###将出现大于等于2次的op_id提取出来，生成一个新表
cycle_up_bp=cycle_up_bp_unclean[~cycle_up_bp_unclean["op_id"].isin(up_down_heart_mix_ids)]###将升血压表格进行过滤，将和使用心率失常药物重叠的op_id过滤
cycle_down_bp=cycle_down_bp_unclean[~cycle_down_bp_unclean["op_id"].isin(up_down_heart_mix_ids)]###将降血压表格进行过滤，将和使用心率失常药物重叠的op_id过滤
cycle_heart=cycle_heart_unclean[~cycle_heart_unclean["op_id"].isin(up_down_heart_mix_ids)]###将处理心律失常的表格进行过滤，将和使用心率失常药物重叠的op_id过滤
cycle_down_bp.to_csv(save_folder2/"cycle_down_bp.csv",index=False)
print(f"cycle_down_bp.csv saving,having{len(cycle_down_bp)}rows")
cycle_up_bp.to_csv(save_folder2/"cycle_up_bp.csv",index=False)
print(f"cycle_up_bp.csv saving,having{len(cycle_up_bp)}rows")
cycle_heart.to_csv(save_folder2/"cycle_heart.csv",index=False)
print(f"cycle_heart.csv saving,having{len(cycle_heart)}rows")
mix_rows=[]###建立一个空集存储使用了混合类型药物的op_id(混合药物：1.升压药和心律失常药物，2.降压药物和心率失常药物
for df in[cycle_heart_unclean,cycle_down_bp_unclean,cycle_up_bp_unclean]:
    mix_rows.append(df[df["op_id"].isin(up_down_heart_mix_ids)])###筛选出使用混合药物的op_id
mix_rows_df=pd.concat(mix_rows,ignore_index=True)###将这些op_id合并成一个表
cycle_mix_bp_repetition=pd.concat([mix_rows_df,mix_bp_df],ignore_index=True)###将术中使用升压药物和降压药物、升压药和心律失常药物、降压药物和心率失常药物的op_id合成一个表格
cycle_mix_bp=cycle_mix_bp_repetition[["op_id","subject_id"]].drop_duplicates(subset="op_id",keep="first")###去重
cycle_mix_bp.to_csv(save_folder2/"cycle_mix_bp.csv",index=False)
print(f"cycle_mix_bp.csv saving,having{len(cycle_mix_bp)}rows")
mbp_bad_up=mbp_bad_up_df[["op_id","subject_id_x"]].drop_duplicates(subset="op_id",keep="first")###将op_id提取出来保存
mbp_bad_up.to_csv(save_folder2/"mbp_bad_up.csv",index=False)
print(f"mbp_bad_up.csv saving,having{len(mbp_bad_up_df)}rows")
mbp_bad_down=mbp_bad_down_df[["op_id","subject_id_x"]].drop_duplicates(subset="op_id",keep="first")###将op_id提取出来保存
mbp_bad_down.to_csv(save_folder2/"mbp_bad_down.csv",index=False)
print(f"mbp_bad_down.csv saving,having{len(mbp_bad_down_df)}rows")
mbp_bad_mix=mbp_bad_mix_df[["op_id","subject_id_x"]].drop_duplicates(subset="op_id",keep="first")###将op_id提取出来保存
mbp_bad_mix.to_csv(save_folder2/"mbp_bad_mix.csv",index=False)
print(f"mbp_bad_mix.csv saving,having{len(mbp_bad_mix_df)}rows")
mbp_normal_hr_attention=mbp_normal_hr_attention_df[["op_id","subject_id_x"]].drop_duplicates(subset="op_id",keep="first")###将op_id提取出来保存
mbp_normal_hr_attention.to_csv(save_folder2/"mbp_normal_hr_attention.csv",index=False)
print(f"mbp_normal_hr_attention_verify.csv saving,having{len(mbp_normal_hr_attention)}rows")
mbp_normal=mbp_normal_df[["op_id","subject_id_x"]].drop_duplicates(subset="op_id",keep="first")###将op_id提取出来保
mbp_normal.to_csv(save_folder2/"mbp_normal.csv",index=False)
print(f'mbp_normal.csv saving,having{len(mbp_normal)}rows')
total_df=pd.concat([mbp_normal,mbp_bad_down,mbp_bad_up,mbp_normal_hr_attention],ignore_index=True)###将去重后的所有表（以监测指标结果为分类的表格）的op_id合并为一个表格
print(f'total_df.csv saving,having{len(total_df)}rows')
deal_df=pd.concat([cycle_up_bp,cycle_down_bp,cycle_mix_bp,cycle_heart],ignore_index=True)###将去重后的所有表（以处理循环结果为分类的表格）的op_id合并为一个表格
deal_df.to_csv(save_folder2/"deal_df.csv",index=False)
print(f"deal_df.csv saving,having{len(deal_df)}rows")
judge_dfs={"mbp_normal":mbp_normal,"mbp_bad_up":mbp_bad_up,"mbp_bad_mix":mbp_bad_mix,"mbp_bad_down":mbp_bad_down,"mbp_normal_hr_attention":mbp_normal_hr_attention}###将去重后的所有表以键值对形式放入字典
no_deal_df=total_df[~total_df["op_id"].isin(deal_df["op_id"])]###将检测结果的表合并在处理总表里进行筛选，筛选出在循环上为经处理的op_id
for df_name,df in judge_dfs.items():###判断在不同的检测结果组有多少op_ids是没有进行处理的
    new_no_deal_df=df[df["op_id"].isin(no_deal_df["op_id"])]
    if len(new_no_deal_df)>0:
          print(f"new_no_deal_df having{len(new_no_deal_df)} rows in {df_name}")
    else:
           print(f"new_no_deal_df not having rows in {df_name}")
print(f"no_deal_df having{len(no_deal_df)}rows")
no_deal_df=no_deal_df.drop_duplicates(subset="op_id",keep="first")###去重
no_deal_df.to_csv(save_folder2/"no_deal.csv",index=False)###保存
print(f"no_deal_df.csv saving,having{len(no_deal_df)}rows")
missing_in_total=set(deal_df["op_id"])-set(total_df["op_id"])###检查处理总表之间和检测总表之间所差的op_id
print(f"deal_df having {len(missing_in_total)} rows  not in total_df")
for df_name,df in judge_dfs.items():###检查按照检查结果分出来的表格每个表的op_id有没有都在处理表里
    new_deal_df=df[df["op_id"].isin(deal_df["op_id"])]
    if len(new_deal_df)>0:
        print(f"new_deal_df having {len(new_deal_df)} rows in {df_name}")
    else:
        print(f"new_deal df not having rows in {df_name}")













