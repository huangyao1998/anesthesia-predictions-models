import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
base_dir=Path(__file__).resolve().parents[2]###建立读取文件的路径
mbp_group_save_folder=base_dir/"temp_data/temp_divide_group/temp_mbp_groups"
mbp_group_save_folder.mkdir(parents=True,exist_ok=True)###建立存储文件的路径
mbp_during_anesthesia_smooth_path=base_dir/"temp_data/temp_clean_data/05_mbp_during_anesthesia_smooth.csv"###读取术中监测数据文件路径
mbp_during_anesthesia_smooth_df=pd.read_csv(mbp_during_anesthesia_smooth_path)###读取术中检测数据文件                                                              ,ascending=False).drop_duplicates(subset=["op_id","chart_time"],keep="first")
op_id=mbp_during_anesthesia_smooth_df['op_id'].unique()
print("op_id rows number：")
print(len(op_id))###排序，将有创动脉压排在无创动脉压之前，若同一手术在同一时间下二者兼有，保留有创动脉压
print(f"平均动脉压最小值：{mbp_during_anesthesia_smooth_df["value_smooth"].min()}")
print(f"平均动脉压最大值：{mbp_during_anesthesia_smooth_df["value_smooth"].max()}")
def get_mbp_groups_label(x):###定义一个函数用于在循环这样子目录下进行分组
    mbp_bad_down=(x<60).any()
    mbp_bad_up=(x>110).any()###筛选条件一：在一场手术中，平均动脉压是否有至少一个记录不在正常范围内
    if mbp_bad_down:
        if mbp_bad_up:
            return "mbp_bad_mix"
        else:
            return "mbp_bad_down"###如果不在，打上标签平均动脉压差组
    if mbp_bad_up:
        return "mbp_bad_up"
    else:
        return "normal"
mbp_during_anesthesia_smooth_df["mbp_groups_label"]=mbp_during_anesthesia_smooth_df.groupby("op_id")["value_smooth"].transform(get_mbp_groups_label)###将术中循环数据总表按照op_id分组后，并重命名cycle_groups_label列用于存储分组标签###将标签列赋予循环总表
###按照标签拆分文件
mbp_bad_down_df=mbp_during_anesthesia_smooth_df[mbp_during_anesthesia_smooth_df["mbp_groups_label"]=="mbp_bad_down"].drop("mbp_groups_label",axis=1)
mbp_bad_mix_df=mbp_during_anesthesia_smooth_df[mbp_during_anesthesia_smooth_df["mbp_groups_label"]=="mbp_bad_mix"].drop("mbp_groups_label",axis=1)
mbp_bad_up_df=mbp_during_anesthesia_smooth_df[mbp_during_anesthesia_smooth_df["mbp_groups_label"]=="mbp_bad_up"].drop("mbp_groups_label",axis=1)#
mbp_normal_df=mbp_during_anesthesia_smooth_df[mbp_during_anesthesia_smooth_df["mbp_groups_label"]=="normal"].drop("mbp_groups_label",axis=1)###按照标签拆分文件
mbp_bad_down_df=mbp_bad_down_df[['op_id']].drop_duplicates(subset=["op_id"],keep="first")
mbp_bad_down_df.to_csv(mbp_group_save_folder/"01_mbp_bad_down.csv",index=False)
print(f"01_mbp_bad_down.csv已保存,共{len(mbp_bad_down_df)}rows")
mbp_bad_up_df=mbp_bad_up_df[["op_id"]].drop_duplicates(subset=["op_id"],keep="first")
mbp_bad_up_df.to_csv(mbp_group_save_folder/"01_mbp_bad_up.csv",index=False)
print(f"01_mbp_bad_up.csv已保存,共{len(mbp_bad_up_df)}rows")
mbp_bad_mix_df=mbp_bad_mix_df[["op_id"]].drop_duplicates(subset=["op_id"],keep="first")
mbp_bad_mix_df.to_csv(mbp_group_save_folder/"01_mbp_bad_mix.csv",index=False)
print(f"01_mbp_bad_mix.csv以保存，共{len(mbp_bad_mix_df)}rows")
mbp_normal_df=mbp_normal_df[["op_id"]].drop_duplicates(subset=["op_id"],keep="first")
mbp_normal_df.to_csv(mbp_group_save_folder/"01_mbp_normal.csv",index=False)
print(f"01_mbp_normal.csv以保存，共{len(mbp_normal_df)}rows")
mbp_total_op_id_number=len(mbp_bad_down_df)+len(mbp_bad_up_df)+len(mbp_bad_mix_df)+len(mbp_normal_df)
if mbp_total_op_id_number==len(op_id):
    print("数据量匹配")
else:
    print("数据量不匹配")
vitals_operating_path = base_dir / "temp_data/temp_clean_data/04_vitals_during_anesthesia_time_dup_clean.csv"  ###读取术中监测数据文件路径
vitals_operating_df = pd.read_csv(vitals_operating_path)
vitals_operating_df=vitals_operating_df[vitals_operating_df["op_id"].isin(op_id)]###排序，
###排序，将有
###将术中监测数据文件的op_id格式统一化
medications_operating_path=base_dir/"temp_data"/"temp_clean_data"/"04_medications_during_anesthesia_time_dup_clean.csv"
medications_operating_df=pd.read_csv(medications_operating_path)###读取药物文件
medications_operating_df["op_id"]=medications_operating_df["op_id"].astype(int)###将术中监测数据文件的op_id格式统一化
medications_operating_df=medications_operating_df[medications_operating_df["op_id"].isin(op_id)]
medications_operating_df=medications_operating_df[["op_id","subject_id","drug_name","chart_time"]].copy()
###筛选出术中监测表格使用升压或者降压药物的记录
vitals_operating_df=vitals_operating_df.rename(columns={"item_name":"deal_name"})
medications_operating_df=medications_operating_df.rename(columns={"drug_name":"deal_name"})
deal_df=pd.concat([vitals_operating_df,medications_operating_df],ignore_index=True)
deal_to_down=["ntgi","nicardipine","labetalol","milrinone","nimodipine","s-amlodipine","verapamil","diltiazem","amlodipine","nebivolol",
                          "telmisartan","losartan potassium","nitroglycerin","carvedilol","irbesartan","naftopidil","isosorbide dinitrate","valsartan",
                          "bisoprolol","cilnidipine","candesartan cilexitil","propranolol","esmolol","ramipril","nifedipine","perindopril arginine","metoprolol"]
deal_to_up=["dopai","dobui","nepi","epii","eph","phe","epi","vaso","epinephrine","norepinephrine","phenylephrine",
                   "vasopressin","dopamine","dobutamine","midodrine","ephedrine","isoproterenol"]
def get_vitals_deal_label(x):###定义一个函数对术中处理表中使用药物的op_id进行分组
    down_bp=((x.isin(deal_to_down))).any()
    up_bp=((x.isin(deal_to_up))).any()###设置条件一:如果该op_id只使用过降压药
    if down_bp and up_bp:
        return "mix_bp"
    elif up_bp and not down_bp:
        return "up_bp"
    elif down_bp and not up_bp:
        return "down_bp"
    else:
        return "normal_bp"###打上升压药物标签,余下药物混合使用的op_id打上混合处理血压标签
deal_df["vitals_deal_label"]=deal_df.groupby("op_id")["deal_name"].transform(get_vitals_deal_label)###将术中处理表按照op_id分组后，并重命名cycle_vitals_deal_label列用于存储分组标签
down_bp_df=deal_df[deal_df["vitals_deal_label"]=="down_bp"].drop("vitals_deal_label",axis=1)###按照标签拆分文件
up_bp_df=deal_df[deal_df["vitals_deal_label"]=="up_bp"].drop("vitals_deal_label",axis=1)###按照标签拆分文件
mix_bp_df=deal_df[deal_df["vitals_deal_label"]=="mix_bp"].drop("vitals_deal_label",axis=1)###按照标签拆分文件
normal_bp_df=deal_df[deal_df["vitals_deal_label"]=="normal_bp"].drop("vitals_deal_label",axis=1)
down_bp_df=down_bp_df.drop_duplicates(subset="op_id")###去重处理`###去重处理`
down_bp_df.to_csv(mbp_group_save_folder/f"02_deal_to_down_bp.csv",index=False)
print(f"02_deal_to_down_bp.csv以保存，共{len(down_bp_df)}rows")
up_bp_df=up_bp_df.drop_duplicates(subset="op_id")
up_bp_df.to_csv(mbp_group_save_folder/f"02_deal_to_up_bp.csv",index=False)
print(f"02_deal_to_up_bp以保存，共{len(up_bp_df)}rows")
mix_bp_df=mix_bp_df.drop_duplicates(subset="op_id")
mix_bp_df.to_csv(mbp_group_save_folder/f"02_deal_to_mix_bp.csv",index=False)
print(f"02_deal_to_mix_bp以保存，共{len(mix_bp_df)}rows")
normal_bp_df=normal_bp_df.drop_duplicates(subset="op_id")
normal_bp_df.to_csv(mbp_group_save_folder/f"02_deal_to_normal_bp.csv",index=False)
print(f"02_deal_to_normal_bp以保存，共{len(normal_bp_df)}rows")
medications_op_id_number=len(down_bp_df)+len(up_bp_df)+len(mix_bp_df)+len(normal_bp_df)
if medications_op_id_number==len(op_id):
    print("数据量匹配")
else:
    print("数据量不匹配")
results=[]
def calculation_ratio(mbp_df,deal_df,mbp_name,deal_name):
    n_mbp=len(mbp_df["op_id"])
    n_hit=mbp_df["op_id"].isin(deal_df["op_id"]).sum()
    ratio=n_hit/n_mbp
    results.append({"pair":f"{deal_name}/{mbp_name}","count":n_hit,"ratio":round(ratio,4),})
down_bp_path=base_dir/"temp_data/temp_divide_group/temp_mbp_groups/02_deal_to_down_bp.csv"
down_bp_df=pd.read_csv(down_bp_path)
down_name="deal_to_down"
mix_bp_path=base_dir/"temp_data/temp_divide_group/temp_mbp_groups/02_deal_to_mix_bp.csv"
mix_bp_df=pd.read_csv(mix_bp_path)
mix_name="deal_to_mix"
up_bp_path=base_dir/"temp_data/temp_divide_group/temp_mbp_groups/02_deal_to_up_bp.csv"
up_bp_df=pd.read_csv(up_bp_path)
up_name="deal_to_up"
normal_bp_path=base_dir/"temp_data/temp_divide_group/temp_mbp_groups/02_deal_to_normal_bp.csv"
normal_bp_df=pd.read_csv(normal_bp_path)
normal_name="no_deal"
for file_path in base_dir.glob("temp_data/temp_divide_group/temp_mbp_groups/01*.csv"):
        mbp_df=pd.read_csv(file_path)
        mbp_name=file_path.stem.replace("01_mbp_","")
        down_bp_ratio=calculation_ratio(mbp_df=mbp_df,deal_df=down_bp_df,mbp_name=mbp_name,deal_name=down_name)
        mix_bp_ratio=calculation_ratio(mbp_df=mbp_df,deal_df=mix_bp_df,mbp_name=mbp_name,deal_name=mix_name)
        up_bp_ratio=calculation_ratio(mbp_df=mbp_df,deal_df=up_bp_df,mbp_name=mbp_name,deal_name=up_name)
        normal_bp_ratio = calculation_ratio(mbp_df=mbp_df, deal_df=normal_bp_df, mbp_name=mbp_name, deal_name=normal_name)
results=pd.DataFrame(results)
results=results.sort_values(by="pair",key=lambda x:x.str.split("/").str[1])
results_save_folder=base_dir/"results"
results_save_folder.mkdir(parents=True, exist_ok=True)
results.to_csv(results_save_folder/"mbp_ratio.csv",index=False)
print("文件已保存·")
mbp_ratio_path=base_dir/"results/mbp_ratio.csv"
mbp_ratio=pd.read_csv(mbp_ratio_path)
mbp_ratio[["state","action"]]=mbp_ratio["pair"].str.split("/",expand=True)
df_count=mbp_ratio.pivot(index="action",columns="state",values="count")
df_ratio=mbp_ratio.pivot(index="action",columns="state",values="ratio")
plt.rcParams['font.sans-serif']=['SimHei']
plt.rcParams['axes.unicode_minus']=False
colors=["#F08080","#87CEFA","#90EE90","#FFD700"]
fig, ax = plt.subplots(figsize=(10,6))
df_ratio.plot(kind="bar",stacked=True,ax=ax,color=colors,edgecolor="white",ylim=(0,1))
ax.set_title("真实血压中处理构成占比",fontsize=16)
ax.set_xlabel('mbp_groups（血压分组）',fontsize=12)
ax.set_ylabel("ratio（比例）",fontsize=12)
plt.legend(title="state（构成）",bbox_to_anchor=(1.05,1),loc="upper left")
plt.xticks(rotation=0)
for i,container in enumerate(ax.containers):
    state_name=df_count.columns[i]
    ratio_labels=[f"{r:.2%}" if pd.notna(r) else "" for r in df_ratio[state_name]]
    ax.bar_label(container,labels=ratio_labels,label_type="center",fontsize=10,color="black")
plt.tight_layout()
plt.savefig(results_save_folder/"mbp_ratio.png")
print("图片已保存")

















