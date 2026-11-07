import pandas as pd
from pathlib import Path
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['SimHei']
plt.rcParams['axes.unicode_minus']=False
operate_dangerous_factory_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\operate_dangerous_factory.csv")
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\clean")
operate_dangerous_factory_df=pd.read_csv(operate_dangerous_factory_path)
operate_dangerous_factory_dropna_df=operate_dangerous_factory_df.dropna(subset=["age","sex","weight","height"])
drop_na_row=len(operate_dangerous_factory_df)-len(operate_dangerous_factory_dropna_df)
print("数值空行清洗情况：")
print(f"原始手术数据行数：{len(operate_dangerous_factory_df)}")
print(f"删除空值行数：{drop_na_row}")
precent_drop_na_row=(drop_na_row/len(operate_dangerous_factory_df))*100
print(f"空值行占总表的百分比：{precent_drop_na_row:.2f}%")
operate_dangerous_factory_dropna_df=operate_dangerous_factory_dropna_df.copy()
operate_dangerous_factory_dropna_df["flag"]="正常"
operate_dangerous_factory_dropna_df["BMI"]=operate_dangerous_factory_dropna_df["weight"]/((operate_dangerous_factory_dropna_df["height"]/100)**2)
con_height=(operate_dangerous_factory_dropna_df["height"]<100)|(operate_dangerous_factory_dropna_df["height"]>230)
con_weight=(operate_dangerous_factory_dropna_df["weight"]<20)|(operate_dangerous_factory_dropna_df["weight"]>250)
con_logic=(operate_dangerous_factory_dropna_df["height"]<operate_dangerous_factory_dropna_df["weight"]/2)
mask_step1=con_height|con_weight|con_logic
operate_dangerous_factory_dropna_df.loc[mask_step1,"flag"]="硬性规则异常"
con_bmi=(operate_dangerous_factory_dropna_df["BMI"]<10)|(operate_dangerous_factory_dropna_df["BMI"]>55)
mask_step2=con_bmi &(~mask_step1)
operate_dangerous_factory_dropna_df.loc[mask_step2,"flag"]="BMI极端异常"
operate_dangerous_factory_dropna_df["age_group"]=pd.cut(operate_dangerous_factory_dropna_df["age"],bins=range(15,95,5),right=False)
for _, group in operate_dangerous_factory_dropna_df.groupby(["age_group","sex"]):
    if len(group) <100:
        continue
    h_low=group["height"].quantile(0.01)
    h_high=group["height"].quantile(0.99)
    w_low=group["weight"].quantile(0.01)
    w_high=group["weight"].quantile(0.99)
    mask=(group["height"]<h_low)|(group["weight"]<w_low)|(group["height"]>h_high)|(group["weight"]>w_high)
    id=group[mask].index
    operate_dangerous_factory_dropna_df.loc[id,"flag"]=operate_dangerous_factory_dropna_df.loc[id,"flag"].apply(lambda x:"极端值" if x=="正常" else x)
operate_dangerous_factory_dropna_df.drop("age_group",axis=1,inplace=True)
operate_dangerous_factory_dropna_normal_df=operate_dangerous_factory_dropna_df[operate_dangerous_factory_dropna_df["flag"]=="正常"].drop("flag",axis=1)
normal_op_ids=set(operate_dangerous_factory_dropna_normal_df["op_id"])
operate_dangerous_factory_abnormal_df=operate_dangerous_factory_df[~operate_dangerous_factory_df["op_id"].isin(normal_op_ids)]
operate_dangerous_factory_abnormal_df.to_csv(save_folder/"operate_dangerous_factory_abnormal.csv",index=False)
operate_dangerous_factory_dropna_normal_df.to_csv(save_folder/"operate_dangerous_factory_dropna_normal.csv",index=False)
print(len(operate_dangerous_factory_dropna_df["flag"]=="BMI极端异常"))
print("文件已保存")
print(f"清洗后保留:{len(operate_dangerous_factory_dropna_normal_df)}条,({len(operate_dangerous_factory_dropna_normal_df)/len(operate_dangerous_factory_df)*100:.2f}%)")
print(f"总异常剔除：{len(operate_dangerous_factory_abnormal_df)}条，（含空值{drop_na_row}条）")
print(f"异常分类（不含空值）：")
print(operate_dangerous_factory_dropna_df[operate_dangerous_factory_dropna_df["flag"]!="正常"]["flag"].value_counts())
report=pd.DataFrame({"指标":["原始数据","删除空值","硬性规程异常","BMI极端异常","百分位异常","最终保留"],"数量":[len(operate_dangerous_factory_df),drop_na_row,len(operate_dangerous_factory_dropna_df[operate_dangerous_factory_dropna_df["flag"]=="硬性规则异常"]),len(operate_dangerous_factory_dropna_df[operate_dangerous_factory_dropna_df["flag"]=="BMI极端异常"]),len(operate_dangerous_factory_dropna_df[operate_dangerous_factory_dropna_df["flag"]=="极端值"]),len(operate_dangerous_factory_dropna_normal_df)],"占比(%)":[100,drop_na_row/len(operate_dangerous_factory_df)*100,len(operate_dangerous_factory_dropna_df[operate_dangerous_factory_dropna_df["flag"]=="硬性规则异常"])/len(operate_dangerous_factory_df)*100,len(operate_dangerous_factory_dropna_df[operate_dangerous_factory_dropna_df["flag"]=="BMI极端异常"])/len(operate_dangerous_factory_df)*100,len(operate_dangerous_factory_dropna_df[operate_dangerous_factory_dropna_df["flag"]=="极端值"])/len(operate_dangerous_factory_df)*100,len(operate_dangerous_factory_dropna_normal_df)/len(operate_dangerous_factory_df)*100]})
print(report)
report.to_excel(save_folder/"数据清洗报告.xlsx",index=False)
fig,axes=plt.subplots(1,2,figsize=(14,5))
ax1=axes[0]
sns.scatterplot(data=operate_dangerous_factory_df,x="height",y="weight",hue="sex",alpha=0.3,ax=ax1)
ax1.set_title(f"清洗前共{len(operate_dangerous_factory_df)}条",fontsize=14)
ax1.set_xlim(100,230)
ax1.set_ylim(20,250)
ax2=axes[1]
sns.scatterplot(data=operate_dangerous_factory_dropna_normal_df,x="height",y="weight",hue="sex",alpha=0.5,ax=ax2)
ax2.set_title(f"清洗后保留{len(operate_dangerous_factory_dropna_normal_df)}条",fontsize=14)
ax2.set_xlim(100,230)
ax2.set_ylim(20,250)
plt.tight_layout()
plt.savefig(save_folder/"术前危险因素清洗前后对比.png",dpi=300,bbox_inches='tight')
plt.show()
fig_bmi,axes_bmi=plt.subplots(1,2,figsize=(12,4))
ax1_bmi=axes_bmi[0]
operate_dangerous_factory_dropna_df["BMI"]=pd.to_numeric(operate_dangerous_factory_dropna_df["BMI"],errors="coerce")
operate_dangerous_factory_dropna_df.loc[operate_dangerous_factory_dropna_df["BMI"]==np.inf,"BMI"]=60
operate_dangerous_factory_dropna_df.loc[operate_dangerous_factory_dropna_df["BMI"]==-np.inf,"BMI"]=0
ax1_bmi.hist(operate_dangerous_factory_dropna_df["BMI"],bins=100,alpha=0.7,edgecolor="black")
ax1_bmi.axvline(18.5,color="red",linestyle="--",label="偏瘦边界")
ax1_bmi.axvline(28,color="red",linestyle="--",label="超重边界")
ax1_bmi.set_title(f'清洗前BMI',fontsize=12)
ax1_bmi.legend()
ax1_bmi.set_xlim(0,operate_dangerous_factory_dropna_df["BMI"].max())
ax1_bmi.set_yscale("log")
ax2_bmi=axes_bmi[1]
operate_dangerous_factory_dropna_normal_df["BMI"]=operate_dangerous_factory_dropna_normal_df["weight"]/((operate_dangerous_factory_dropna_normal_df["height"]/100)**2)
ax2_bmi.hist(operate_dangerous_factory_dropna_normal_df["BMI"],bins=100,alpha=0.7,edgecolor="black",color="green")
ax2_bmi.axvline(18.5,color="red",linestyle="--")
ax2_bmi.set_title(f'清洗后BMI',fontsize=12)
ax2_bmi.set_xlim(0,60)
plt.tight_layout()
plt.savefig(save_folder/"术前BMI清洗前后对比.png",dpi=300,bbox_inches='tight')
plt.show()
operate_dangerous_factory_df["flag"]="异常"
operate_dangerous_factory_df.loc[operate_dangerous_factory_df["op_id"].isin(normal_op_ids),"flag"]="正常"
operate_dangerous_factory_df["age_group"]=pd.cut(operate_dangerous_factory_df["age"],bins=range(15,95,5),right=False)
age_abnormal_rate=(operate_dangerous_factory_df.groupby("age_group")["flag"].apply(lambda x:(x=="异常").sum()/len(x)*100 if len(x)>0 else 0))
plt.figure(figsize=(12,5))
age_abnormal_rate.plot(kind="bar",color="blue")
plt.axhline(y=5,color="red",linestyle="--",label="警戒线5%")
plt.xlabel("年龄组")
plt.ylabel("异常率（%）")
plt.title("各年龄段异常分布",fontsize=14)
plt.legend()
plt.xticks(rotation=45)
plt.grid(axis="y",alpha=0.3)
plt.tight_layout()
plt.savefig(save_folder/"各年龄组异常率.png",dpi=300,bbox_inches='tight')
plt.show()





