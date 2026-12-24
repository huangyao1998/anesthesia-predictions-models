"""
KNN及公式补差模块
目的：对缺失值补差
原因：临床数据中的检查检验通常由病情和治疗方案确定，而检查检验缺失通常是病情不需要，缺失本身就是一种信息，故补差要区分出录入缺失即未做2部分，将录入
缺失进行补差，而未做作为单独一类，而根据检验情况(如：肝功能检查：包括ALT,AST,ALP,GGT等，这些通常是一起化验，极少出现查ALT不查AST的情况，故若患者出现
肝功能检查的一项指标可认为其余肝功能检查是录入缺失导致，可补差，若均无，则可认为为未做，不补差，归为一类且这些指标均为评估肝功能指标，所以采用KNN
寻找肝功能其余指标近似样本补全缺失值），其余检验判断均如上，但平均动脉压，和血气分析某项项目可通过公式精确计算所得，故对于此类数据不用KNN，用公式计算即可
"""
import pandas as pd
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
base_dir = Path(__file__).resolve().parents[2]
results_save_folder=base_dir/"results"/"missing_rate_after_KNN"
results_save_folder.mkdir(parents=True,exist_ok=True)
class StrictKNNImputer:
    """
    构造KNN所需值
    feature_cols:补差用于参考是否是邻居的危险因素列
    target_col:目标列
    k：样本
    weights采用算平均值的方法
    """
    def __init__(self,feature_cols,target_col,k=5,weights="uniform"):
        self.feature_cols = feature_cols
        self.target_col = target_col
        self.k = k
        self.weights = weights

    """
    训练模块（训练集训练）
    处理样本非目标列的缺失值，计算中位数填充已备之后标准化（在计算距离时不会使用）
    标准化以便于算距离
    目标列的参考样本仓库：目标值非空行
    """
    def fit(self,train_df):
        feat=train_df[self.feature_cols].apply(pd.to_numeric,errors="coerce")
        target=pd.to_numeric(train_df[self.target_col],errors="coerce")
        self.feat_median_=feat.median()
        self.scaler_=StandardScaler()
        feat_scaled=self.scaler_.fit_transform(feat.fillna(self.feat_median_))
        ref_mask=target.notna()
        self.ref_feat_raw_ = feat[ref_mask].values
        self.ref_feat_scaled_=feat_scaled[ref_mask]
        self.ref_target_=target[ref_mask].values
        return self

    """
    使用模块
    缺失值填充：用的是fit里的中位数，保证训练集和测试集用一个样本
    标准化
    寻找目标空值行，进行补差
   """
    def transform(self,df):
        # 补差用于参考是否是邻居的危险因素列
        feat=df[self.feature_cols].apply(pd.to_numeric,errors="coerce")
        # 目标列
        target=pd.to_numeric(df[self.target_col],errors="coerce")
        # feat列空值补中位数，用的是fit里的中位数
        feat_filled=feat.fillna(self.feat_median_)
        # 标准化
        feat_scaled=self.scaler_.transform(feat_filled)
        # 需要补的行
        need_idx=target[target.isna()].index
        filled=target.copy()
        # 样本设置为5（k=5），但是可参照的样本量可能小于5，故真正的样本量在真实样本量和k之间取最小值
        k_eff=min(self.k,len(self.ref_target_))
        # 空行逐一补差
        for i in need_idx:
            pos=df.index.get_loc(i)# 需补差的位置
            x=feat_scaled[pos]# 该行的用于参考的危险因素
            x_raw=feat.iloc[pos].values# 该危险因素的真实值
            x_valid=~np.isnan(x_raw)# 要求：该值不为空值
            ref_valid=~np.isnan(self.ref_feat_raw_)# 参考样本库里该参考样本的危险因素不为空值
            common=x_valid&ref_valid# 该补差行的危险因素值不空和参考样本库里该参考样本的危险因素不为空值的共同危险因素
            common_count=common.sum(axis=1)# 计算共同非空危险因素有几个
            dist=np.full(len(self.ref_target_),np.inf)# 默认全部危险因素的距离无穷大
            valid_rows=common_count>0#过滤共同非空危险因素大于0后续用于计算
            diff=(self.ref_feat_scaled_[valid_rows]-x)*common[valid_rows]# 过滤，只保留皆非空的危险因素
            # 计算距离（*喉是惩罚项，避免因为共同特征少导致的假近距离）
            dist[valid_rows]=np.sqrt((diff**2).sum(axis=1)*(len(self.feature_cols)/common_count[valid_rows]))
            nn=np.argsort(dist)[:k_eff]# 排序取最近的k_eff个样本
            nn=nn[np.isfinite(dist[nn])]# 避免空危险因素导致的混入无限数
            if len(nn)==0:
                continue
            else:#计算，填充均值
                filled.loc[i]=self.ref_target_[nn].mean()
            df[self.target_col]=filled
            return df
    def fit_transform(self,train_df):
        """
        供训练集先调包，训练后应用于测试集，确保2者共用一套逻辑
        """
        self.fit(train_df)
        return self.transform(train_df)
# 选取检验项目中在生理上有联系的因素行KNN补差
hb_imputer=StrictKNNImputer(feature_cols=["hct"],target_col="hb",k=5,weights="uniform")
bun_imputer=StrictKNNImputer(feature_cols=["creatinine"],target_col="bun",k=5,weights="uniform")
seg_imputer=StrictKNNImputer(feature_cols=["wbc","lymphocyte"],target_col="seg",k=5,weights="uniform")
lymphocyte_imputer=StrictKNNImputer(feature_cols=["wbc","seg"],target_col="lymphocyte",k=5,weights="uniform")
saver_folder=base_dir/"temp_data/temp_clean_dangerous_factory"
# 血气空缺补差，有可计算公式故不用KNN
def fill_physio(df):
    ph=pd.to_numeric(df["ph"],errors="coerce")
    paco2=pd.to_numeric(df["paco2"],errors="coerce")
    hco3=pd.to_numeric(df["hco3"],errors="coerce")
    HCO3=(0.03*paco2*(10**(ph-6.1))).round(1)
    PH=(6.1+np.log10(hco3)/(0.03*paco2)).round(2)
    PACO2=(0.03*hco3*(10**(6.1-ph))).round(1)
    BE=((hco3-24.8)/+16.2*(ph-7.40)).round(1)
    df["hco3"]=df["hco3"].fillna(HCO3)
    df["ph"]=df["ph"].fillna(PH)
    df["paco2"]=df["paco2"].fillna(PACO2)
    df["be"]=df["be"].fillna(BE)
    return df
# 平均动脉压补差，同样可以计算得出
def fill_nibp_mbp(df):
    sbp=pd.to_numeric(df["nibp_sbp"],errors="coerce")
    dbp=pd.to_numeric(df["nibp_dbp"],errors="coerce")
    mbp=(dbp+1/3*(sbp-dbp)).round(0)
    df["nibp_mbp"]=mbp
    return df
#先训练集后测试集补差
for df_path in base_dir.glob("temp_data/temp_clean_dangerous_factory/*.csv"):
    if "train_total_dangerous_factory_clean_error_value" in df_path.name:
        train_df=pd.read_csv(df_path)
        train_df = hb_imputer.fit_transform(train_df)
        train_df = bun_imputer.fit_transform(train_df)
        train_df = seg_imputer.fit_transform(train_df)
        train_df=lymphocyte_imputer.fit_transform(train_df)
        train_df=fill_physio(train_df)
        train_df = fill_nibp_mbp(train_df)
        train_df.to_csv(saver_folder/f"{df_path.stem}.csv",index=False)
        print(f"{df_path.stem}.csv 已保存")
for df_path in base_dir.glob("temp_data/temp_clean_dangerous_factory/*.csv"):
    if "test_total_dangerous_factory_clean_error_value" in df_path.name:
        test_df=pd.read_csv(df_path)
        test_df = hb_imputer.transform(test_df)
        test_df = bun_imputer.transform(test_df)
        test_df = seg_imputer.transform(test_df)
        test_df = lymphocyte_imputer.transform(test_df)
        test_df = fill_physio(test_df)
        test_df = fill_nibp_mbp(test_df)
        test_df.to_csv(saver_folder / f"{df_path.stem}.csv", index=False)
        print(f"{df_path.stem}.csv 已保存")
# 计算补完之后的缺失率及画条形图对比
for dangerous_factory_path in base_dir.glob("temp_data/temp_clean_dangerous_factory/*.csv"):
    if "clean_error_value" in dangerous_factory_path.stem :
        df=pd.read_csv(dangerous_factory_path)
        factory_cols = [col for col in df.columns if "op_id" not in str(col)]
        all_tabs=[]
        total_count=len(df)
        for col in factory_cols:
            missing_count=df[col].isna().sum()
            present_count=total_count-missing_count
            missing_rate=missing_count/total_count
            all_tabs.append({"factory":col,"present_count":present_count,"missing_count":missing_count,"all_count":total_count,"missing_rate":round(missing_rate,3)})
        if all_tabs:
            merged=pd.DataFrame(all_tabs)
            merged=merged.sort_values("missing_rate")
            merged.to_csv(results_save_folder/f"{dangerous_factory_path.stem}_missing_rate.csv",index=False)
            print(f"{dangerous_factory_path.stem}_missing_rate.csv已保存")
plt.rcParams["font.sans-serif"]=['SimHei']
plt.rcParams['axes.unicode_minus']=False
for missing_rate_path in base_dir.glob("results/missing_rate_after_KNN/*.csv"):
    if "clean_error_value" in missing_rate_path.stem:
        df=pd.read_csv(missing_rate_path)
        fig,ax=plt.subplots(figsize=(22,12))
        ax.barh(df["factory"],df["present_count"],color="#4CAF50",label="不缺失")
        ax.barh(df["factory"],df["missing_count"],left=df["present_count"],color="#F44336",label="缺失")
        for i,rate in enumerate(df["missing_rate"]):
            ax.text(df["all_count"].iloc[i]*1.01,i,f"{rate:.3%}",va="center")
            ax.set_xlabel("数量")
            ax.legend()
            plt.tight_layout()
            plt.savefig(results_save_folder/f"{missing_rate_path.stem}.png")
        print(f"{missing_rate_path.stem}.png已保存")

