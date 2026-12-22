import pandas as pd
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
base_dir = Path(__file__).resolve().parents[2]
results_save_folder=base_dir/"results"
class StrictKNNImputer:
    def __init__(self,feature_cols,target_col,k=5,weights="uniform"):
        self.feature_cols = feature_cols
        self.target_col = target_col
        self.k = k
        self.weights = weights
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
    def transform(self,df):
        feat=df[self.feature_cols].apply(pd.to_numeric,errors="coerce")
        target=pd.to_numeric(df[self.target_col],errors="coerce")
        feat_filled=feat.fillna(self.feat_median_)
        feat_scaled=self.scaler_.transform(feat_filled)
        need_idx=target[target.isna()].index
        filled=target.copy()
        k_eff=min(self.k,len(self.ref_target_))
        for i in need_idx:
            pos=df.index.get_loc(i)
            x=feat_scaled[pos]
            x_raw=feat.iloc[pos].values
            x_valid=~np.isnan(x_raw)
            ref_valid=~np.isnan(self.ref_feat_raw_)
            common=x_valid&ref_valid
            common_count=common.sum(axis=1)
            dist=np.full(len(self.ref_target_),np.inf)
            valid_rows=common_count>0
            diff=(self.ref_feat_scaled_[valid_rows]-x)*common[valid_rows]
            dist[valid_rows]=np.sqrt((diff**2).sum(axis=1)*(len(self.feature_cols)/common_count[valid_rows]))
            nn=np.argsort(dist)[:k_eff]
            nn=nn[np.isfinite(dist[nn])]
            if len(nn)==0:
                continue
            if self.weights=="distance":
                w=1.0/(dist[nn]+1e-8)
                filled.loc[i]=np.sum(w*self.ref_target_[nn])/w.sum()
            else:
                filled.loc[i]=self.ref_target_[nn].mean()
            df[self.target_col]=filled
            return df
    def fit_transform(self,train_df):
        self.fit(train_df)
        return self.transform(train_df)
hb_imputer=StrictKNNImputer(feature_cols=["hct"],target_col="hb",k=5,weights="distance")
bun_imputer=StrictKNNImputer(feature_cols=["creatinine"],target_col="bun",k=5,weights="distance")
seg_imputer=StrictKNNImputer(feature_cols=["wbc","lymphocyte"],target_col="seg",k=5,weights="distance")
lymphocyte_imputer=StrictKNNImputer(feature_cols=["wbc","seg"],target_col="lymphocyte",k=5,weights="distance")
saver_folder=base_dir/"temp_data/temp_clean_dangerous_factory"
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
def fill_nibp_mbp(df):
    sbp=pd.to_numeric(df["nibp_sbp"],errors="coerce")
    dbp=pd.to_numeric(df["nibp_dbp"],errors="coerce")
    mbp=(dbp+1/3*(sbp-dbp)).round(0)
    df["nibp_mbp"]=mbp
    return df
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
for missing_rate_path in base_dir.glob("results/*.csv"):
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

