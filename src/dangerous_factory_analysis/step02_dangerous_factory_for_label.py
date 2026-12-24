#将危险因素按照生成的对应范围分类进行分类
import pandas as pd
from pathlib import Path
base_dir=Path(__file__).resolve().parents[2]
def apply_label_lab(df,rules_df):
    """
    按照范围进行分类

    """
    df_items=set(rules_df["item"].unique())
    for col in df.columns:
        if col in df_items:
            item_rules=rules_df[rules_df["item"]==col]
            def get_label_lab(value,sex_value):
                is_null=pd.isnull(value)
                for _,row in item_rules.iterrows():
                    rule_type=row["type"]
                    match_value=row["value"]
                    lower = row["lower"]
                    upper = row["upper"]
                    if rule_type=="numeric":
                       if is_null:
                           if pd.isna(lower) and pd.isna(upper):
                               return row["label"]
                           else:
                               continue
                       else:
                           if pd.notna(lower) and pd.notna(upper):
                                if lower<=value<=upper:
                                    return row["label"]
                    elif rule_type=="categorical":
                       if is_null and pd.isna(match_value):
                            return row["label"]
                       elif  pd.notna(match_value) and str(value)==str(match_value):
                            return row["label"]
                    elif rule_type=="numeric_sex":
                        if sex_value=='F':
                            lower=row["lower_F"]
                            upper=row["upper_F"]
                            if is_null:
                                if pd.isna(lower) and pd.isna(upper):
                                    return row["label"]
                                else:
                                    continue
                            else:
                                if pd.notna(lower) and pd.notna(upper):
                                    if lower <= value <= upper:
                                        return row["label"]
                        elif sex_value=='M':
                             lower=row["lower_M"]
                             upper=row["upper_M"]
                             if is_null:
                                 if pd.isna(lower) and pd.isna(upper):
                                     return row["label"]
                                 else:
                                     continue
                             else:
                                 if pd.notna(lower) and pd.notna(upper):
                                     if lower <= value <= upper:
                                         return row["label"]
                return None
            df[f"{col}"]=df.apply(lambda row: get_label_lab(row[col],row.get("sex")),axis=1)
    return df
rules_path=base_dir/"dictionaries/dangerous_factory_rules.csv"
rules_df=pd.read_csv(rules_path)
save_folder=base_dir/"temp_data/temp_dangerous_factory_anaylisis"
save_folder.mkdir(parents=True,exist_ok=True)
# asa分级为6的患者数据整行删除，因为asa6级是指供移植手术的供体，通常是脑死亡状态，故不用
# 同时删除身高，体重，而采用BMI，单独的身高,体重无BMI有价值，且BMI的计算使用身高，体重避免之后的共线性
for dangerous_factory_path in base_dir.glob("temp_data/temp_clean_dangerous_factory/*.csv"):
    if "clean_error_value" in dangerous_factory_path.stem:
        df = pd.read_csv(dangerous_factory_path)
        df=df.copy()
        df=df[df["asa"]!=6]
        name=dangerous_factory_path.stem.split("total")[0]
        df["BMI"]=(df["weight"]/(df["height"]**2)).round(0)
        df = df.drop(columns=["weight_is_missing", "height_is_missing", "weight", "height"])
        df["nibp_mbp"]=(df["nibp_mbp"]).round(0)
        df = apply_label_lab(df, rules_df)
        df.to_csv(save_folder/f"{name}for_model.csv",index=False)
        print(f"{name}for_model已保存")
