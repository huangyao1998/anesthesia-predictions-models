# 将各模型打包为pkl模块
import pandas as pd
import joblib
import xgboost as xgb
from pathlib import Path
import numpy as np
base_dir=Path(__file__).resolve().parents[2]
df_base_dir=base_dir/"temp_data/temp_dangerous_factory_anaylisis"
save_folder=base_dir/"model"
save_folder.mkdir(parents=True, exist_ok=True)
def model_save(df_name,best_threshold,weight):
        file_prefix = f"{df_name}"
        train_path = df_base_dir / f"{file_prefix}_groups_dangerous_factory_train.csv"
        train_df = pd.read_csv(train_path)
        train_df = train_df.loc[:, ~train_df.columns.str.contains('^Unnamed')]
        col = "group"
        exclude_cols = ['op_id', col]
        current_features = [col for col in train_df.columns if col not in exclude_cols]
        target = col
        print(f"{df_name} groups:")
        X_train, y_train = train_df[current_features].copy(), train_df[target].copy()
        pos = (y_train == 1).sum()
        neg = (y_train == 0).sum()
        scale = neg / pos
        y_train_array = np.array(y_train)
        sample_weight=np.where(y_train_array==1, scale,1.0)
        model = xgb.XGBClassifier(enable_categorical=False, n_estimators=100, max_depth=4, learning_rate=0.05,
                                  subsample=0.8,
                                  colsample_bylevel=0.8, reg_lambda=1.0, tree_method="hist", eval_metric="auc",
                                  random_state=42)
        model.fit(X_train, y_train,verbose=False,sample_weight=sample_weight)
        model_package={"model":model,"features":current_features,"best_threshold":best_threshold,"feature": current_features}
        save_path = save_folder / f"{file_prefix}_model.pkl"
        joblib.dump(model_package, save_path)
        print( f"{file_prefix}_model.pkl已保存")
def model_save_multiclass(multiclass_df_name,class_weights_dict):
        file_prefix = f"{multiclass_df_name}"
        train_path = df_base_dir / f"{file_prefix}_groups_dangerous_factory_train.csv"
        train_df = pd.read_csv(train_path)
        train_df = train_df.loc[:, ~train_df.columns.str.contains('^Unnamed')]
        col = "group"
        exclude_cols = ['op_id', col]
        current_features = [col for col in train_df.columns if col not in exclude_cols]
        target = col
        print(f"{multiclass_df_name} groups:")
        X_train, y_train = train_df[current_features].copy(), train_df[target].copy()
        class_counts = y_train.value_counts()
        num_classes = len(class_counts)
        sample_weights_train = np.array([class_weights_dict[str(y)] for y in y_train])
        model = xgb.XGBClassifier(enable_categorical=False, n_estimators=100, max_depth=5, learning_rate=0.05,
                                  subsample=0.8,colsample_bylevel=0.8, reg_lambda=1.0, tree_method="hist",
                                  random_state=42,objective='multi:softprob', num_class=num_classes, eval_metric='mlogloss')
        model.fit(X_train, y_train,verbose=False,sample_weight=sample_weights_train)
        class_names = [str(c) for c in model.classes_]
        model_package={"model":model,"features":current_features,"class_names":class_names,"feature": current_features,}
        save_path = save_folder / f"{file_prefix}_model.pkl"
        joblib.dump(model_package, save_path)
        print( f"{file_prefix}_model.pkl已保存")
df_names=["cycle","digest","have_R","pain","safety"]
multiclass_df_names=["no_R","ph","mbp"]
if __name__ == '__main__':
    model_save(df_name="cycle",best_threshold=0.4144,weight=0.29)
    model_save(df_name="have_R",best_threshold=0.6036,weight=0.61)
    model_save(df_name="digest",best_threshold=0.4037,weight=3.54)
    model_save(df_name="pain",best_threshold=0.4892,weight=0.39)
    model_save(df_name="safety",best_threshold=0.6072,weight=10.30)
    model_save_multiclass(multiclass_df_name="no_R",class_weights_dict={"0":2.5298,"1":0.6986,"2":0.8523})
    model_save_multiclass(multiclass_df_name="ph",class_weights_dict={"0":0.3896,"1":16.7000,"2":12.6597,"3":0.3890,"4":5.3613,"5":1.8600})
    model_save_multiclass(multiclass_df_name="mbp",class_weights_dict={"0":1.5364,"1":13.4307,"2":1.5225,"3":0.3820})
