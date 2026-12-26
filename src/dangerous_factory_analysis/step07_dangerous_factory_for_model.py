"""
构建模型
目的：构建XGBOOST模型，采用DCA曲线,AUC等指标进行评估，及透明化危险因素贡献率
"""
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score,accuracy_score,f1_score,classification_report,confusion_matrix, roc_curve
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.utils import compute_class_weight
base_dir=Path(__file__).resolve().parents[2]
df_base_dir=base_dir/"temp_data/temp_dangerous_factory_anaylisis"
results_save_folder=base_dir/"results/model"
results_save_folder.mkdir(parents=True,exist_ok=True)
def plot_decision_curve(y_true,y_prob,title=None,save_path=results_save_folder):
    """
    构建临床决策曲线
    """
    thresholds=np.linspace(0.01,0.99,100)
    net_benefits=[]
    net_benefits_all=[]
    N=len(y_true)
    prevalence=np.sum(y_true)/N
    for thresh in thresholds:
        y_pred=(y_prob>=thresh).astype(int)
        tp=np.sum((y_true==1)&(y_pred==1))
        fp=np.sum((y_true==0)&(y_pred==1))
        nb=(tp/N)-(fp/N)*(thresh/(1-thresh))
        net_benefits.append(nb)
        nb_all=prevalence-(1-prevalence)*(thresh/(1-thresh))
        net_benefits_all.append(nb_all)
    plt.figure(figsize=(8,6))
    plt.plot(thresholds,net_benefits,color="red",label="Model",linewidth=2)
    plt.plot(thresholds,net_benefits_all,color="blue",linestyle="-",label="Treat All")
    plt.axhline(y=0,color="black",linestyle="-",label="Treat None")
    plt.xlim([0.0,1.0])
    plt.ylim([-0.05,max(max(net_benefits),prevalence)+0.05])
    plt.xlabel("Threshold Probability")
    plt.ylabel("Net Benefit")
    plt.title(title)
    plt.legend(loc="upper right")
    plt.grid(True,alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path/f"{name}_DCA.png",dpi=300)
    plt.close()
def evaluate_features_cv(train_df,test_df,features,target,name,random_state=42):
    """
    用XGBoost构建模型，采用AUC，F1等评估，同时寻找最佳切割阈值
    """
    X_train,y_train = train_df[features].copy(),train_df[target].copy()
    X_test, y_test = test_df[features].copy(), test_df[target].copy()
    pos = (y_train == 1).sum()
    neg = (y_train == 0).sum()
    scale = neg / pos
    print(f"pos: {pos}, neg: {neg}, scale: {scale},scale_pos_weight={scale:.2f}")
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=random_state)
    y_tr_array = np.array(y_tr)
    sample_weight=np.where(y_tr_array==1, scale,1.0)
    cat_features = [col for col in features if col not in ('age')]
    for feature in cat_features:
        X_train[feature] = X_train[feature].astype(int).astype('category')
        X_test[feature] = X_test[feature].astype(int).astype('category')
        X_val[feature] = X_val[feature].astype(int).astype('category')
    model = xgb.XGBClassifier(enable_categorical=True, n_estimators=100, max_depth=4, learning_rate=0.05, subsample=0.8,
                              colsample_bylevel=0.8, reg_lambda=1.0, tree_method="hist", eval_metric="auc",
                              random_state=random_state)
    model.fit(X_tr,y_tr,eval_set=[(X_val,y_val)],verbose=False,sample_weight=sample_weight)
    y_prob=model.predict_proba(X_test)[:,1]
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    best_idx = np.argmax(tpr - fpr)
    best_threshold = thresholds[best_idx]
    print(f"best_threshold：{best_threshold:.4f}")
    y_pred = (y_prob >= best_threshold).astype(int)
    print(f"AUC:{roc_auc_score(y_test, y_prob):.4f}")
    print(f"Accuracy:{accuracy_score(y_test, y_pred):.4f}")
    print(f"F1:{f1_score(y_test, y_pred):.4f}")
    print("\n分类报告：")
    print(classification_report(y_test, y_pred))
    print("混淆矩阵：\n", confusion_matrix(y_test, y_pred))
    pd.Series(model.feature_importances_, index=features).plot(kind='bar')
    plt.title('Feature Importance')
    plt.tight_layout()
    plt.savefig(results_save_folder / f"{name}_feature_importance.png")
    plt.close()
    plot_decision_curve(y_test,y_prob,title=f"{name}-Decision Curve",save_path=results_save_folder)
    AUC=pd.DataFrame({"指标":["AUC","Accuracy","F1","best_threshold"],"value":[roc_auc_score(y_test, y_prob),
                        accuracy_score(y_test, y_pred),f1_score(y_test, y_pred),best_threshold]})
    AUC.to_csv(results_save_folder / f"{name}_summary.csv",index=False)
def plot_decision_curve_multiclass(y_true,y_prob_all,title=None,class_names=None):
    """
    临床决策曲线多分类版
    """
    n_classes=y_prob_all.shape[1]
    if class_names is None:
        class_names=[f"Class {i}" for i in range(n_classes)]
    N = len(y_true)
    thresholds=np.linspace(0.01,0.99,100)
    for i in range(n_classes):
        y_true_binary=(y_true == i).astype(int)
        y_prob_class=y_prob_all[:,i]
        prevalence=np.sum(y_true_binary)/N
        net_benefits=[]
        net_benefits_all=[]
        for thresh in thresholds:
            y_pred_binary=(y_prob_class>=thresh).astype(int)
            tp=np.sum((y_true_binary==1)&(y_pred_binary==1))
            fp=np.sum((y_true_binary==0)&(y_pred_binary==1))
            nb=(tp/N)-(fp/N)*(thresh/(1-thresh))
            net_benefits.append(nb)
            nb_all=prevalence-(1-prevalence)*(thresh/(1-thresh))
            net_benefits_all.append(nb_all)
        plt.figure(figsize=(10, 7))
        colors = ["red", "green", "blue", "cyan", "orange", "magenta", "brown", "purple"]
        color=colors[i % len(colors)]
        plt.plot(thresholds,net_benefits,color=color,label=f"{class_names[i]}(model)",linewidth=2)
        plt.plot(thresholds,net_benefits_all,color=color,linestyle="--",label=f"{class_names[i]} Treat All")
        plt.axhline(y=0,color="black",linestyle="-",label="Treat None",linewidth=1.5)
        plt.xlim([0.0,1.0])
        plt.ylim([-0.1,max(0.2,np.max(y_prob_all))])
        plt.xlabel("Threshold Probability")
        plt.ylabel("Net Benefit")
        plt.title(title)
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.grid(True,alpha=0.3)
        plt.tight_layout()
        plt.savefig(results_save_folder/f"{name}_{i}_DCA.png",dpi=300)
        plt.close()
def evaluate_features_cv_multiclass(train_df,test_df,features,target,random_state=42,name=None):
    # 用XGBoost构建模型，采用AUC，F1等评估，同时寻找最佳切割阈值(多分类)
    X_train, y_train = train_df[features].copy(), train_df[target].copy()
    X_test, y_test = test_df[features].copy(), test_df[target].copy()
    class_counts = y_train.value_counts()
    num_classes = len(class_counts)
    print(f"class_counts={class_counts}, num_classes={num_classes}")
    cat_features = [col for col in features if col not in ('age')]
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=random_state)
    for feature in cat_features:
        X_train[feature] = X_train[feature].astype(int).astype('category')
        X_test[feature] = X_test[feature].astype(int).astype('category')
        X_val[feature] = X_val[feature].astype(int).astype('category')
    classes = np.unique(y_tr)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_tr)
    class_weights_dict = dict(zip(classes, weights))
    print("\n===各类别权重（class weights）===")
    for cls, weight in class_weights_dict.items():
        print(f"类别{cls} : {weight:.4f}")
    sample_weights_train = np.array([class_weights_dict[y] for y in y_tr])
    model = xgb.XGBClassifier(enable_categorical=True, n_estimators=100, max_depth=5, learning_rate=0.05, subsample=0.8,
                              colsample_bylevel=0.8, reg_lambda=1.0, tree_method="exact", random_state=random_state,
                              objective='multi:softprob', num_class=num_classes, eval_metric='mlogloss')
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False,sample_weight=sample_weights_train)
    y_prob_all = model.predict_proba(X_test)
    y_pred_all = np.argmax(y_prob_all, axis=1)
    print("\n———多分类评估指标———")
    print(f"Macro AUC:{roc_auc_score(y_test, y_prob_all,multi_class="ovr",average="macro"):.4f}")
    print(f"Accuracy:{accuracy_score(y_test, y_pred_all):.4f}")
    print(f"Macro F1:{f1_score(y_test, y_pred_all,average="macro"):.4f}")
    print(f"Weighted F1:{f1_score(y_test, y_pred_all,average="weighted"):.4f}")
    print("\n分类报告：")
    print(classification_report(y_test, y_pred_all))
    print("混淆矩阵：\n", confusion_matrix(y_test, y_pred_all))
    class_names=[str(c) for c in model.classes_]
    plot_decision_curve_multiclass(y_true=y_test, y_prob_all=y_prob_all, title=f"{name}-Multicalss DCA", class_names=class_names)
    plt.figure(figsize=(10,6))
    pd.Series(model.feature_importances_, index=features).plot(kind='bar')
    plt.title('Feature Importance')
    plt.tight_layout()
    plt.savefig(results_save_folder / f"{name}_feature_importance.png")
    plt.close()
    AUC = pd.DataFrame({"指标": ["Macro AUC", "Accuracy", "Macro F1", "Weighted F1"], "value": [roc_auc_score(y_test, y_prob_all,multi_class="ovr",average="macro"),
                        accuracy_score(y_test,y_pred_all),f1_score(y_test, y_pred_all,average="macro"),f1_score(y_test, y_pred_all,average="weighted")]})
    AUC.to_csv(results_save_folder / f"{name}_summary.csv")
base_dir=Path(__file__).resolve().parents[2]
df_names=["cycle","digest","have_R","pain","safety"]
multiclass_df_names=["no_R","ph","mbp"]
for name in df_names:
    file_prefix=f"{name}_groups"
    train_path=df_base_dir/f"{file_prefix}_dangerous_factory_train.csv"
    test_path=df_base_dir/f"{file_prefix}_dangerous_factory_test.csv"
    train_df=pd.read_csv(train_path)
    train_df = train_df.loc[:, ~train_df.columns.str.contains('^Unnamed')]
    test_df=pd.read_csv(test_path)
    test_df = test_df.loc[:, ~test_df.columns.str.contains('^Unnamed')]
    outcome_name = train_path.stem.split('groups')[0] + "groups"
    col = "group"
    exclude_cols = ['op_id', col]
    current_features = [col for col in train_df.columns if col not in exclude_cols]
    target = col
    print(f"{name} groups:")
    outcome = evaluate_features_cv(train_df,test_df,features=current_features,target=target,name=outcome_name,
                                   random_state=42)
for name in multiclass_df_names:
    file_prefix = f"{name}_groups"
    train_path = df_base_dir / f"{file_prefix}_dangerous_factory_train.csv"
    test_path = df_base_dir / f"{file_prefix}_dangerous_factory_test.csv"
    train_df = pd.read_csv(train_path)
    train_df = train_df.loc[:, ~train_df.columns.str.contains('^Unnamed')]
    test_df = pd.read_csv(test_path)
    test_df = test_df.loc[:, ~test_df.columns.str.contains('^Unnamed')]
    outcome_name = train_path.stem.split('groups')[0] + "groups"
    col = "group"
    exclude_cols = ['op_id', col]
    current_features = [col for col in train_df.columns if col not in exclude_cols]
    target = col
    print(f"{name} groups:")
    outcome = evaluate_features_cv_multiclass(train_df, test_df, features=current_features, target=target, name=outcome_name,
                                   random_state=42)



