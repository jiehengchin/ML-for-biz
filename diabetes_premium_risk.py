"""
IS4861 Group 3: Which diabetes indicators should make insurers charge a higher premium?

Data: CDC BRFSS 2015, Kaggle "Diabetes Health Indicators Dataset"
Put diabetes_012_health_indicators_BRFSS2015.csv in the same folder as this file.

Install: pip install pandas numpy matplotlib "scikit-learn==1.7.2" xgboost imbalanced-learn
Run:     python diabetes_premium_risk.py
Results print to the console and charts are saved to figures/. Takes about 5-10 minutes.

The train/validation/test split matches our notebooks (FINAL.ipynb, MODEL2.ipynb) on
scikit-learn 1.7. Version 1.8 changed how StratifiedGroupKFold shuffles groups, so newer
versions give a slightly different split and scores that move by about 0.001-0.005.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
                             precision_score, recall_score)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
SEED = 0
COST_FN = 5   # assumed cost of missing a diabetic
COST_FP = 1   # assumed cost of a false alarm
BLUE, ORANGE, GREY = "#0F8ED4", "#E8803F", "#BBBBBB"
os.makedirs("figures", exist_ok=True)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)


def header(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join("figures", name), dpi=200)
    plt.close(fig)


# =============================================================================
# 1. DATA DESCRIPTION
# =============================================================================
header("1. DATA DESCRIPTION")

raw = pd.read_csv("diabetes_012_health_indicators_BRFSS2015.csv")
feats = [c for c in raw.columns if c != "Diabetes_012"]

# Y = 1 for prediabetes or diabetes, 0 for none. We build it from Diabetes_012
# because Kaggle's Diabetes_binary file codes prediabetes as 0.
y = (raw["Diabetes_012"] > 0).astype(int)
X = raw[feats]
df = X.copy()
df["y"] = y

binary_cols = [c for c in feats if set(X[c].unique()) <= {0, 1}]
ordinal_cols = ["GenHlth", "Age", "Education", "Income"]
numeric_cols = [c for c in feats if c not in binary_cols and c not in ordinal_cols]

print("Rows:", len(raw), "| features:", len(feats), "| missing values:", raw.isna().sum().sum())
print("Binary: %d | ordinal: %d | numeric: %d %s" % (len(binary_cols), len(ordinal_cols), len(numeric_cols), numeric_cols))
print("\nDiabetes_012 counts (0 none, 1 prediabetes, 2 diabetes):")
print(raw["Diabetes_012"].value_counts().sort_index())
print("Y positive rate: %.1f%%" % (y.mean() * 100))

print("\nExact duplicate rows:", raw.duplicated().sum())
print("Answer profiles with conflicting labels:", (df.groupby(feats)["y"].nunique() > 1).sum())
print("BMI range: %d to %d | rows with BMI >= 70: %d" % (X["BMI"].min(), X["BMI"].max(), (X["BMI"] >= 70).sum()))


# =============================================================================
# 2. DATA EXPLORATION
# =============================================================================
header("2. DATA EXPLORATION")

indicators = {
    "High blood pressure": df["HighBP"] == 1,
    "High cholesterol": df["HighChol"] == 1,
    "BMI 30+": df["BMI"] >= 30,
    "Heart disease/attack": df["HeartDiseaseorAttack"] == 1,
    "Stroke": df["Stroke"] == 1,
    "Difficulty walking": df["DiffWalk"] == 1,
    "Physically active": df["PhysActivity"] == 1,
}
rows = []
for name, has_it in indicators.items():
    without = df.loc[~has_it, "y"].mean() * 100
    with_it = df.loc[has_it, "y"].mean() * 100
    rows.append([name, has_it.mean() * 100, without, with_it, with_it / without])
ind_table = pd.DataFrame(rows, columns=["indicator", "% of people with it", "rate without %", "rate with %", "ratio"])
ind_table = ind_table.set_index("indicator").sort_values("ratio", ascending=False)
print("Diabetes rate without vs with each indicator. The two rates are for different")
print("groups, so they do not add to 100; weighted by group size they average to 15.8%.")
print(ind_table.round(1))

fig, ax = plt.subplots(figsize=(9, 5))
pos = np.arange(len(ind_table))
ax.barh(pos + 0.2, ind_table["rate without %"], 0.4, color=BLUE, label="Without indicator")
ax.barh(pos - 0.2, ind_table["rate with %"], 0.4, color=ORANGE, label="With indicator")
ax.set_yticks(pos)
ax.set_yticklabels(ind_table.index)
ax.invert_yaxis()
ax.axvline(y.mean() * 100, color="black", ls="--", lw=1)
ax.set_xlabel("% with diabetes/prediabetes (dashed = overall 15.8%)")
ax.set_title("Diabetes rate without vs with each indicator")
ax.legend()
save(fig, "01_indicators.png")

bmi_band = pd.cut(df["BMI"], [0, 18.5, 25, 30, 35, 100], right=False,
                  labels=["<18.5", "18.5-25", "25-30", "30-35", "35+"])
print("\nRate by BMI band (%):")
print((df.groupby(bmi_band, observed=True)["y"].mean() * 100).round(1).to_string())
for col in ["Age", "GenHlth", "Income", "Education"]:
    print("Rate by %s (%%): %s" % (col, (df.groupby(col)["y"].mean() * 100).round(1).tolist()))

alcohol = df.pivot_table(index="GenHlth", columns="HvyAlcoholConsump", values="y", aggfunc="mean") * 100
alcohol.columns = ["not heavy drinker", "heavy drinker"]
print("\nRate by general health and heavy drinking (%):")
print(alcohol.round(1))

df["income_group"] = pd.cut(df["Income"], [0, 3, 6, 8], labels=["low (<20k)", "mid (20-50k)", "high (50k+)"])
df["age_group"] = pd.cut(df["Age"], [0, 4, 8, 10, 13], labels=["18-39", "40-59", "60-69", "70+"])
print("\nRate by age group and income (%): the income gap holds at every age")
print((df.pivot_table(index="age_group", columns="income_group", values="y", aggfunc="mean", observed=True) * 100).round(1))

df["flags"] = (df["HighBP"] + df["HighChol"] + (df["BMI"] >= 30).astype(int)
               + df["HeartDiseaseorAttack"] + df["DiffWalk"] + (1 - df["PhysActivity"]))
print("\nRate by number of risk flags 0-6 (%):", (df.groupby("flags")["y"].mean() * 100).round(1).tolist())

corr = df[feats + ["y"]].corr()["y"].drop("y").sort_values(ascending=False)
print("\nCorrelation with Y:")
print(corr.round(2).to_string())


# =============================================================================
# 3. DATA PREPARATION
# =============================================================================
header("3. DATA PREPARATION")

# Duplicates and BMI outliers are kept (most duplicates are different people with
# the same yes/no answers). Rows with identical answers form one "profile", and
# each profile goes wholly to train, validation or test, so the model is never
# tested on an answer pattern it saw in training.
profile = raw.groupby(feats).ngroup()


def profile_split(rows, k):
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED)
    keep, hold = next(splitter.split(rows, y[rows], profile[rows]))
    return rows[keep], rows[hold]


train_val, test = profile_split(np.arange(len(raw)), 4)   # 75% / 25%
train, val = profile_split(train_val, 5)                   # 60% / 15% / 25% overall

p_tr, p_va, p_te = set(profile.iloc[train]), set(profile.iloc[val]), set(profile.iloc[test])
assert not (p_tr & p_va) and not (p_tr & p_te) and not (p_va & p_te)

X_train, y_train = X.iloc[train], y.iloc[train]
X_val, y_val = X.iloc[val], y.iloc[val]
X_test, y_test = X.iloc[test], y.iloc[test]
print("No answer profile appears in more than one split (checked).")
print(pd.DataFrame({"rows": [len(train), len(val), len(test)],
                    "share": [len(train) / len(raw), len(val) / len(raw), len(test) / len(raw)],
                    "positive rate": [y_train.mean(), y_val.mean(), y_test.mean()]},
                   index=["train", "validation", "test"]).round(4))
print("Train: fit models | validation: tune settings, pick model, threshold, calibration | test: report once")

X_smote, y_smote = SMOTE(random_state=SEED).fit_resample(X_train, y_train)
synthetic = X_smote.iloc[len(X_train):]
print("\nSMOTE on train only: %d -> %d rows, positive rate %.2f -> %.2f"
      % (len(X_train), len(X_smote), y_train.mean(), y_smote.mean()))
print("Synthetic rows with a fractional HighBP value: %.1f%%" % ((synthetic["HighBP"] % 1 != 0).mean() * 100))

pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print("Class weight for positives (negatives / positives in train): %.2f" % pos_weight)


# =============================================================================
# 4. MODELS
# =============================================================================
header("4. MODELS")

val_pred, test_pred, fitted, settings = {}, {}, {}, {}


def record(name, model, setting=""):
    fitted[name] = model
    val_pred[name] = model.predict_proba(X_val)[:, 1]
    test_pred[name] = model.predict_proba(X_test)[:, 1]
    settings[name] = setting
    print("  %-28s val PR-AUC %.4f  %s" % (name, average_precision_score(y_val, val_pred[name]), setting))


def val_pr(model):
    return average_precision_score(y_val, model.predict_proba(X_val)[:, 1])


# 4.1 Logistic regression: odds ratios for interpretation
print("\n4.1 Logistic regression")
logit = LogisticRegression(max_iter=5000).fit(X_train, y_train)
odds = pd.Series(np.exp(logit.coef_[0]), index=feats).sort_values(ascending=False)
print("Odds ratio per one-unit increase (BMI per point, Age per 5-year band, GenHlth per level):")
print(odds.round(3).to_string())

record("Logistic regression", make_pipeline(StandardScaler(), LogisticRegression(
    max_iter=5000, class_weight="balanced")).fit(X_train, y_train), "class weights")

# 4.2 Regularised logistic regression (lasso = L1, ridge = L2), C tuned on validation
print("\n4.2 Regularised logistic regression")
c_grid = [0.0005, 0.001, 0.005, 0.01, 0.1, 1]
lasso_rows = []
for c in c_grid:
    m = make_pipeline(StandardScaler(), LogisticRegression(
        penalty="l1", C=c, solver="liblinear", class_weight="balanced")).fit(X_train, y_train)
    kept = (m[-1].coef_[0] != 0).sum()
    lasso_rows.append([c, kept, val_pr(m)])
lasso_table = pd.DataFrame(lasso_rows, columns=["C", "features kept", "val PR-AUC"])
print("Lasso: smaller C = stronger penalty, more coefficients set to zero")
print(lasso_table.round(4).to_string(index=False))
best_c = lasso_table.loc[lasso_table["val PR-AUC"].idxmax(), "C"]
lasso = make_pipeline(StandardScaler(), LogisticRegression(
    penalty="l1", C=best_c, solver="liblinear", class_weight="balanced")).fit(X_train, y_train)
record("Lasso logistic", lasso, "C = %g" % best_c)
lasso_coef = pd.Series(lasso[-1].coef_[0], index=feats)
print("Questions dropped by the tuned lasso:", lasso_coef[lasso_coef == 0].index.tolist())

# a strong penalty shows which questions survive first
lasso_small = make_pipeline(StandardScaler(), LogisticRegression(
    penalty="l1", C=0.001, solver="liblinear", class_weight="balanced")).fit(X_train, y_train)
survivors = pd.Series(lasso_small[-1].coef_[0], index=feats)
print("Questions kept at C = 0.001:", survivors[survivors != 0].abs().sort_values(ascending=False).index.tolist())

ridge_rows = []
for c in c_grid:
    m = make_pipeline(StandardScaler(), LogisticRegression(
        penalty="l2", C=c, class_weight="balanced", max_iter=5000)).fit(X_train, y_train)
    ridge_rows.append([c, val_pr(m)])
ridge_table = pd.DataFrame(ridge_rows, columns=["C", "val PR-AUC"])
print("Ridge:")
print(ridge_table.round(4).to_string(index=False))
best_c = ridge_table.loc[ridge_table["val PR-AUC"].idxmax(), "C"]
record("Ridge logistic", make_pipeline(StandardScaler(), LogisticRegression(
    penalty="l2", C=best_c, class_weight="balanced", max_iter=5000)).fit(X_train, y_train), "C = %g" % best_c)

# 4.3 Decision tree with cost-complexity pruning, alpha tuned on validation
print("\n4.3 Decision tree with pruning")
tree_rows = []
for alpha in [0, 0.00001, 0.00003, 0.0001, 0.0003, 0.001, 0.003]:
    m = DecisionTreeClassifier(ccp_alpha=alpha, class_weight="balanced", random_state=SEED).fit(X_train, y_train)
    tree_rows.append([alpha, m.get_n_leaves(), val_pr(m)])
tree_table = pd.DataFrame(tree_rows, columns=["ccp_alpha", "leaves", "val PR-AUC"])
print(tree_table.round(5).to_string(index=False))
best_alpha = tree_table.loc[tree_table["val PR-AUC"].idxmax(), "ccp_alpha"]
tree = DecisionTreeClassifier(ccp_alpha=best_alpha, class_weight="balanced", random_state=SEED).fit(X_train, y_train)
record("Decision tree (pruned)", tree, "ccp_alpha = %g, %d leaves" % (best_alpha, tree.get_n_leaves()))

# a heavily pruned tree to read the rules an underwriter would follow
small_tree = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=SEED).fit(X_train, y_train)
print("Top 3 levels as rules (class 1 = at risk):")
print(export_text(small_tree, feature_names=feats, show_weights=False))
fig, ax = plt.subplots(figsize=(16, 7))
plot_tree(small_tree, feature_names=feats, class_names=["low risk", "at risk"], filled=True,
          impurity=False, proportion=True, rounded=True, fontsize=9, ax=ax)
save(fig, "02_tree_depth3.png")

# 4.4 Bagging = random forest that can use all 21 questions at every split
print("\n4.4 Bagging")
bag = RandomForestClassifier(max_features=None, min_samples_leaf=50, class_weight="balanced_subsample",
                             warm_start=True, n_jobs=-1, random_state=SEED)
bag_rows = []
for n in [25, 50, 100, 200]:
    bag.set_params(n_estimators=n)
    bag.fit(X_train, y_train)
    bag_rows.append([n, val_pr(bag)])
bag_table = pd.DataFrame(bag_rows, columns=["trees", "val PR-AUC"])
print(bag_table.round(4).to_string(index=False))
best_n = int(bag_table.loc[bag_table["val PR-AUC"].idxmax(), "trees"])
bag = RandomForestClassifier(n_estimators=best_n, max_features=None, min_samples_leaf=50,
                             class_weight="balanced_subsample", n_jobs=-1, random_state=SEED).fit(X_train, y_train)
record("Bagging", bag, "%d trees" % best_n)

# 4.5 Random forest, number of questions tried at each split tuned on validation
print("\n4.5 Random forest")
rf_rows = []
for k in [2, 3, 4, 6, 8]:
    m = RandomForestClassifier(n_estimators=200, max_features=k, min_samples_leaf=50,
                               class_weight="balanced_subsample", n_jobs=-1, random_state=SEED).fit(X_train, y_train)
    rf_rows.append([k, val_pr(m)])
rf_table = pd.DataFrame(rf_rows, columns=["features per split", "val PR-AUC"])
print(rf_table.round(4).to_string(index=False))
best_k = int(rf_table.loc[rf_table["val PR-AUC"].idxmax(), "features per split"])
rf = RandomForestClassifier(n_estimators=200, max_features=best_k, min_samples_leaf=50,
                            class_weight="balanced_subsample", n_jobs=-1, random_state=SEED).fit(X_train, y_train)
record("Random forest", rf, "200 trees, %d features per split" % best_k)

# 4.6 Gradient boosting (XGBoost): 300 shallow trees with a small learning rate.
# Training vs validation log-loss is printed every 50 trees to check it does not overfit.
print("\n4.6 Gradient boosting (XGBoost)")


# These XGBoost settings are fixed, not tuned.
def make_xgb(weight):
    return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, scale_pos_weight=weight, eval_metric="logloss",
                         n_jobs=-1, random_state=SEED)


print("validation_0 = training data, validation_1 = validation data")
xgb = make_xgb(pos_weight).fit(X_train, y_train, eval_set=[(X_train, y_train), (X_val, y_val)], verbose=50)
record("Gradient boosting (XGBoost)", xgb, "300 trees, depth 4, rate 0.05")

# 4.7 Class imbalance: class weights vs SMOTE, same four algorithms as MODEL2.ipynb
print("\n4.7 Class weights vs SMOTE (test PR-AUC)")
pairs = {
    "Logistic regression": (
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
    "Random forest": (
        RandomForestClassifier(n_estimators=200, min_samples_leaf=50, class_weight="balanced_subsample",
                               n_jobs=-1, random_state=SEED),
        RandomForestClassifier(n_estimators=200, min_samples_leaf=50, n_jobs=-1, random_state=SEED)),
    "HistGradientBoosting": (
        HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
        HistGradientBoostingClassifier(random_state=SEED)),
    "XGBoost": (make_xgb(pos_weight), make_xgb(1)),
}
imb_rows = []
for name, (weighted, smoted) in pairs.items():
    weighted.fit(X_train, y_train)
    smoted.fit(X_smote, y_smote)
    imb_rows.append([name,
                     average_precision_score(y_test, weighted.predict_proba(X_test)[:, 1]),
                     average_precision_score(y_test, smoted.predict_proba(X_test)[:, 1])])
imb_table = pd.DataFrame(imb_rows, columns=["model", "class weights", "SMOTE"]).set_index("model")
print(imb_table.round(4))


# =============================================================================
# 5. MODEL SUMMARY
# =============================================================================
header("5. MODEL SUMMARY")


def total_cost(p, actual, threshold):
    flagged = p >= threshold
    return COST_FN * ((~flagged) & (actual == 1)).sum() + COST_FP * (flagged & (actual == 0)).sum()


thresholds = np.linspace(0.02, 0.98, 97)
summary = []
for name in fitted:
    pv, pt = val_pred[name], test_pred[name]
    t = thresholds[int(np.argmin([total_cost(pv, y_val.values, th) for th in thresholds]))]
    flagged = pt >= t
    summary.append([name, settings[name], average_precision_score(y_val, pv),
                    roc_auc_score(y_test, pt), average_precision_score(y_test, pt),
                    recall_score(y_test, flagged), precision_score(y_test, flagged),
                    total_cost(pt, y_test.values, t)])
summary = pd.DataFrame(summary, columns=["model", "setting", "val PR-AUC", "test ROC-AUC", "test PR-AUC",
                                         "recall", "precision", "test cost"]).set_index("model")
summary = summary.sort_values("val PR-AUC", ascending=False)
print("Threshold for recall/precision/cost picked on validation at 5:1 cost.")
print("Cost if every applicant is treated as low risk:", COST_FN * y_test.sum())
print("Dummy model ('nobody has diabetes'): accuracy %.3f, ROC-AUC 0.5, PR-AUC %.3f" % (1 - y_test.mean(), y_test.mean()))
print(summary.round(3).to_string())

best = summary.index[0]
print("\nBest model on validation PR-AUC:", best)


# =============================================================================
# 6. RESULTS FOR THE BEST MODEL
# =============================================================================
header("6. RESULTS")

best_model = fitted[best]
p_val, p_test = val_pred[best], test_pred[best]
print("%s | test ROC-AUC %.3f | test PR-AUC %.3f | base rate %.3f"
      % (best, roc_auc_score(y_test, p_test), average_precision_score(y_test, p_test), y_test.mean()))

fig, ax = plt.subplots(figsize=(5.5, 5))
for name in ["Logistic regression", "Decision tree (pruned)", "Random forest", best]:
    fpr, tpr, _ = roc_curve(y_test, test_pred[name])
    ax.plot(fpr, tpr, label="%s (%.3f)" % (name, roc_auc_score(y_test, test_pred[name])))
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("false positive rate")
ax.set_ylabel("true positive rate")
ax.set_title("ROC curves on the test set")
ax.legend(fontsize=8)
save(fig, "03_roc.png")

# 6.1 Operating point at the assumed 5:1 cost
t_star = thresholds[int(np.argmin([total_cost(p_val, y_val.values, t) for t in thresholds]))]
flagged = p_test >= t_star
print("\nOperating point (threshold %.2f chosen on validation):" % t_star)
print("Flags %.1f%% of applicants | recall %.1f%% | precision %.1f%%"
      % (flagged.mean() * 100, recall_score(y_test, flagged) * 100, precision_score(y_test, flagged) * 100))
print("Assumed cost %d vs %d if nobody is flagged"
      % (total_cost(p_test, y_test.values, t_star), COST_FN * y_test.sum()))

# 6.2 Calibration and risk tiers
iso = IsotonicRegression(out_of_bounds="clip").fit(p_val, y_val)
p_cal = iso.predict(p_test)
print("\nMean predicted risk: raw %.3f | calibrated %.3f | actual %.3f" % (p_test.mean(), p_cal.mean(), y_test.mean()))
tier = pd.cut(p_cal, [-1, 0.10, 0.30, 2], labels=["Low (<10%)", "Medium (10-30%)", "High (30%+)"])
tiers = pd.DataFrame({"tier": tier, "y": y_test.values}).groupby("tier", observed=True)["y"].agg(["size", "mean"])
tiers["share of people %"] = tiers["size"] / len(y_test) * 100
tiers["actual diabetes %"] = tiers["mean"] * 100
tiers["share of all diabetics %"] = tiers["size"] * tiers["mean"] / y_test.sum() * 100
print("Risk tiers on the test set:")
print(tiers.drop(columns="mean").round(1))

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(tiers.index.astype(str), tiers["actual diabetes %"], color=[BLUE, GREY, ORANGE])
ax.set_ylabel("actual diabetes %")
ax.set_title("Actual diabetes rate by risk tier (test set)")
save(fig, "04_tiers.png")

# 6.3 Which questions the model relies on (validation data, so test stays clean)
importance = permutation_importance(best_model, X_val, y_val, scoring="average_precision",
                                    n_repeats=5, random_state=SEED, n_jobs=-1).importances_mean
importance = pd.Series(importance, index=feats).sort_values(ascending=False)
print("\nPermutation importance (drop in validation PR-AUC):")
print(importance.round(4).to_string())

fig, ax = plt.subplots(figsize=(7, 5))
importance.head(10).iloc[::-1].plot.barh(ax=ax, color=BLUE)
ax.set_title("Permutation importance, top 10")
save(fig, "05_importance.png")

# 6.4 Short-form questionnaires: the best model refit on fewer questions
forms = {
    "4 questions: BP, cholesterol, BMI, age": ["HighBP", "HighChol", "BMI", "Age"],
    "5 questions: + general health": ["HighBP", "HighChol", "BMI", "Age", "GenHlth"],
    "All 21 questions": feats,
}
print("\nShort-form questionnaires (test ROC-AUC):")
for name, cols in forms.items():
    m = clone(best_model).fit(X_train[cols], y_train)
    print("  %-40s %.3f" % (name, roc_auc_score(y_test, m.predict_proba(X_test[cols])[:, 1])))

print("\nDone. Charts saved in the figures/ folder.")
