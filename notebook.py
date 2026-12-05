# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "shap==0.49.1",
# ]
# ///
# MAGIC %md
# MAGIC # The Harbor group's list
# MAGIC Follow CHALLENGE.md. These headings are a starting point; implement and check each stage yourself.
# MAGIC
# MAGIC Use the assigned serverless Python 3.12 environment. It supplies Spark, MLflow and scikit-learn.
# MAGIC Check the runtime, install SHAP, then restart Python before setup.

# COMMAND ----------

import sys

if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Select the assigned serverless Python 3.12 environment, then rerun. Current: {sys.version}")

# COMMAND ----------

# MAGIC %pip install shap==0.49.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Given browser setup
import hashlib
from pathlib import Path

INPUT_SCHEMA = "training.to6_challenge4_inputs"
CLOSED_TABLE = f"{INPUT_SCHEMA}.closed_returns"
NEW_TABLE = f"{INPUT_SCHEMA}.new_returns"
workspace_user = spark.sql("SELECT current_user() AS username").first()["username"]
EXPERIMENT = f"/Users/{workspace_user}/week-04-challenge"  # your MLflow experiment for this task
OUTPUT_SCHEMA = "training.to6_c4_" + hashlib.sha256(workspace_user.encode("utf-8")).hexdigest()[:12]  # if you save tables
# This notebook's own folder, found when the cell runs: no path is typed into this file, so none is pushed.
_notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
TASK_ROOT = Path("/Workspace" + _notebook_path).parent
OUTPUTS = TASK_ROOT / "outputs"  # your exports go here
print({"closed": CLOSED_TABLE, "new": NEW_TABLE, "output_schema": OUTPUT_SCHEMA,
       "outputs": "outputs/ beside this notebook"})

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT COUNT(*) FROM training.to6_challenge4_inputs.new_returns

# COMMAND ----------

from pathlib import Path
import json

# This notebook's own folder, found when the cell runs: no path is typed, so none is saved.
notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
task_root = Path("/Workspace" + notebook_path).parent
assert (task_root / "CHALLENGE.md").is_file(), "Check the Git folder path"
practice_result = spark.sql("SELECT 1 AS connection_check").first().asDict()
assert practice_result == {"connection_check": 1}
(task_root / "outputs").mkdir(exist_ok=True)
(task_root / "outputs/connection-practice.json").write_text(
    json.dumps(practice_result) + "\n", encoding="utf-8"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------

# DBTITLE 1,1. Label counts and majority-class baseline
from pyspark.sql import functions as F
import pandas as pd

# Pin the input versions (Catalog Explorer > History) so every rerun reads the same rows.
CLOSED_VERSION = 34
NEW_VERSION = 13
closed = spark.read.option("versionAsOf", CLOSED_VERSION).table(CLOSED_TABLE)
new = spark.read.option("versionAsOf", NEW_VERSION).table(NEW_TABLE)

# Basic integrity checks on the extract.
assert closed.count() == closed.select("return_id").distinct().count(), "duplicate return_id in closed_returns"
assert new.count() == new.select("return_id").distinct().count(), "duplicate return_id in new_returns"
allowed = {"change", "no change", None}
seen = {r[0] for r in closed.select("exam_result").distinct().collect()}
assert seen <= allowed, f"unexpected exam_result values: {seen - allowed}"

# The label: the group's recorded result of a CLOSED examination. Rule 4: empty = not closed = neither outcome.
label_counts = (
    closed.withColumn("exam_result", F.coalesce("exam_result", F.lit("(empty: not closed)")))
    .groupBy("tax_year").pivot("exam_result", ["change", "no change", "(empty: not closed)"]).count()
    .fillna(0).orderBy("tax_year").toPandas()
)
label_counts["closed (eligible)"] = label_counts["change"] + label_counts["no change"]
label_counts["change rate among closed"] = (label_counts["change"] / label_counts["closed (eligible)"]).round(4)
display(label_counts)

# Eligible rows only: label 1 = change, 0 = no change.
eligible = closed.filter(F.col("exam_result").isNotNull()).withColumn(
    "label", (F.col("exam_result") == "change").cast("int"))
train_years, holdout_year = [2020, 2021, 2022], 2023
train_lbl = eligible.filter(F.col("tax_year").isin(train_years))
hold_lbl = eligible.filter(F.col("tax_year") == holdout_year)

# Majority class is LEARNED on 2020-2022 only (rule 5), then MEASURED on the 2023 closed returns.
train_counts = {r["label"]: r["count"] for r in train_lbl.groupBy("label").count().collect()}
majority_label = max(train_counts, key=train_counts.get)
hold_n = hold_lbl.count()
hold_correct = hold_lbl.filter(F.col("label") == majority_label).count()
BASELINE_ACCURACY = hold_correct / hold_n

baseline_check = pd.DataFrame([
    {"step": "learn majority class", "tax_years": "2020-2022", "eligible_rows": sum(train_counts.values()),
     "change": train_counts.get(1, 0), "no_change": train_counts.get(0, 0),
     "result": "majority = " + ("change" if majority_label == 1 else "no change")},
    {"step": "measure baseline accuracy", "tax_years": "2023", "eligible_rows": hold_n,
     "change": hold_n - hold_correct if majority_label == 0 else hold_correct,
     "no_change": hold_correct if majority_label == 0 else hold_n - hold_correct,
     "result": f"accuracy = {hold_correct}/{hold_n} = {BASELINE_ACCURACY:.4f}"},
])
display(baseline_check)
print(f"Every candidate must beat accuracy {BASELINE_ACCURACY:.4f} on the {hold_n} closed 2023 returns "
      f"(always predicting '{'change' if majority_label else 'no change'}').")
print("new_returns rows:", new.count(), "| tax years:", [r[0] for r in new.select('tax_year').distinct().collect()])

# COMMAND ----------

# DBTITLE 1,1. Findings: label and baseline
# MAGIC %md
# MAGIC ### What the label records
# MAGIC `exam_result` is the Harbor group's recorded result of a **closed** examination of the return, written to its case records when the examination closes: `change` (the examination changed the tax) or `no change` (it closed with the tax as filed). The model predicts `change` (label 1) vs `no change` (label 0). An empty `exam_result` means the examination had not closed when the extract was made, so it is neither outcome (rule 4): those rows are excluded from training and judging, never treated as `no change`.
# MAGIC
# MAGIC ### Label counts before training (input `closed_returns` pinned at version 34, `new_returns` at version 13)
# MAGIC
# MAGIC | tax_year | change | no change | empty (not closed) | closed (eligible) | change rate |
# MAGIC |---|---|---|---|---|---|
# MAGIC | 2020 | 62 | 588 | 50 | 650 | 9.5% |
# MAGIC | 2021 | 77 | 573 | 50 | 650 | 11.8% |
# MAGIC | 2022 | 53 | 647 | 50 | 700 | 7.6% |
# MAGIC | 2023 | 95 | 905 | 60 | 1000 | 9.5% |
# MAGIC
# MAGIC Training years 2020-2022: 2,000 closed returns (192 change, 1,808 no change). The classes are imbalanced (about 1 in 10 is a change), so accuracy alone flatters a model that never flags anything. `new_returns` holds 500 returns, all tax year 2024, with no result.
# MAGIC
# MAGIC ### The accuracy every candidate must beat
# MAGIC The majority class, learned on the 2020-2022 closed returns only, is `no change`. Always predicting `no change` on the **1,000 closed 2023 returns** (the 60 unclosed 2023 returns excluded) is right 905 times: **baseline accuracy = 905 / 1,000 = 0.905**. Each candidate is judged on the same 1,000 returns and must exceed 0.905; because that baseline catches none of the 95 changes, candidates are also compared on precision and recall of `change` (outcome 4).

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Choose what the model may learn from
# MAGIC See CHALLENGE.md, outcome 2, and rules 1 to 3.

# COMMAND ----------

# DBTITLE 1,2. Feature selection and withholding indicator
from pyspark.sql import functions as F
import pandas as pd

# ── Feature selection ─────────────────────────────────────────────────────────
# Rule 1: only fields known BEFORE a return is scored.
# Rule 2: no filer-identifying fields (no filer_zip).
# Rule 3: synthetic_group is never a feature.
# posted_adjustment_amt: written only when an examination CLOSES → not available at scoring time (rule 1 leakage). Excluded.
# return_id: row identifier. tax_year: constant on new_returns (all 2024). exam_result: the label.

FEATURES = [
    "wages_amt",              # wages, Form 1040, when filed
    "wages_prior_year_amt",   # wages from prior-year Form 1040, before this return is filed
    "agi_amt",                # adjusted gross income, Form 1040, when filed
    "deduction_amt",          # standard or itemized deduction, Form 1040, when filed
    "total_tax_amt",          # total tax, Form 1040, when filed
    "withholding_amt",        # withholding, Form 1040, when filed  [null = no amount in extract, not zero]
    "prior_year_amended",     # 1 if prior year's return was amended, group filing records, before this return is filed
]

# ── Handle withholding_amt: preserve the missing/zero distinction ─────────────
# CHALLENGE.md: withholding_amt is "empty where the extract holds no amount."
# Null ≠ zero withholding.  Add an indicator, then fill null → 0.0.
def prepare_features(df):
    return (
        df
        .withColumn("withholding_missing",
                    F.when(F.col("withholding_amt").isNull(), F.lit(1)).otherwise(F.lit(0)))
        .withColumn("withholding_amt",
                    F.coalesce(F.col("withholding_amt"), F.lit(0.0)))
    )

FEATURE_COLS = FEATURES + ["withholding_missing"]

train_feat = prepare_features(train_lbl)   # closed, 2020-2022, label present
hold_feat  = prepare_features(hold_lbl)    # closed, 2023,      label present
new_feat   = prepare_features(new)         # all 2024 new returns

# ── Check for unexpected nulls after preparation ──────────────────────────────
for name, df in [("train", train_feat), ("hold", hold_feat), ("new_2024", new_feat)]:
    null_counts = {c: df.filter(F.col(c).isNull()).count() for c in FEATURE_COLS}
    remaining = {c: n for c, n in null_counts.items() if n > 0}
    if remaining:
        print(f"WARNING – nulls in {name} after preparation: {remaining}")
    else:
        print(f"{name}: no nulls in FEATURE_COLS after preparation.")

# ── Build pandas DataFrames for sklearn ──────────────────────────────────────
X_train = train_feat.select(FEATURE_COLS).toPandas()
y_train = train_feat.select("label").toPandas().squeeze()

X_hold  = hold_feat.select(FEATURE_COLS).toPandas()
y_hold  = hold_feat.select("label").toPandas().squeeze()

X_2024  = new_feat.select(["return_id"] + FEATURE_COLS).toPandas().set_index("return_id")

print(f"\nX_train {X_train.shape}  |  X_hold {X_hold.shape}  |  X_2024 {X_2024.shape}")
print(f"y_train change rate: {y_train.mean():.4f}  ({int(y_train.sum())}/{len(y_train)})")
print(f"y_hold  change rate: {y_hold.mean():.4f}  ({int(y_hold.sum())}/{len(y_hold)})")
print(f"withholding_missing counts (train): {X_train['withholding_missing'].value_counts().to_dict()}")
print(f"withholding_missing counts (2024):  {X_2024['withholding_missing'].value_counts().to_dict()}")

# COMMAND ----------

# DBTITLE 1,2. Findings: feature choices
# MAGIC %md
# MAGIC ### 2. Feature choices
# MAGIC
# MAGIC **Kept columns (8 features after preparation)**
# MAGIC
# MAGIC | Feature | Source field | Reason | Timing |
# MAGIC |---|---|---|---|
# MAGIC | `wages_amt` | Form 1040 body | Wages are a primary income indicator; unusual levels relative to other amounts can flag a return | When filed |
# MAGIC | `wages_prior_year_amt` | Prior-year Form 1040 body | Year-over-year wage change can signal unusual patterns not visible from a single year | Before this year's return is filed |
# MAGIC | `agi_amt` | Form 1040 body | AGI summarises the return's overall income position after above-the-line adjustments | When filed |
# MAGIC | `deduction_amt` | Form 1040 body | Deduction size relative to income is a standard return-risk indicator | When filed |
# MAGIC | `total_tax_amt` | Form 1040 body | Total tax reflects the computed liability after all credits and deductions | When filed |
# MAGIC | `withholding_amt` | Form 1040 body | Withholding relative to tax owed can flag under- or over-reporting; null filled to 0.0 after adding indicator | When filed |
# MAGIC | `withholding_missing` | Derived from `withholding_amt` | Records that a null is an absent amount, not zero withholding, so the model treats the two differently | Derived at preparation time |
# MAGIC | `prior_year_amended` | Group filing records | A prior-year amendment signals the filer's history already attracted attention | Before this year's return is filed |
# MAGIC
# MAGIC **Timing check (rule 1):** every feature above exists before a new return is scored. `posted_adjustment_amt` is excluded because it is written only when an examination closes — it records the outcome the model is trying to predict, not something observable at scoring time.
# MAGIC
# MAGIC **Columns left out (one line):** `return_id` (identifier), `tax_year` (constant on new returns), `filer_zip` (rule 2: identifies where the filer lives), `posted_adjustment_amt` (rule 1: post-examination leakage), `synthetic_group` (rule 3: for group-fairness question only), `exam_result` (the label).
# MAGIC
# MAGIC **Empty amounts:** `withholding_amt` is the only field CHALLENGE.md marks as "empty where the extract holds no amount." A null means the extract held no amount; a zero means nothing was withheld — two different facts. `withholding_missing` captures the distinction (157 of 2,000 training returns; 49 of 500 new returns), and `withholding_amt` is then filled with 0.0 so scikit-learn can read every row.

# COMMAND ----------

# DBTITLE 1,1-2. Export outcome 1 and 2 results to outputs/
# Write the results of outcomes 1 and 2 from this execution to outputs/ (small, made-up data only).
OUTPUTS.mkdir(exist_ok=True)

# Outcome 1: label counts per tax year and the baseline check table.
label_counts.to_csv(OUTPUTS / "label_counts.csv", index=False)
baseline_check.to_csv(OUTPUTS / "baseline_check.csv", index=False)

# Outcome 2: the features kept and the prepared feature tables' shape, label rate and withholding indicator.
feature_check = pd.DataFrame([
    {"dataset": name, "rows": len(X), "n_features": X.shape[1], "features": ",".join(X.columns),
     "nulls_after_preparation": int(X.isna().sum().sum()),
     "withholding_missing_1": int((X["withholding_missing"] == 1).sum()),
     "withholding_missing_0": int((X["withholding_missing"] == 0).sum()),
     "change": int(y.sum()) if y is not None else None,
     "change_rate": round(float(y.mean()), 4) if y is not None else None}
    for name, X, y in [("train 2020-2022", X_train, y_train), ("holdout 2023", X_hold, y_hold), ("new 2024", X_2024, None)]
])
feature_check.to_csv(OUTPUTS / "feature_check.csv", index=False)

for f in ("label_counts.csv", "baseline_check.csv", "feature_check.csv"):
    print(f"Wrote {OUTPUTS / f}: {len(pd.read_csv(OUTPUTS / f))} rows")
display(feature_check)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------

# DBTITLE 1,3. Train and log two candidates
import math
import logging
import numpy as np
import mlflow
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, accuracy_score, roc_auc_score

SEED = 42
CAPACITY_PER_100 = 4
# Serverless cannot resolve MLflow's optional notebook-context tags; the run is logged anyway, so silence that warning.
logging.getLogger("mlflow.tracking.context.registry").setLevel(logging.ERROR)
mlflow.set_experiment(EXPERIMENT)

# Fixed row order (by return_id) so every rerun fits and scores identical data.
train_pdf = train_feat.select(["return_id", "label"] + FEATURE_COLS).toPandas().sort_values("return_id").reset_index(drop=True)
hold_pdf = hold_feat.select(["return_id", "label"] + FEATURE_COLS).toPandas().sort_values("return_id").reset_index(drop=True)
Xtr, ytr = train_pdf[FEATURE_COLS], train_pdf["label"].astype(int)   # 2020-2022 only (rule 5)
Xho, yho = hold_pdf[FEATURE_COLS], hold_pdf["label"].astype(int)     # 2023 closed: judged only, never fitted


def capacity_flags(return_ids, scores, per_100=CAPACITY_PER_100):
    """Rule 7: flag at most per_100 of every 100 scored. Order by score desc; ties at the cut by return_id asc."""
    k = math.floor(len(scores) * per_100 / 100)
    order = pd.DataFrame({"return_id": np.asarray(return_ids), "score": np.asarray(scores)}) \
        .sort_values(["score", "return_id"], ascending=[False, True], kind="mergesort")
    cut = order["score"].iloc[k - 1]                       # capacity threshold = score of the k-th return
    chosen = set(order["return_id"].iloc[:k])
    flags = np.array([1 if r in chosen else 0 for r in return_ids])
    info = {"batch_size": len(scores), "capacity": k, "capacity_threshold_score": float(cut),
            "n_above_cut": int((np.asarray(scores) > cut).sum()),
            "n_equal_cut": int((np.asarray(scores) == cut).sum()), "n_flagged": int(flags.sum())}
    return flags, info


# Two candidates of different model types (rule 6). Balanced class weights because change is ~9.6%.
candidates = {
    "logreg_balanced": Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)),
    ]),
    "tree_depth4_balanced": DecisionTreeClassifier(max_depth=4, min_samples_leaf=20,
                                                   class_weight="balanced", random_state=SEED),
}

fitted, hold_scores, hold_flags, run_ids, summary = {}, {}, {}, {}, []
for name, est in candidates.items():
    with mlflow.start_run(run_name=name) as run:
        est.fit(Xtr, ytr)
        score = est.predict_proba(Xho)[:, 1]
        flags, info = capacity_flags(hold_pdf["return_id"].values, score)
        tn, fp, fn, tp = confusion_matrix(yho, flags, labels=[0, 1]).ravel()
        inner = est.named_steps["model"] if isinstance(est, Pipeline) else est
        mlflow.log_params({
            "model_type": type(inner).__name__,
            **{f"model.{k}": v for k, v in inner.get_params().items() if k in
               ("C", "max_iter", "max_depth", "min_samples_leaf", "class_weight", "random_state")},
            "features": ",".join(FEATURE_COLS),
            "split.train_years": "2020-2022", "split.eval_year": "2023",
            "split.train_rows": len(Xtr), "split.eval_rows": len(Xho),
            "input.closed_version": CLOSED_VERSION, "input.new_version": NEW_VERSION,
            "measure.policy": f"top {CAPACITY_PER_100} per 100 by score; ties by return_id asc",
            "sklearn_version": sklearn.__version__,
        })
        metrics = {"tn": tn, "fp": fp, "fn": fn, "tp": tp,
                   "precision": precision_score(yho, flags, zero_division=0),
                   "recall": recall_score(yho, flags, zero_division=0),
                   "accuracy": accuracy_score(yho, flags), "baseline_accuracy": BASELINE_ACCURACY,
                   "roc_auc": roc_auc_score(yho, score),
                   **{k: v for k, v in info.items() if k != "batch_size"}}
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        run_ids[name] = run.info.run_id
    fitted[name], hold_scores[name], hold_flags[name] = est, score, flags
    summary.append({"run_name": name, "run_id": run.info.run_id, **info})

# Sanity: flags never exceed capacity, and confusion counts cover every eligible 2023 return.
for name in candidates:
    assert hold_flags[name].sum() <= math.floor(len(yho) * CAPACITY_PER_100 / 100)
display(pd.DataFrame(summary))
print("Run IDs from this execution:", run_ids)

# COMMAND ----------

# Given: export just this execution's two MLflow runs. Call after both are finished.
import mlflow
import pandas as pd


def export_candidate_runs(first_run_id, second_run_id):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None or first_run_id == second_run_id:
        raise ValueError("Use two distinct finished runs from this experiment.")
    rows = []
    for run_id in (first_run_id, second_run_id):
        run = mlflow.get_run(run_id)
        if run.info.status != "FINISHED" or run.info.experiment_id != experiment.experiment_id:
            raise ValueError("A candidate run is unfinished or belongs to another experiment.")
        row = {"run_id": run_id, "run_name": run.data.tags.get("mlflow.runName")}
        row.update({f"params.{k}": v for k, v in run.data.params.items()})
        row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
        rows.append(row)
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "runs.csv", index=False)

# COMMAND ----------

# DBTITLE 1,3. Export runs and compare from MLflow
# Write outputs/runs.csv from this execution's two runs, then compare the candidates from what MLflow recorded.
export_candidate_runs(run_ids["logreg_balanced"], run_ids["tree_depth4_balanced"])
runs_csv = pd.read_csv(OUTPUTS / "runs.csv")

required = [f"metrics.{m}" for m in ("tn", "fp", "fn", "tp", "precision", "recall")]
assert set(runs_csv["run_id"]) == set(run_ids.values()), "runs.csv does not hold this execution's runs"
assert all(c in runs_csv.columns for c in required), "a required metric is missing"
assert not runs_csv.astype(str).apply(lambda s: s.str.contains(workspace_user, regex=False)).any().any(), "user name leaked"

compare = runs_csv[["run_name", "run_id", "params.model_type"] + required +
                   ["metrics.accuracy", "metrics.baseline_accuracy", "metrics.roc_auc",
                    "metrics.capacity_threshold_score", "metrics.n_above_cut", "metrics.n_equal_cut", "metrics.n_flagged"]].copy()
compare["beats_baseline_accuracy"] = compare["metrics.accuracy"] > compare["metrics.baseline_accuracy"]
display(compare)
print(f"Wrote {OUTPUTS / 'runs.csv'}: {len(runs_csv)} rows, {runs_csv.shape[1]} columns")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# DBTITLE 1,4. Confusion counts, threshold choice, 2024 list and exports
# ── 4a. Each candidate's right and wrong predictions on the eligible 2023 returns (final flags from section 3) ──
conf_rows = []
for name in candidates:
    f, y = hold_flags[name], yho.values
    tp = int(((f == 1) & (y == 1)).sum()); fp = int(((f == 1) & (y == 0)).sum())
    fn = int(((f == 0) & (y == 1)).sum()); tn = int(((f == 0) & (y == 0)).sum())
    conf_rows.append({"candidate": name, "run_id": run_ids[name], "scored": len(y), "flagged": int(f.sum()),
                      "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                      "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn),
                      "roc_auc": roc_auc_score(yho, hold_scores[name])})
confusion_2023 = pd.DataFrame(conf_rows)
# Cross-check against what MLflow recorded for the same runs.
for _, r in confusion_2023.iterrows():
    m = runs_csv.set_index("run_name").loc[r["candidate"]]
    assert all(int(m[f"metrics.{k}"]) == r[k] for k in ("tp", "fp", "fn", "tn")), "notebook and MLflow disagree"
display(confusion_2023)

# ── 4b. How a stricter (shorter) cutoff would change the errors, on 2023 (evidence for the threshold choice) ──
k_cap = math.floor(len(yho) * CAPACITY_PER_100 / 100)
sweep = []
for name in candidates:
    s, rid = hold_scores[name], hold_pdf["return_id"].values
    order = np.lexsort((rid, -s))                      # score desc, ties by return_id asc (same rule as capacity_flags)
    for k in range(5, k_cap + 1, 5):
        sel = np.zeros(len(s), int); sel[order[:k]] = 1
        tp = int(((sel == 1) & (yho.values == 1)).sum())
        sweep.append({"candidate": name, "list_length": k, "cut_score": float(s[order[k - 1]]),
                      "tp": tp, "fp": k - tp, "fn": int(yho.sum()) - tp,
                      "precision": tp / k, "recall": tp / int(yho.sum())})
cutoff_sweep = pd.DataFrame(sweep)
display(cutoff_sweep)

# ── 4c. Decision (see the markdown cell below): a missed change costs this group more, so use the full capacity ──
CHOSEN = "logreg_balanced"
chosen_model, chosen_run_id = fitted[CHOSEN], run_ids[CHOSEN]

# ── 4d. Score the 2024 returns with the chosen candidate and read the list at capacity (rule 7) ──
new_pdf = X_2024[FEATURE_COLS].sort_index()            # indexed by return_id; fixed order
score_2024 = chosen_model.predict_proba(new_pdf)[:, 1]
flags_2024, info_2024 = capacity_flags(new_pdf.index.values, score_2024)
new_list = (pd.DataFrame({"return_id": new_pdf.index.values, "change_score": score_2024, "selected": flags_2024})
            .sort_values(["change_score", "return_id"], ascending=[False, True], kind="mergesort")
            .reset_index(drop=True))
assert len(new_list) == 500 and new_list["selected"].sum() == info_2024["capacity"] == 20
assert new_list["selected"].iloc[:20].all() and not new_list["selected"].iloc[20:].any()

# ── 4e. Check table: batch size, capacity cutoff, strictly above, equal, actually flagged ──
hold_info = {name: capacity_flags(hold_pdf["return_id"].values, hold_scores[name])[1] for name in candidates}
check_table = pd.DataFrame(
    [{"batch": f"2023 holdout ({n})", "run_id": run_ids[n], **hold_info[n],
      "n_flagged_from_export": int(hold_flags[n].sum())} for n in candidates] +
    [{"batch": f"2024 new ({CHOSEN})", "run_id": chosen_run_id, **info_2024,
      "n_flagged_from_export": int(new_list["selected"].sum())}])
display(check_table)

# ── 4f. Exports, written straight from the arrays used to evaluate and serve, at full precision ──
holdout_predictions = pd.concat([
    pd.DataFrame({"run_id": run_ids[n], "return_id": hold_pdf["return_id"].values,
                  "change_score": hold_scores[n], "selected": hold_flags[n].astype(int),
                  "actual_change": yho.values.astype(int)}) for n in candidates], ignore_index=True)
holdout_predictions.to_csv(OUTPUTS / "holdout_predictions.csv", index=False, float_format="%.17g")
new_list.to_csv(OUTPUTS / "new_returns_list.csv", index=False, float_format="%.17g")
check_table.to_csv(OUTPUTS / "capacity_check.csv", index=False)
confusion_2023.to_csv(OUTPUTS / "confusion_2023.csv", index=False)
cutoff_sweep.to_csv(OUTPUTS / "cutoff_sweep_2023.csv", index=False)

# Re-read the holdout export and recompute the counts from it, by run_id.
hp = pd.read_csv(OUTPUTS / "holdout_predictions.csv")
for n in candidates:
    d = hp[hp.run_id == run_ids[n]]
    assert len(d) == 1000 and d.selected.sum() == 40
    assert int(((d.selected == 1) & (d.actual_change == 1)).sum()) == int(confusion_2023.set_index("candidate").loc[n, "tp"])
print(f"Chosen: {CHOSEN}  run_id={chosen_run_id}")
print(f"2024 list: {int(new_list.selected.sum())} of {len(new_list)} returns; capacity cut score {info_2024['capacity_threshold_score']:.6f}")
display(new_list[new_list.selected == 1])

# COMMAND ----------

# DBTITLE 1,4. Findings: which error costs more, and the list
# MAGIC %md
# MAGIC ### 4. Which error costs this group more, and the list
# MAGIC
# MAGIC **Draft for you to rewrite in your own words (the challenge asks that this reason be yours):**
# MAGIC
# MAGIC *For Harbor, a missed change costs more than a no-change examination: its examiner hours are already set at 4 returns per 100, so filling that capacity spends no extra hours, while a return that would have changed and is never opened leaves the tax as filed for good and counts as a miss in the director's yearly report. A no-change exam costs a bounded six hours and some letters.*
# MAGIC
# MAGIC **What that sentence points to.** Use the full capacity, not a shorter list. On 2023 (1,000 closed returns, 95 with a change, capacity 40), both candidates get the same results at the capacity cut: TP 20, FP 20, FN 75, TN 885, precision 0.50, recall 0.21. A shorter list never lowers FN. It only moves returns from the list into the missed group (for logreg, 15 returns gives FN 85 against 75), which is the error we weigh more. See `cutoff_sweep`.
# MAGIC
# MAGIC **Candidate.** `logreg_balanced`. It ties the tree at the cut, ranks better across all returns (ROC AUC 0.80 vs 0.76), and its cut is clean: 39 returns sit above the capacity score and 1 sits at it. The tree has 16 returns tied at its cut, so a tie rule would choose a quarter of its list rather than the model.
# MAGIC
# MAGIC **Threshold and ties.** The threshold is the score of the 20th of the 500 returns in 2024 (the 40th of 1,000 in 2023). Returns are ordered by score, highest first. When returns share the score at the cut, the lower `return_id` is listed first, so the list never goes over capacity. If returns tie at the cut, the group can choose between them by hand. The rule only fixes the order.
# MAGIC
# MAGIC A score only says which return an examiner opens first. Whether anyone opens it, and whether it is examined, is the examiner's decision.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Make the list defensible
# MAGIC See CHALLENGE.md, outcome 5, and rules 3 and 8.
# MAGIC The given cell below shows each feature’s contribution for one return, for either model type: call
# MAGIC `pushes(model, X_train, X_return)` with your chosen model (or its pipeline), the training rows
# MAGIC it learned from, and a one-row table for the return. Read the unit it prints before you
# MAGIC write a number: a logistic regression's pushes are in log-odds, a tree's in score.
# MAGIC
# MAGIC For example, if your 2024 feature table is indexed by return ID, take the top return
# MAGIC from your final list and pass `X_2024.loc[[top_return_id], X_train.columns]` as the one-row
# MAGIC input. Use the same feature columns and order as during training.
# MAGIC
# MAGIC SHAP comes from the `%pip install shap` cell at the top. Each call prints a line that starts
# MAGIC "Background dataset has … Subsampling to 100": it is normal.

# COMMAND ----------

# Given: each feature's push on one return's output, from SHAP, for a logistic regression or a tree.
import pandas as pd

try:
    import shap
except ImportError:
    raise ImportError("Run the pinned %pip install cell at the top, then the restartPython cell. "
                      "Rerun setup and your model cells before this cell.")


def pushes(model, X_train: pd.DataFrame, X_return: pd.DataFrame, *, change_label=None) -> pd.DataFrame:
    """How far each feature moved X_return's output from that of a return with average values.

    model: a fitted LogisticRegression or DecisionTreeClassifier, or a Pipeline ending in one.
    X_train: the training features. X_return: one row with the same columns in the same order.
    A pipeline must preserve the feature names and order (for example, a StandardScaler).
    For a different label encoding, pass the fitted class that means change as change_label.
    """
    if len(X_return) != 1 or not X_return.columns.equals(X_train.columns):
        raise ValueError("Supply one return with the training features in the same order.")
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    classes = list(estimator.classes_)
    if change_label is None:
        change_label = "change" if "change" in classes else 1
    if len(classes) != 2 or change_label not in classes:
        raise ValueError("Supply a binary classifier and set change_label to the class that means change.")
    change_index = classes.index(change_label)

    background, row = X_train, X_return
    if steps and len(steps) > 1:
        preprocessing = model[:-1]
        if (not hasattr(preprocessing, "get_feature_names_out")
                or list(preprocessing.get_feature_names_out()) != list(X_train.columns)):
            raise ValueError("For transformed features, call pushes with the final estimator and the "
                             "transformed training and return DataFrames, labelled with their output features.")
        background = preprocessing.transform(X_train)
        row = preprocessing.transform(X_return)

    if hasattr(estimator, "coef_"):
        # Binary logistic coefficients explain classes_[1]; the other class has opposite log-odds.
        values, unit = shap.LinearExplainer(estimator, background).shap_values(row), "log-odds"
        if change_index == 0:
            values = -values
    else:
        values, unit = shap.TreeExplainer(estimator, background).shap_values(row), "score"
        if isinstance(values, list):
            values = values[change_index]
        else:
            values = values[..., change_index]
    table = pd.DataFrame({"feature": list(X_train.columns), "value": X_return.iloc[0].tolist(),
                          "push": [round(float(v), 3) for v in values[0]]})
    print(f"Pushes in {unit}, largest first. A push is evidence of what moved the score, never a finding.")
    return table.reindex(table["push"].abs().sort_values(ascending=False).index).reset_index(drop=True)

# COMMAND ----------

# DBTITLE 1,5. Top-return pushes and group selection rates on 2023
# ── 5a. What moved the score of the return at the top of the 2024 list (chosen candidate) ──
top_return_id = new_list.loc[0, "return_id"]
assert new_list.loc[0, "selected"] == 1
print(f"Top of the 2024 list: {top_return_id}, score {new_list.loc[0, 'change_score']:.4f} ({CHOSEN}, run {chosen_run_id})")
top_pushes = pushes(chosen_model, Xtr, X_2024.loc[[top_return_id], Xtr.columns])
# Reference: the 2020-2022 training medians, so the explanation can say 'higher/lower than a typical return'.
top_pushes["train_median"] = top_pushes["feature"].map(Xtr.median())
# Check: the pushes add up to the model's log-odds less the reference log-odds.
row_logit = chosen_model.decision_function(X_2024.loc[[top_return_id], Xtr.columns])[0]
print(f"Model log-odds {row_logit:.3f}; sum of pushes {top_pushes['push'].sum():.3f} (difference = reference value)")
display(top_pushes)

# ── 5b. Share of each synthetic group's 2023 returns the chosen candidate's list takes ──
# synthetic_group is joined only here, for the group question (rule 3); it never entered the model.
groups_2023 = hold_feat.select("return_id", "synthetic_group").toPandas()
group_df = pd.DataFrame({"return_id": hold_pdf["return_id"].values,
                         "selected": hold_flags[CHOSEN].astype(int),
                         "actual_change": yho.values.astype(int)}).merge(groups_2023, on="return_id", how="left", validate="1:1")
assert group_df["synthetic_group"].notna().all() and len(group_df) == 1000 and group_df["selected"].sum() == 40

group_rates = (group_df.groupby("synthetic_group")
               .agg(scored=("return_id", "size"), selected=("selected", "sum"),
                    actual_change=("actual_change", "sum"),
                    selected_and_change=("selected", lambda s: int((s & group_df.loc[s.index, "actual_change"]).sum())))
               .reset_index())
group_rates["selection_rate"] = group_rates["selected"] / group_rates["scored"]
group_rates["change_rate"] = group_rates["actual_change"] / group_rates["scored"]
group_rates["precision_in_group"] = group_rates["selected_and_change"] / group_rates["selected"].where(group_rates["selected"] > 0)
group_rates["recall_in_group"] = group_rates["selected_and_change"] / group_rates["actual_change"]
group_rates.insert(0, "run_id", chosen_run_id)
gap_pp = 100 * (group_rates["selection_rate"].max() - group_rates["selection_rate"].min())
print(f"Selection-rate gap (higher minus lower): {gap_pp:.1f} percentage points")
display(group_rates)

# Where each group's scores sit: is the gap driven by the features the model uses?
feat_by_group = (hold_pdf[["return_id"] + FEATURE_COLS].merge(groups_2023, on="return_id")
                 .groupby("synthetic_group")[FEATURE_COLS].median().T)
display(feat_by_group)

top_pushes.to_csv(OUTPUTS / "top_return_pushes.csv", index=False)
group_rates.to_csv(OUTPUTS / "group_selection_2023.csv", index=False)
print("Wrote top_return_pushes.csv and group_selection_2023.csv")

# COMMAND ----------

# DBTITLE 1,5. Findings: top return and the two groups
# MAGIC %md
# MAGIC ### 5. Why the top return is on the list, and how the list falls on groups A and B
# MAGIC
# MAGIC *Draft for you to rewrite in your own words.*
# MAGIC
# MAGIC **Top of the 2024 list: `HN-2024-0429`** (score 0.977, `logreg_balanced`, run `2df82e682340428395067ab654982016`). Pushes are in log-odds; all large pushes point up.
# MAGIC
# MAGIC > Most of this return's score comes from its low reported income: AGI of 19,230 and wages of 16,100, against a typical 63,670 and 55,215 in past returns. A deduction of 48,530 (typical 23,330), no total tax, and an amended return the year before add to that. These amounts only set the order in which an examiner opens the return; they are not a finding about the taxpayer, and the examiner decides whether to open it.
# MAGIC
# MAGIC Smaller pushes: wages on the prior-year return (63,680), +0.07; withholding reported (1,700), almost none. The pushes sum to 4.28 log-odds above the reference value.
# MAGIC
# MAGIC **Groups on the 2023 holdout** (chosen candidate's final flags, the same 1,000 closed returns as outcome 4):
# MAGIC
# MAGIC | Group | Closed returns scored | On list | Share on list | Changes found / on list | Changes found / all changes |
# MAGIC |---|---|---|---|---|---|
# MAGIC | A | 663 | 26 | 3.92% | 16 / 26 (62%) | 16 / 65 (25%) |
# MAGIC | B | 337 | 14 | 4.15% | 4 / 14 (29%) | 4 / 30 (13%) |
# MAGIC
# MAGIC **The gap.** The list takes B's returns at a rate 0.2 percentage points above A's (4.15% vs 3.92%), so the shares are about the same. Outcomes are not: each group has 10 no-change examinations on the list, but that is 10 of B's 307 no-change returns (3.3%) and 10 of A's 598 (1.7%). The list also finds 13% of B's changes and 25% of A's.
# MAGIC
# MAGIC **Why, as far as the data shows.** `synthetic_group` was never a feature. The medians of the features the model uses are close between the groups (for example, AGI 63,400 vs 62,160 and wages 57,430 vs 54,120), and so are their score distributions (medians 0.34 vs 0.37). B's change rate is a little lower (8.9% vs 9.8%). The model ranks B's returns as often as A's, but for B the amounts it learned from separate change from no change less well. This comparison cannot tell Harbor *why*. With only 14 B returns on the list, a difference of 4 against 8 expected changes could also be chance. Before using the list, Harbor should review the 10 B no-change selections and watch the groups' precision over the coming year.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Two tasks: trained model or prompting; the report and the exports
# MAGIC See CHALLENGE.md, outcome 6, and "What to submit and how it is checked".
# MAGIC For each task, write your choice, your reasons and who checks the output in SUBMISSION.md:
# MAGIC - the cover-sheet summary;
# MAGIC - letters about paying over time, each sent to one of three teams.
# MAGIC
# MAGIC Write SUBMISSION.md beside this notebook and the exports under `OUTPUTS`, at the root of your fork's Git folder.

# COMMAND ----------

# DBTITLE 1,6. Findings: trained model or prompting for the two tasks
# MAGIC %md
# MAGIC ### 6. Two tasks: trained model or prompting
# MAGIC
# MAGIC *Draft for you to rewrite in your own words. The challenge says these reasons must be yours, and the trainer may ask you to explain one aloud.*
# MAGIC
# MAGIC For each task I asked the same three questions: what labelled examples Harbor has, what each approach costs to build and run, and what harm a wrong output does. Then I named who catches a wrong output.
# MAGIC
# MAGIC | | Cover-sheet summary | Letters about paying over time |
# MAGIC |---|---|---|
# MAGIC | Labelled data Harbor has | None. No past summaries are marked good or bad. | 6,000 past letters, each marked with the team that answered it (one of 3). |
# MAGIC | Choice | **Prompting** a governed language model, used only to draft | **Trained model** (a text classifier with 3 classes) |
# MAGIC | Cost to build | Low: a prompt, plus a small set of cases examiners review once. Training would first need a labelled set of summaries, which takes examiner hours Harbor doesn't have. | Low: the labels already exist. A simple model such as TF-IDF with logistic regression trains in minutes. |
# MAGIC | Cost to run | A short model call for each case. | Close to zero for about 40 letters a week. Prompting would pay for a model call on every letter and could answer differently on two runs of the same letter. |
# MAGIC | Harm of a wrong output | **High, and it can go unnoticed.** A summary can misstate an amount, leave out a fact, or read like a finding about the taxpayer (rule 8). Once it sits on the cover sheet, it shapes how the case is read. | **Low and recoverable.** The letter waits until the wrong team forwards it. It causes a delay. Nothing is lost and no decision is made. |
# MAGIC | Who checks | **The examiner assigned to the case**, who reads the full file. They correct the draft and approve it before it goes on the cover sheet. The group lead spot-checks a sample. | **The mail room** routes by hand any letter the model is unsure about. **The receiving team** forwards a misrouted letter and records the correct team. The mail-room lead reviews the misroute rate each month. |
# MAGIC
# MAGIC **Cover-sheet summary: prompting.** Without labelled summaries, there is nothing to train a summarizer on or to measure it against. Building those labels would take examiner time that is already full. Prompting needs no labels. Because a wrong summary can mislead the case, the model only writes a draft that the examiner owns. The prompt uses only the case's own fields: no name, no address, and no `filer_zip` (rule 2). It must state amounts as they appear in the file and must not judge the taxpayer. Following the course's data-handling rules, it runs only on a model hosted inside the governed workspace, never on a public tool, and no credentials go into the prompt. Each edited and approved summary becomes a labelled example. If enough of them build up, Harbor can revisit a trained model later.
# MAGIC
# MAGIC **Letters to one of three teams: trained model.** Harbor already has the hard part, 6,000 labelled letters. With those labels, a trained classifier is cheap to build and run, gives the same answer for the same letter, and can be measured before use. I would measure it the way the list was measured: train on older letters and judge on the latest period. Then I would compare accuracy with always sending letters to the busiest team and report a confusion table for the 3 teams. A wrong team only delays a letter, so the model can route most letters automatically. Letters with low confidence go to the mail room. Before trusting the labels, check that each team has enough letters, and retrain if a team's remit changes. A label records the team that *answered* the letter, so it already reflects any forwarding.
# MAGIC
# MAGIC **What I could not check.** I didn't see the letters or any cover sheets. Each team's share of the 6,000 letters, the classifier's accuracy and the quality of a drafted summary are still unmeasured.

# COMMAND ----------

# DBTITLE 1,6. Record the technique choices and check the report
# Your work here.
# ── 6a. Record the two technique choices (outcome 6) as a small export beside the report ──
import re
import pandas as pd
from pathlib import Path

# Same folder the setup cell uses; found from the notebook path, so no path is typed.
notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
task_root = Path("/Workspace" + notebook_path).parent
OUTPUTS = task_root / "outputs"
OUTPUTS.mkdir(exist_ok=True)

technique_choices = pd.DataFrame([
    {"task": "cover-sheet summary",
     "choice": "prompting (draft only)",
     "labelled_data": "none: no past summaries marked good or bad",
     "build_cost": "low: a prompt and a small set of cases reviewed once; training would first need labelled summaries",
     "run_cost": "one short call to a workspace-hosted model per case",
     "harm_if_wrong": "high, easy to miss: wrong amount, missing fact, or wording that reads like a finding",
     "who_checks": "examiner assigned to the case approves every draft; group lead spot-checks a sample"},
    {"task": "letters about paying over time -> one of 3 teams",
     "choice": "trained model (3-class text classifier)",
     "labelled_data": "6,000 past letters marked with the team that answered each",
     "build_cost": "low: labels exist; e.g. TF-IDF + logistic regression, judged on the latest period",
     "run_cost": "near zero for about 40 letters a week",
     "harm_if_wrong": "low, recoverable: letter delayed until the wrong team forwards it",
     "who_checks": "mail room routes low-confidence letters by hand; receiving team logs misroutes; mail-room lead reviews monthly"},
])
technique_choices.to_csv(OUTPUTS / "technique_choices.csv", index=False)
assert len(pd.read_csv(OUTPUTS / "technique_choices.csv")) == 2
print(f"Wrote {OUTPUTS / 'technique_choices.csv'}: 2 rows")
display(technique_choices)

# ── 6b. Check the report and the required exports before committing ──
report = (task_root / "SUBMISSION.md").read_text(encoding="utf-8")

def section_body(text, heading):
    """Text under a '### heading' up to the next heading of level 2 or 3."""
    m = re.search(rf"^### {re.escape(heading)}\s*$(.*?)(?=^#{{2,3}} |\Z)", text, flags=re.M | re.S)
    return m.group(1).strip() if m else ""

for heading in ("The cover-sheet summary", "Letters about paying over time, sent to one of three teams"):
    body = section_body(report, heading)
    filled = len(re.sub(r"<!--.*?-->", "", body, flags=re.S).strip()) > 0
    print(f"SUBMISSION.md '{heading}': {'filled' if filled else 'EMPTY'}"
          + (" (still marked DRAFT: rewrite in your own words)" if "DRAFT" in body else ""))
    assert filled, f"Write the '{heading}' section in SUBMISSION.md"

required_exports = ["runs.csv", "holdout_predictions.csv", "new_returns_list.csv"]
export_check = pd.DataFrame([{"file": f"outputs/{f}", "exists": (OUTPUTS / f).is_file(),
                              "rows": len(pd.read_csv(OUTPUTS / f)) if (OUTPUTS / f).is_file() else None}
                             for f in required_exports])
display(export_check)
assert export_check["exists"].all(), "A required export is missing: rerun sections 3 and 4"