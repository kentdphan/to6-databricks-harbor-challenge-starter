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

# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------

# Your work here.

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

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# Your work here.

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

# Your work here.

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

# Your work here.