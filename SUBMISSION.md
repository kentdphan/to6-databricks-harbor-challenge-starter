# Report to the Harbor examination group

Complete this file in Databricks, at the root of your public fork of the Harbor starter. Keep its README.md as the task's navigation page. Write for the group's
manager; name the notebook section or export that holds each number. To hand in, commit and
push this file, `notebook.py` and your exports in `outputs/` to your fork's `main`, then submit
your fork's base URL, `main` and the final commit SHA in Classroom
([START_HERE.md](START_HERE.md), step 4).

## The group's result

What the label records; its counts before training; the accuracy every candidate must beat, and
on which returns.

## What the model learns from

Each feature kept: its source field, its reason, its timing. The columns left out, in one line.
How empty amounts were handled.

## Two candidates, from the record

The two runs (names and IDs), what each recorded, and how they compare with each other and with
the accuracy they must beat.

## Which error costs more for this group, and the list

Your sentence on which error costs more for this group, and why. For each candidate on the 2023
returns: the four counts, precision and recall. The candidate and threshold you chose and how
your sentence decided them; the group's capacity; whether returns share the score at the cut, and
how the group chooses between them so that the list holds no more than the capacity. The 2024
list: how many returns, and where it is. Give the capacity threshold for each year's eligible
batch. If you select fewer than capacity, report your stricter cutoff and use numbers from the 2023 results
to explain why a shorter list serves the group (for example, compare the errors at both cutoffs).

### Checks from the submitted notebook

Insert your notebook's table here. Show the actual years and eligible row counts for learning
and evaluating the majority baseline. For both candidates on 2023 and the chosen candidate on
2024, show batch size, capacity-score cutoff, counts above and equal to that cutoff, and the
final flagged count. Name the notebook cell that produced these values.

## Why a return is on the list

The top 2024 return, explained in two sentences an
examiner can read. Give its return ID as it appears in the new list. Refer to the model's
calculated contributions for that return and describe the main features and directions.

## Groups A and B

For each group, report selected / eligible closed-result returns in the 2023 holdout, its rate, and the gap in percentage points. Explain what the comparison tells the examiner and what remains unknown.

## Two tasks: trained model or prompting

For each task: your choice, your reasons by the labelled data the group has, the cost (to build,
and to run) and the harm of a wrong answer, and who checks the output.

### The cover-sheet summary

<!-- DRAFT: rewrite in your own words before submitting. -->
**Choice: prompting** a language model hosted in the governed workspace, used only to write a draft.

- **Labelled data:** none. Harbor keeps no past summaries marked good or bad, so there is nothing to train a summarizer on or to measure one against. Building that set would take examiner hours the group doesn't have.
- **Cost:** low to build (a prompt and a small set of cases reviewed once) and a short model call for each case to run.
- **Harm of a wrong summary:** high, and easy to miss. A summary can misstate an amount, leave out a fact or read like a finding about the taxpayer. On the cover sheet, it shapes how the case is read. So the prompt uses only the case's own fields, with no name, address or `filer_zip`. It must state amounts as filed and must not judge the taxpayer. It runs only inside the workspace, never on a public tool, and no credentials go into the prompt.
- **Who checks:** the examiner assigned to the case corrects and approves every draft before it goes on the cover sheet, and the group lead spot-checks a sample. Approved summaries become labelled examples for a later review of this choice.

### Letters about paying over time, sent to one of three teams

<!-- DRAFT: rewrite in your own words before submitting. -->
**Choice: a trained model** (a text classifier with three classes).

- **Labelled data:** 6,000 past letters, each marked with the team that answered it. That label is the correct team, so it already reflects any forwarding. Check each team's share before training.
- **Cost:** low to build, because the labels already exist and a simple model such as TF-IDF with logistic regression is enough. Close to zero to run for about 40 letters a week. Prompting would cost a model call on every letter, could answer differently on two runs of the same letter, and would send taxpayer letters to a language model for no gain. Train on older letters and judge on the latest period. Compare accuracy with always choosing the busiest team, and report a confusion table for the three teams.
- **Harm of a wrong team:** low and recoverable. The letter waits until the wrong team forwards it. It causes a delay. Nothing is lost and no decision is made. So most letters can be routed automatically.
- **Who checks:** the mail room routes by hand any letter the model is unsure about. The receiving team forwards a misrouted letter and records the correct team, and the mail-room lead reviews the misroute rate each month. Retrain if a team's remit changes.

## Files and limits

The files under `outputs/` that belong to this report (not practice files). What
you could not check. Give the full notebook source commit SHA and chosen MLflow run ID.
List both pinned input versions, effective Python and model-library versions, seeds and tie rule,
and the Databricks steps/settings to regenerate the three CSVs from scratch.
