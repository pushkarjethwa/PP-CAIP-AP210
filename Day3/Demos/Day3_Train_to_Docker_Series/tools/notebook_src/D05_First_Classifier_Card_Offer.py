# %% [markdown]
# # D05 · Your first classification model — will the customer say YES to the card offer?
#
# **Business question:** last month the bank called 5,000 customers to offer a premium credit card.
# Who said yes? If we can predict it, next month we call the customers most likely to say yes.
#
# | | |
# |---|---|
# | **Task** | **Binary classification**: the answer is a *class* (1 = yes, 0 = no), not a number |
# | **Algorithm** | Decision Tree Classifier — a flowchart of yes / no questions |
# | **Metric** | **Accuracy** = share of customers classified correctly · compared with a baseline |
# | **New today** | classes · stratified split · `predict` vs `predict_proba` · the `max_depth` hyperparameter |
#
# Regression (D01–D04) answered **"how much?"**. Classification answers **"which group?"**.

# %%
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import requests

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score

from helpers import docker, wait_until_ready

# %% [markdown]
# ## 1 · Import the cleaned data

# %%
df = pd.read_csv("data/card_offer_campaign.csv")
print(df.shape)
df.head()

# %% [markdown]
# | Column | Meaning |
# |---|---|
# | `age` | customer age |
# | `monthly_salary_aed` | monthly salary |
# | `card_spend_aed` | monthly spend on the customer's current card (0 = does not use a card) |
# | `digital_logins_30d` | mobile-app / online-banking logins in the last 30 days |
# | `salary_transfer` | 1 = salary is paid into this bank |
# | **`accepted_offer`** | **the label we predict:** 1 = said yes, 0 = said no |
#
# ## 2 · Look at the data — two charts

# %%
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))

df["accepted_offer"].value_counts().sort_index().plot.bar(ax=left, rot=0, color=["tab:gray", "tab:green"])
left.set_xticklabels(["0 = no", "1 = yes"])
left.set_title("How many customers in each class?")

for label, color in [(0, "tab:gray"), (1, "tab:green")]:
    group = df[df["accepted_offer"] == label]
    right.scatter(group["monthly_salary_aed"], group["card_spend_aed"], s=6, alpha=0.4, color=color,
                  label=f"accepted_offer = {label}")
right.set(xscale="log", xlabel="monthly salary (AED, log scale)", ylabel="card spend (AED)",
          title="Each dot is one customer")
right.legend()
plt.show()

# %% [markdown]
# * Almost **4 in 10** customers said yes (37%).
# * Customers with a higher salary and higher card spend say yes more often, **but** the colours overlap,
#   so no model will be perfect.
#
# ## 3 · Split: features `X`, label `y`, train / test
# `stratify=y` keeps the same share of "yes" in the train set and the test set.

# %%
features = ["age", "monthly_salary_aed", "card_spend_aed", "digital_logins_30d", "salary_transfer"]
X = df[features]
y = df["accepted_offer"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
print(f"train: {len(X_train)} customers, {y_train.mean():.0%} said yes")
print(f"test : {len(X_test)} customers, {y_test.mean():.0%} said yes")

# %% [markdown]
# ## 4 · Baseline: always guess the most common class
# A "model" that says **no** for everyone. Any real model must beat it.

# %%
baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
baseline_accuracy = accuracy_score(y_test, baseline.predict(X_test))
print(f"Baseline accuracy: {baseline_accuracy:.1%}   <- right for every 'no', wrong for every 'yes'")

# %% [markdown]
# ## 5 · Train a small Decision Tree
# `max_depth=3` → at most 3 questions in a row, so the tree stays small enough to read.

# %%
tree = DecisionTreeClassifier(max_depth=3, random_state=42)
tree.fit(X_train, y_train)

# %% [markdown]
# ### Chart: the trained tree is a flowchart
# Start at the top. If the question is **true, go left**; if false, go right.
# Each bottom box (a *leaf*) gives the answer: `value` = share of [no, yes] among training customers in that box.
#
# The questions and their split values are the model's **parameters**: learned from the data.
# `max_depth` is a **hyperparameter**: *we* choose it.

# %%
plt.figure(figsize=(18, 6))
plot_tree(tree, feature_names=features, class_names=["no", "yes"], filled=True,
          impurity=False, proportion=True, fontsize=9)
plt.show()

# %% [markdown]
# ## 6 · Predict: a class **and** a probability
# * `predict_proba` → the probability of each class (here: the share of "yes" in the customer's leaf)
# * `predict` → the class: **1 when the probability of "yes" is above 0.5**

# %%
first = X_test.head(8).copy()
first["probability_yes"] = tree.predict_proba(X_test.head(8))[:, 1].round(2)
first["predicted"] = tree.predict(X_test.head(8))
first["actual"] = y_test.head(8)
first

# %% [markdown]
# ## 7 · Evaluate: accuracy

# %%
print(f"Train accuracy: {tree.score(X_train, y_train):.1%}")
print(f"Test accuracy : {tree.score(X_test, y_test):.1%}   (baseline {baseline_accuracy:.1%})")

# %% [markdown]
# ## 8 · Hyperparameter: how deep should the tree be?
# Deeper tree = more questions = fits the training data better. Too deep → it **memorises** the training data
# (overfitting). We score every depth with **5-fold cross-validation on the training data** — the test set stays untouched.

# %%
rows = []
for depth in range(1, 13):
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    cv_accuracy = cross_val_score(model, X_train, y_train, cv=5).mean()
    train_accuracy = model.fit(X_train, y_train).score(X_train, y_train)
    rows.append({"max_depth": depth, "train": train_accuracy, "cross-validation": cv_accuracy})

depth_scores = pd.DataFrame(rows).set_index("max_depth")
depth_scores.plot(marker="o", figsize=(7, 4), title="Accuracy vs tree depth")
plt.ylabel("accuracy")
plt.show()

best_depth = int(depth_scores["cross-validation"].idxmax())
print("Best max_depth (highest cross-validation accuracy):", best_depth)

# %% [markdown]
# The **train** line keeps rising; the **cross-validation** line peaks and then drops → deeper trees overfit.
#
# ### Train the final model with the best depth

# %%
model = DecisionTreeClassifier(max_depth=best_depth, random_state=42).fit(X_train, y_train)
print(f"Final test accuracy: {model.score(X_test, y_test):.1%}   (baseline {baseline_accuracy:.1%})")

# %% [markdown]
# Accuracy says **how often** we are right, but not **which** mistakes we make:
# calling someone who says no, or *not* calling someone who would say yes? → **D06: the confusion matrix.**
#
# ## 9 · Save and deploy in Docker (port 8005)

# %%
joblib.dump(model, "models/d05_card_offer_tree.joblib")

docker("build --quiet -t day3-d05 --build-arg MODEL_FILE=models/d05_card_offer_tree.joblib .")
docker("rm --force day3-d05")
docker("run --detach --name day3-d05 -p 127.0.0.1:8005:8000 day3-d05")
wait_until_ready("http://127.0.0.1:8005")

# %% [markdown]
# ## 10 · Ask the API about two customers

# %%
young_professional = {"age": 29, "monthly_salary_aed": 32000, "card_spend_aed": 6500,
                      "digital_logins_30d": 18, "salary_transfer": 1}
retired_saver = {"age": 63, "monthly_salary_aed": 7000, "card_spend_aed": 0,
                 "digital_logins_30d": 2, "salary_transfer": 0}

for name, customer in {"young professional": young_professional, "retired saver": retired_saver}.items():
    answer = requests.post("http://127.0.0.1:8005/predict", json=customer).json()
    action = "CALL with the offer" if answer["prediction"] == 1 else "do not call"
    print(f"{name:18s} {answer} -> {action}")

# %% [markdown]
# ## Recap
# * **Classification** predicts a class. Every model gives `predict` (the class) and `predict_proba` (the probability).
# * Always compare with a **baseline** (here: "always no").
# * A **Decision Tree** learns yes / no questions (its parameters). `max_depth` (a hyperparameter) controls overfitting.
# * **Accuracy** = share correct. It hides *which* mistakes the model makes.
#
# **Next — D06:** open up the mistakes with the **confusion matrix**.
