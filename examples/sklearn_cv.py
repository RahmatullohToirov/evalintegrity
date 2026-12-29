"""Audit scikit-learn out-of-fold accuracy. Run with python -m examples.sklearn_cv."""

from sklearn.datasets import load_digits, load_iris, load_wine
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.tree import DecisionTreeClassifier

from evalintegrity import audit


def check(dataset):
    x, y = dataset(return_X_y=True)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(x, y))
    reference = [{"id": i} for i in range(len(y))]
    gathered = []
    for name, depth in (("baseline", 3), ("candidate", None)):
        model = DecisionTreeClassifier(max_depth=depth, random_state=42)
        # Reference path returns predictions aligned with the original input.
        pred = cross_val_predict(model, x, y, cv=folds)
        for row, correct in zip(reference, pred == y, strict=True):
            row[name] = int(correct)

        # Independent fits return one set of test indices per estimator.
        result = cross_validate(
            model,
            x,
            y,
            cv=folds,
            return_estimator=True,
            return_indices=True,
            error_score="raise",
        )
        scores = []
        for estimator, indices in zip(
            result["estimator"], result["indices"]["test"], strict=True
        ):
            correct = estimator.predict(x[indices]) == y[indices]
            scores.extend(
                (int(i), int(v)) for i, v in zip(indices, correct, strict=True)
            )
        if not gathered:
            gathered = [{"id": i} for i, _ in scores]
        for row, (i, value) in zip(gathered, scores, strict=True):
            if row["id"] != i:
                raise ValueError("The two models used different fold orders")
            row[name] = value

    good = audit(reference, gathered)
    if not good.ok:
        raise ValueError("Fold results disagree with cross_val_predict")

    # Deliberately replace one test case with a *different* case with the
    # same pair of correctness bits. Both accuracies and the row count survive.
    first = {}
    for k, row in enumerate(gathered):
        key = (row["baseline"], row["candidate"])
        if key in first:
            repeated = first[key]
            missing = row
            gathered[k] = repeated
            break
        first[key] = row
    else:
        raise ValueError("Need two cases with matching correctness bits")

    bad = audit(reference, gathered)
    if (
        bad.ok
        or bad.observed != good.observed
        or bad.missing_ids != (str(missing["id"]),)
        or bad.repeated_ids != (str(repeated["id"]),)
        or bad.repeated_rows != 1
        or bad.changed_ids
        or bad.unexpected_ids
    ):
        raise ValueError("Failed to isolate the injected duplicate")
    print(
        f"{dataset.__name__} | {len(y)} rows | clean pass | "
        f"same accuracy, missing {missing['id']}, repeated {repeated['id']}"
    )


if __name__ == "__main__":
    for load in (load_iris, load_wine, load_digits):
        check(load)
