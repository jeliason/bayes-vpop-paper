"""Train the signed-margin diagnosis-eligibility screen."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from emulator import load_path, predict
from .train_emulator import ROOT, train


def main():
    data_path = ROOT / "artifacts/emulator_data_diagnosis_screen.npz"
    output = ROOT / "artifacts/emulator_diagnosis_screen.npz"
    train(data_path, output=output, identity=True)

    data = np.load(data_path)
    score = np.asarray(predict(load_path(output), data["X"]))[:, 0]
    with np.load(output) as artifact:
        validation = artifact["val"]
        arrays = {name: artifact[name] for name in artifact.files}
    calibration = LogisticRegression(C=1e6).fit(
        score[validation, None], data["eligible"][validation]
    )
    slope = calibration.coef_[0, 0]
    intercept = calibration.intercept_[0]
    probability = 1 / (1 + np.exp(-(slope * score + intercept)))

    arrays.update(calibration_slope=slope, calibration_intercept=intercept)
    np.savez(output, **arrays)
    print("calibration", slope, intercept)

    for name, rows in (
        ("operating", (data["sample_index"] >= 131_072)
         & (data["sample_index"] < 135_168)),
        ("hedge", data["sample_index"] >= 135_168),
    ):
        truth = data["eligible"][rows]
        p = probability[rows]
        predicted = p >= 0.5
        fp, fn = (~truth) & predicted, truth & (~predicted)
        print(name, f"n={rows.sum()} accuracy={(predicted == truth).mean():.3f}",
              f"FPR={fp.sum() / (~truth).sum():.3f}",
              f"FNR={fn.sum() / truth.sum():.3f}",
              f"AUC={roc_auc_score(truth, p):.3f}",
              f"Brier={brier_score_loss(truth, p):.4f}",
              f"logloss={log_loss(truth, p):.4f}")


if __name__ == "__main__":
    main()
