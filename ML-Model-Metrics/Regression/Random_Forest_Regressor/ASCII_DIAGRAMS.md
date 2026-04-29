# Random Forest Regressor: ASCII Diagrams and Visualizations

## 1D Regression: Multiple Trees' Step Predictions + Ensemble Average Curve
```
y
^
|                   * (Tree 1 prediction)
|                 *   *
|               *       *   * (Tree 2 prediction)
|             *   *       *   *
|           *       *   *       *   * (Tree 3 prediction)
|         *           *           *
|       *   *       *   *       *   *
|     *       *   *       *   *       *
|   *           *           *           *
| *               *               *       *
|__________________________________________> x
          (Ensemble average: smooth curve)
```
*Note: Each tree gives a step function (piecewise constant). The ensemble average (red line) smooths the prediction.*

## Bootstrapped Samples Diagram (Some OOB)
```
Original Data: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

Bootstrap Sample 1 (Tree 1): [2, 2, 4, 5, 5, 7, 8, 8, 9, 10] -> OOB: [1, 3, 6]
Bootstrap Sample 2 (Tree 2): [1, 1, 3, 4, 5, 6, 7, 9, 9, 10] -> OOB: [2, 8]
Bootstrap Sample 3 (Tree 3): [2, 3, 3, 4, 5, 6, 7, 8, 10,10] -> OOB: [1, 9]
```
*Note: Each tree is trained on a bootstrap sample (with replacement). The out-of-bag (OOB) samples are those not selected.*

## OOB MSE Visualization vs. In-Bag MSE
```
Tree 1:
  In-bag MSE:  0.5
  OOB MSE:     1.2   (higher because OOB is unseen)

Tree 2:
  In-bag MSE:  0.4
  OOB MSE:     1.0

Tree 3:
  In-bag MSE:  0.6
  OOB MSE:     0.9

Ensemble OOB MSE (average of OOB predictions): ~1.0
Ensemble In-bag MSE (average of in-bag predictions): ~0.5
```
*Note: OOB MSE is a better estimate of generalization error than in-bag MSE.*

## Feature Importance Bar Chart
```
Feature Importance (MSE decrease)
Feature A: ████████████████ 0.30
Feature B: ████████████     0.20
Feature C: ████████         0.15
Feature D: ██████           0.10
Feature E: ████             0.08
Feature F: ██               0.05
```
*Note: Length of bar represents the importance (higher = more important).*

## Prediction Interval Fan (Trees Give Distribution)
```
y
^
|                   * * * * * (Tree predictions for a given x)
|                 * * * * *
|               * * * * *
|             * * * * *
|           * * * * *
|         * * * * *
|       * * * * *
|     * * * * *
|   * * * * *
| * * * * *
|__________________________________> x
          (Fan: 5th to 95th percentile of tree predictions)
```
*Note: For each x, the spread of tree predictions indicates uncertainty.*

## Bias-Variance Trade-off with n_estimators
```
Error
^
|    Bias^2 (constant)
|     -------------
|    /             \
|   /               \   Variance (decreases with n_estimators)
|  /                 \  /
| /                   \/
|/_____________________\______> n_estimators
  0          10         100
```
*Note: As n_estimators increases, variance decreases and plateaus; bias remains relatively constant.*

## Partial Dependence Plot Averaging
```
Partial Dependence of Feature X on y
^
|        *       *       *       * (Individual tree PDP)
|      *   *   *   *   *   *
|    *       *       *       *
|  *           *           *
|_____________________________> x
          (Red line: Average PDP of all trees)
```
*Note: The partial dependence plot (PDP) for each tree is averaged to get the ensemble PDP.*
