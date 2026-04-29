# ASCII_DIAGRAMS.md

## Ensemble of Trees Diagram
```
Input Features --> [Tree 1] --> 
                   [Tree 2] --> ... --> Voting/Averaging --> Final Prediction
                   [Tree T] --> 
```

## OOB Error Visualization
```
Dataset: [A B C D E F G H I J]
Bootstrap Sample 1: [A B C D E F G H A C] -> OOB: [I J]
Bootstrap Sample 2: [B C D E F G H I J B] -> OOB: [A]
Bootstrap Sample 3: [C D E F G H I J A D] -> OOB: [B C]
...
OOB prediction for sample A: from trees where A was OOB (e.g., Tree 2, Tree 3, ...)
```

## Feature Importance Bar Chart (Gini Importance)
```
Feature: Age         | ██████████ 0.32
Feature: Income      | ████████ 0.27
Feature: Education   | ██████ 0.18
Feature: Location    | ████ 0.12
Feature: Marital_Status | ██ 0.06
Feature: Purchase_History | █ 0.05
```

## Bootstrapping Illustration
```
Original Dataset (n=6): [1,2,3,4,5,6]
Bootstrap Sample (n=6, with replacement): [2,2,5,1,6,4]
OOB Samples: [3,6] (appearing zero times in the bootstrap sample)
```

## ROC Curves Comparing Single Tree vs. Forest
```
ROC Curve (TPR vs FPR)
^
|                   * (Forest)
|                *  
|             *    
|          *       
|       *          
|    *             
| *_________________> FPR
  (Single Tree is more jagged and lower)
```

## Voting Mechanism (Classification)
```
Sample X: 
  Tree 1: Class A
  Tree 2: Class B
  Tree 3: Class A
  Tree 4: Class A
  Tree 5: Class B
  ...
  Vote: Class A (3) vs Class B (2) -> Predict Class A
```

## Out-of-Bag Samples
```
For Tree i:
  Bootstrap Sample: sampled with replacement from original dataset
  OOB Samples: those not selected in the bootstrap sample
  Used to compute OOB error and feature importance without overfitting.
```