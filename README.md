<div align="center">

# Dry Bean Classifier: a Neural Network from Scratch in C#

**A feedforward neural network with hand written backpropagation that sorts dry beans into 7 varieties from 16 shape measurements. No ML libraries.**

![C#](https://img.shields.io/badge/C%23-512BD4?logo=dotnet&logoColor=white)
![.NET Framework](https://img.shields.io/badge/.NET_Framework-4.7.2-512BD4)
![No ML libraries](https://img.shields.io/badge/ML_libraries-none-3DDC84)
![Dataset](https://img.shields.io/badge/dataset-UCI_Dry_Bean-0A66C2)

</div>

---

## About

Every part of the learning process is written by hand in plain C#: the forward pass, the error gradients, the weight updates, early stopping and the hyperparameter search. The aim was to understand what a library like PyTorch does under the hood, not just call `fit()`.

Built as an assignment during my BSc Honours at Nelson Mandela University.

## The problem

Each bean is described by 16 measurements taken from an image (area, perimeter, axis lengths, eccentricity, roundness, compactness and four shape factors). The network predicts which of 7 varieties it is:

`DERMASON` · `SIRA` · `SEKER` · `BARBUNYA` · `HOROZ` · `CALI` · `BOMBAY`

## How it works

```
16 shape features ──► Hidden layer (6, 8 or 12 neurons, sigmoid) ──► 7 outputs (sigmoid, one per class)
                                                                          │
                                                                          ▼
                                                              predicted class = highest output
```

| Step | What happens |
|---|---|
| Load | Reads 12,311 labelled beans from `BeanData.csv` and one hot encodes the class |
| Scale | Min max scales every feature to the range 0 to 1 |
| Split | Shuffles, then splits 70% train, 15% validation, 15% test |
| Initialise | Random weights and biases between -0.5 and 0.5 |
| Train | Online backpropagation with sigmoid derivatives, updating after every bean |
| Early stopping | Tracks validation error each epoch, stops after 20 epochs without improvement, and restores the best weights |
| Tune | Grid search over learning rates `0.05, 0.1, 0.3` and hidden sizes `6, 8, 12` (9 runs) |
| Evaluate | Reports sum of squared errors and accuracy on the train and test sets |
| Predict | Classifies 50 unlabelled beans from `Demo.csv` |

Every epoch of every run is written to `training_log.csv` (run, epoch, train SSE, validation SSE, validation accuracy), ready for plotting learning curves.

## Run it

1. Open `EVOSAssignment1.sln` in Visual Studio (Windows, .NET Framework 4.7.2).
2. Make sure `BeanData.csv` and `Demo.csv` are copied to the output folder (set **Copy to Output Directory** to *Copy if newer*).
3. Press **F5**. The console shows training progress for each configuration, the final train and test scores, and predictions for the 50 demo beans.

## Project structure

```
EVOSAssignment1/
├── Program.cs        # Data loading, scaling, network, training, evaluation, demo
├── BeanData.csv      # 12,311 labelled beans (16 features + class)
├── Demo.csv          # 50 unlabelled beans to predict
└── App.config
EVOSAssignment1.sln
```

## Dataset

Dry Bean Dataset from the UCI Machine Learning Repository, licensed under CC BY 4.0.

> Koklu, M. and Ozkan, I.A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. *Computers and Electronics in Agriculture*, 174, 105507.

## Author

**Zahid Uddin**, BSc Honours in Computer Science and Information Systems, Nelson Mandela University

[Portfolio](https://zahiduddin.netlify.app) · [LinkedIn](https://www.linkedin.com/in/zahid-uddin-8b0796264)
