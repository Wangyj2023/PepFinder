# ExtraComputation

PepFinder classifies antifungal peptides (AFP, label 0) and negative samples (label 1). All five experiments share a raw test set of 924 sequences (475 positive and 449 negative).


## Directory contents

- `data/` contains the data preparation notebook, BLASTP databases and hits, and length-matched training samples for each filtered experiment. `train_filiter/` and `train_data_no_filiter/` contain the training and test sequences.
- `ensemble_train_*/` contains the four sequence networks (CNN, RCNN, attention RNN and Transformer), random forest, XGBoost, descriptors, vocabulary, checkpoints and voting results. `compare_with_other_*/` contains the ESM2-AFPpred and DLFea4AMPGen (MP-BERT) model comparisons.
- `fold-5_no_filiter/` contains per-fold checkpoints, validation and test results for all eight models, five-fold averages and the fold selections used for voting in each unfiltered experiment.
- `compare_with_different_feature_no_filiter/` compares descriptors, one-hot encoding and their combination on the original unfiltered data.
- [sequenceanalysis.ipynb](sequenceanalysis.ipynb) counts sequences and plots the highest global sequence identity to the training set for each test sequence in the three filtered experiments and the corrected unfiltered experiment.

## Test predictions

From this directory, use the `pepfinder` kernel to run [predict_all_checkpoints.ipynb](predict_all_checkpoints.ipynb). Neural networks run on the GPU with PyTorch or MindSpore. AFP (label 0) is the positive class for precision and recall.
