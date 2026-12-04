# Eedi T34: right/wrong prediction, per-student accuracy

Refit = main result; train-only = robustness check. Every choice (grid point, epoch, variant) is by train-only validation per-student accuracy.


## All

### Baselines

```
      baseline  val_acc_student  trainonly_test_acc_student  trainonly_test_auc  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc
always_correct           0.5031                      0.5107              0.5000                  0.5107                 0.4898          0.5000
  student_rate           0.6204                      0.6188              0.6726                  0.6244                 0.6258          0.6766
 question_rate           0.6273                      0.6228              0.6616                  0.6246                 0.6206          0.6656
     irt (C=1)           0.6883                      0.6847              0.7393                  0.6883                 0.6889          0.7441
```


### Plain models (no question graph, no temporal weighting)

```
Empty DataFrame
Columns: [model, design, qq, temporal, point, refit_epochs, val_acc_student, refit_test_acc_student, refit_test_acc_pooled, refit_test_auc, trainonly_test_acc_student]
Index: []
```


### Variant chosen on validation, per model

```
   model design   qq   temporal              point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
lightgcn signed none loss-month K3_lr0.01_l20.0001            71           0.6963                  0.6956                 0.6969          0.7518                      0.6902
```


### Variant chosen on validation, per model and edge design

```
   model design   qq   temporal              point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
lightgcn signed none loss-month K3_lr0.01_l20.0001            71           0.6963                  0.6956                 0.6969          0.7518                      0.6902
```


### All variants

```
   model design   qq   temporal              point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
lightgcn signed none loss-month K3_lr0.01_l20.0001            71           0.6963                  0.6956                 0.6969          0.7518                      0.6902
```


## filtered

### Baselines

```
      baseline  val_acc_student  trainonly_test_acc_student  trainonly_test_auc  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc
always_correct           0.5144                      0.5327              0.5000                  0.5327                 0.5255          0.5000
  student_rate           0.6125                      0.6166              0.6660                  0.6224                 0.6235          0.6711
 question_rate           0.6239                      0.6225              0.6715                  0.6233                 0.6232          0.6734
   irt (C=100)           0.6782                      0.6787              0.7421                  0.6828                 0.6850          0.7473
```


### Plain models (no question graph, no temporal weighting)

```
Empty DataFrame
Columns: [model, design, qq, temporal, point, refit_epochs, val_acc_student, refit_test_acc_student, refit_test_acc_pooled, refit_test_auc, trainonly_test_acc_student]
Index: []
```


### Variant chosen on validation, per model

```
   model design   qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
lightgcn signed none loss-month K3_lr0.001_l20.0001           691           0.6846                  0.6861                 0.6894          0.7504                      0.6802
```


### Variant chosen on validation, per model and edge design

```
   model design   qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
lightgcn signed none loss-month K3_lr0.001_l20.0001           691           0.6846                  0.6861                 0.6894          0.7504                      0.6802
```


### All variants

```
   model design   qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
lightgcn signed none loss-month K3_lr0.001_l20.0001           691           0.6846                  0.6861                 0.6894          0.7504                      0.6802
```
