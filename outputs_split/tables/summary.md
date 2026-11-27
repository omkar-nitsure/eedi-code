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
         model design           qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
   hiter-tproj signed text-jaccard loss-month K3_lr0.001_l20.0001          2381           0.6952                  0.6938                 0.6946          0.7474                      0.6885
lightgcn-tproj signed text-jaccard loss-month K3_lr0.001_l20.0001          1531           0.6949                  0.6936                 0.6941          0.7471                      0.6890
```


### Variant chosen on validation, per model and edge design

```
         model design           qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
   hiter-tproj signed text-jaccard loss-month K3_lr0.001_l20.0001          2381           0.6952                  0.6938                 0.6946          0.7474                      0.6885
lightgcn-tproj signed text-jaccard loss-month K3_lr0.001_l20.0001          1531           0.6949                  0.6936                 0.6941          0.7471                      0.6890
```


### All variants

```
         model design           qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
   hiter-tproj signed text-jaccard edge-month K3_lr0.001_l20.0001          1761           0.6941                  0.6923                 0.6930          0.7461                      0.6893
   hiter-tproj signed text-jaccard loss-month K3_lr0.001_l20.0001          2381           0.6952                  0.6938                 0.6946          0.7474                      0.6885
   hiter-tproj signed text-jaccard       none K3_lr0.001_l20.0001          2031           0.6941                  0.6915                 0.6917          0.7449                      0.6877
lightgcn-tproj signed text-jaccard edge-month K3_lr0.001_l20.0001          1271           0.6934                  0.6925                 0.6928          0.7458                      0.6888
lightgcn-tproj signed text-jaccard loss-month K3_lr0.001_l20.0001          1531           0.6949                  0.6936                 0.6941          0.7471                      0.6890
lightgcn-tproj signed text-jaccard       none K3_lr0.001_l20.0001          1231           0.6927                  0.6913                 0.6918          0.7443                      0.6880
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
         model design           qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
   hiter-tproj signed text-jaccard edge-month K3_lr0.001_l20.0001          2291           0.6815                  0.6807                 0.6839          0.7430                      0.6789
lightgcn-tproj signed text-jaccard       none K3_lr0.001_l20.0001          1301           0.6780                  0.6818                 0.6851          0.7444                      0.6786
```


### Variant chosen on validation, per model and edge design

```
         model design           qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
   hiter-tproj signed text-jaccard edge-month K3_lr0.001_l20.0001          2291           0.6815                  0.6807                 0.6839          0.7430                      0.6789
lightgcn-tproj signed text-jaccard       none K3_lr0.001_l20.0001          1301           0.6780                  0.6818                 0.6851          0.7444                      0.6786
```


### All variants

```
         model design           qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
   hiter-tproj signed text-jaccard edge-month K3_lr0.001_l20.0001          2291           0.6815                  0.6807                 0.6839          0.7430                      0.6789
   hiter-tproj signed text-jaccard loss-month  K3_lr0.001_l21e-05          2161           0.6796                  0.6788                 0.6824          0.7411                      0.6782
   hiter-tproj signed text-jaccard       none K3_lr0.001_l20.0001          2211           0.6811                  0.6824                 0.6849          0.7430                      0.6797
lightgcn-tproj signed text-jaccard edge-month K3_lr0.001_l20.0001          1351           0.6776                  0.6820                 0.6849          0.7444                      0.6793
lightgcn-tproj signed text-jaccard loss-month  K3_lr0.01_l20.0001           121           0.6774                  0.6807                 0.6845          0.7443                      0.6752
lightgcn-tproj signed text-jaccard       none K3_lr0.001_l20.0001          1301           0.6780                  0.6818                 0.6851          0.7444                      0.6786
```
