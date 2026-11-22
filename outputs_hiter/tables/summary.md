# Eedi T34: right/wrong prediction, per-student accuracy

Refit = main result; train-only = robustness check. Every choice (grid point, epoch, variant) is by train-only validation per-student accuracy.


## S1

### Baselines

```
      baseline  val_acc_student  trainonly_test_acc_student  trainonly_test_auc  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc
always_correct           0.5026                      0.4874              0.5000                  0.4874                 0.4805          0.5000
  student_rate           0.6272                      0.6185              0.6740                  0.6241                 0.6255          0.6781
 question_rate           0.6249                      0.6176              0.6524                  0.6187                 0.6146          0.6559
   irt (C=100)           0.6952                      0.6862              0.7357                  0.6910                 0.6900          0.7418
```


### Plain models (no question graph, no temporal weighting)

```
model design   qq temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
hiter signed none     none K3_lr0.001_l20.0001          1841           0.7046                  0.6985                 0.6981          0.7512                      0.6938
```


### Variant chosen on validation, per model

```
model design   qq   temporal              point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
hiter signed leaf loss-month K3_lr0.001_l21e-05          1691           0.7074                  0.7021                 0.7020          0.7546                      0.6951
```


### Variant chosen on validation, per model and edge design

```
model design   qq   temporal              point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
hiter signed leaf loss-month K3_lr0.001_l21e-05          1691           0.7074                  0.7021                 0.7020          0.7546                      0.6951
```


### All variants

```
model design      qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
hiter signed jaccard edge-month K3_lr0.001_l20.0001          2141           0.7055                  0.6992                 0.6990          0.7523                      0.6935
hiter signed jaccard loss-month  K1_lr0.001_l21e-05           531           0.7073                  0.7006                 0.7007          0.7541                      0.6968
hiter signed jaccard       none K3_lr0.001_l20.0001          1861           0.7053                  0.6993                 0.6989          0.7516                      0.6942
hiter signed    leaf edge-month K2_lr0.001_l20.0001          1181           0.7054                  0.7000                 0.6994          0.7516                      0.6952
hiter signed    leaf loss-month  K3_lr0.001_l21e-05          1691           0.7074                  0.7021                 0.7020          0.7546                      0.6951
hiter signed    leaf       none K3_lr0.001_l20.0001          1871           0.7050                  0.6994                 0.6989          0.7517                      0.6941
hiter signed    none edge-month K2_lr0.001_l20.0001          1351           0.7049                  0.6987                 0.6982          0.7519                      0.6947
hiter signed    none loss-month K3_lr0.001_l20.0001          1861           0.7072                  0.7018                 0.7017          0.7544                      0.6953
hiter signed    none       none K3_lr0.001_l20.0001          1841           0.7046                  0.6985                 0.6981          0.7512                      0.6938
```
