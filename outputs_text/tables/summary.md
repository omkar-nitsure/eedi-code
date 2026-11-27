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
 lightgcn-tpca signed none     none K3_lr0.001_l20.0001          1691           0.7048                  0.6989                 0.6983          0.7517                      0.6948
lightgcn-tproj signed none     none K3_lr0.001_l20.0001          1791           0.7015                  0.6946                 0.6934          0.7437                      0.6897
```


### Variant chosen on validation, per model

```
         model design   qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
      lightgcn signed text loss-month  K3_lr0.001_l21e-05          1431           0.7078                  0.7010                 0.7010          0.7543                      0.6955
 lightgcn-tpca signed text loss-month K3_lr0.001_l20.0001          1561           0.7080                  0.7015                 0.7014          0.7551                      0.6953
lightgcn-tproj signed text loss-month K3_lr0.001_l20.0001          1681           0.7037                  0.6976                 0.6969          0.7467                      0.6914
```


### Variant chosen on validation, per model and edge design

```
         model design   qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
      lightgcn signed text loss-month  K3_lr0.001_l21e-05          1431           0.7078                  0.7010                 0.7010          0.7543                      0.6955
 lightgcn-tpca signed text loss-month K3_lr0.001_l20.0001          1561           0.7080                  0.7015                 0.7014          0.7551                      0.6953
lightgcn-tproj signed text loss-month K3_lr0.001_l20.0001          1681           0.7037                  0.6976                 0.6969          0.7467                      0.6914
```


### All variants

```
         model design           qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
      lightgcn signed         text edge-month K2_lr0.001_l20.0001          1211           0.7055                  0.6990                 0.6986          0.7515                      0.6945
      lightgcn signed         text loss-month  K3_lr0.001_l21e-05          1431           0.7078                  0.7010                 0.7010          0.7543                      0.6955
      lightgcn signed         text       none K3_lr0.001_l20.0001          1671           0.7052                  0.6992                 0.6986          0.7512                      0.6942
      lightgcn signed text-jaccard edge-month K3_lr0.001_l20.0001          1861           0.7051                  0.6989                 0.6988          0.7519                      0.6933
      lightgcn signed text-jaccard loss-month  K3_lr0.001_l21e-05          1341           0.7074                  0.7007                 0.7008          0.7540                      0.6956
      lightgcn signed text-jaccard       none K3_lr0.001_l20.0001          1741           0.7051                  0.6989                 0.6984          0.7511                      0.6936
 lightgcn-tpca signed         none edge-month K3_lr0.001_l20.0001          1791           0.7055                  0.6989                 0.6986          0.7523                      0.6956
 lightgcn-tpca signed         none loss-month K3_lr0.001_l20.0001          1561           0.7077                  0.7012                 0.7009          0.7548                      0.6955
 lightgcn-tpca signed         none       none K3_lr0.001_l20.0001          1691           0.7048                  0.6989                 0.6983          0.7517                      0.6948
 lightgcn-tpca signed         text edge-month K3_lr0.001_l20.0001          1721           0.7055                  0.6995                 0.6991          0.7526                      0.6955
 lightgcn-tpca signed         text loss-month K3_lr0.001_l20.0001          1561           0.7080                  0.7015                 0.7014          0.7551                      0.6953
 lightgcn-tpca signed         text       none  K3_lr0.01_l20.0001           171           0.7050                  0.7000                 0.6996          0.7518                      0.6953
 lightgcn-tpca signed text-jaccard edge-month  K3_lr0.001_l21e-05          1681           0.7053                  0.6993                 0.6989          0.7522                      0.6950
 lightgcn-tpca signed text-jaccard loss-month K3_lr0.001_l20.0001          1561           0.7076                  0.7013                 0.7013          0.7549                      0.6951
 lightgcn-tpca signed text-jaccard       none  K3_lr0.01_l20.0001           171           0.7048                  0.6999                 0.6995          0.7517                      0.6949
lightgcn-tproj signed         none edge-month K3_lr0.001_l20.0001          1621           0.7022                  0.6962                 0.6951          0.7453                      0.6922
lightgcn-tproj signed         none loss-month K3_lr0.001_l20.0001          1731           0.7036                  0.6973                 0.6967          0.7469                      0.6917
lightgcn-tproj signed         none       none K3_lr0.001_l20.0001          1791           0.7015                  0.6946                 0.6934          0.7437                      0.6897
lightgcn-tproj signed         text edge-month K3_lr0.001_l20.0001          1851           0.7017                  0.6957                 0.6947          0.7449                      0.6910
lightgcn-tproj signed         text loss-month K3_lr0.001_l20.0001          1681           0.7037                  0.6976                 0.6969          0.7467                      0.6914
lightgcn-tproj signed         text       none K3_lr0.001_l20.0001          1691           0.7012                  0.6949                 0.6936          0.7434                      0.6899
lightgcn-tproj signed text-jaccard edge-month  K3_lr0.01_l20.0001           231           0.7019                  0.6956                 0.6946          0.7449                      0.6919
lightgcn-tproj signed text-jaccard loss-month K3_lr0.001_l20.0001          1571           0.7037                  0.6976                 0.6971          0.7471                      0.6921
lightgcn-tproj signed text-jaccard       none K3_lr0.001_l20.0001          1741           0.7013                  0.6947                 0.6935          0.7436                      0.6899
```
