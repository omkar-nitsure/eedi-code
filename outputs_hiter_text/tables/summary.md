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
 hiter-tpca signed none     none K2_lr0.001_l20.0001          1361           0.7052                  0.6984                 0.6979          0.7517                      0.6937
hiter-tproj signed none     none K3_lr0.001_l20.0001          2151           0.7013                  0.6956                 0.6945          0.7442                      0.6899
```


### Variant chosen on validation, per model

```
      model design           qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
      hiter signed         text loss-month  K2_lr0.01_l20.0001           101           0.7074                  0.7009                 0.7007          0.7532                      0.6958
 hiter-tpca signed         text loss-month K1_lr0.001_l20.0001           661           0.7078                  0.7013                 0.7014          0.7550                      0.6961
hiter-tproj signed text-jaccard loss-month K3_lr0.001_l20.0001          2361           0.7043                  0.6991                 0.6985          0.7483                      0.6932
```


### Variant chosen on validation, per model and edge design

```
      model design           qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
      hiter signed         text loss-month  K2_lr0.01_l20.0001           101           0.7074                  0.7009                 0.7007          0.7532                      0.6958
 hiter-tpca signed         text loss-month K1_lr0.001_l20.0001           661           0.7078                  0.7013                 0.7014          0.7550                      0.6961
hiter-tproj signed text-jaccard loss-month K3_lr0.001_l20.0001          2361           0.7043                  0.6991                 0.6985          0.7483                      0.6932
```


### All variants

```
      model design           qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
      hiter signed         text edge-month K2_lr0.001_l20.0001          1411           0.7050                  0.6996                 0.6992          0.7525                      0.6951
      hiter signed         text loss-month  K2_lr0.01_l20.0001           101           0.7074                  0.7009                 0.7007          0.7532                      0.6958
      hiter signed         text       none  K2_lr0.001_l21e-05          1171           0.7048                  0.6986                 0.6979          0.7508                      0.6940
      hiter signed text-jaccard edge-month K2_lr0.001_l20.0001          1361           0.7051                  0.6991                 0.6986          0.7523                      0.6946
      hiter signed text-jaccard loss-month K3_lr0.001_l20.0001          1851           0.7071                  0.7019                 0.7019          0.7547                      0.6950
      hiter signed text-jaccard       none  K3_lr0.001_l21e-05          1881           0.7047                  0.6984                 0.6981          0.7516                      0.6938
 hiter-tpca signed         none edge-month K3_lr0.001_l20.0001          2161           0.7057                  0.6982                 0.6981          0.7521                      0.6937
 hiter-tpca signed         none loss-month K1_lr0.001_l20.0001           661           0.7075                  0.7008                 0.7007          0.7545                      0.6948
 hiter-tpca signed         none       none K2_lr0.001_l20.0001          1361           0.7052                  0.6984                 0.6979          0.7517                      0.6937
 hiter-tpca signed         text edge-month K3_lr0.001_l20.0001          2101           0.7059                  0.6993                 0.6989          0.7525                      0.6944
 hiter-tpca signed         text loss-month K1_lr0.001_l20.0001           661           0.7078                  0.7013                 0.7014          0.7550                      0.6961
 hiter-tpca signed         text       none K2_lr0.001_l20.0001          1371           0.7057                  0.6989                 0.6985          0.7521                      0.6943
 hiter-tpca signed text-jaccard edge-month  K2_lr0.001_l21e-05          1341           0.7055                  0.6983                 0.6980          0.7522                      0.6952
 hiter-tpca signed text-jaccard loss-month  K1_lr0.001_l21e-05           661           0.7076                  0.7009                 0.7009          0.7547                      0.6956
 hiter-tpca signed text-jaccard       none K2_lr0.001_l20.0001          1381           0.7052                  0.6985                 0.6981          0.7520                      0.6939
hiter-tproj signed         none edge-month K3_lr0.001_l20.0001          2101           0.7021                  0.6965                 0.6956          0.7457                      0.6924
hiter-tproj signed         none loss-month K3_lr0.001_l20.0001          2491           0.7043                  0.6990                 0.6985          0.7484                      0.6928
hiter-tproj signed         none       none K3_lr0.001_l20.0001          2151           0.7013                  0.6956                 0.6945          0.7442                      0.6899
hiter-tproj signed         text edge-month K3_lr0.001_l20.0001          2191           0.7022                  0.6964                 0.6955          0.7455                      0.6929
hiter-tproj signed         text loss-month K3_lr0.001_l20.0001          2791           0.7041                  0.6984                 0.6978          0.7477                      0.6931
hiter-tproj signed         text       none K3_lr0.001_l20.0001          2121           0.7012                  0.6955                 0.6944          0.7439                      0.6904
hiter-tproj signed text-jaccard edge-month K3_lr0.001_l20.0001          2111           0.7023                  0.6964                 0.6956          0.7455                      0.6926
hiter-tproj signed text-jaccard loss-month K3_lr0.001_l20.0001          2361           0.7043                  0.6991                 0.6985          0.7483                      0.6932
hiter-tproj signed text-jaccard       none K3_lr0.001_l20.0001          2401           0.7012                  0.6937                 0.6931          0.7437                      0.6893
```
