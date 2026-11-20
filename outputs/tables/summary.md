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
   model   design   qq temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
    jgcf   signed none     none K1_lr0.001_l20.0001           621           0.7042                  0.6985                 0.6982          0.7507                      0.6946
    jgcf unsigned none     none  K1_lr0.01_l20.0001           101           0.6977                  0.6877                 0.6870          0.7384                      0.6794
lightgcn   signed none     none K3_lr0.001_l20.0001          1841           0.7052                  0.6981                 0.6977          0.7508                      0.6925
lightgcn unsigned none     none K2_lr0.001_l20.0001          1281           0.7041                  0.6962                 0.6959          0.7477                      0.6882
```


### Variant chosen on validation, per model

```
   model design   qq  temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
    jgcf signed none loss-week K1_lr0.001_l20.0001           231           0.7076                  0.7009                 0.7007          0.7537                      0.6963
lightgcn signed leaf loss-week K1_lr0.001_l20.0001           401           0.7090                  0.7018                 0.7016          0.7543                      0.6959
```


### Variant chosen on validation, per model and edge design

```
   model   design   qq  temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
    jgcf   signed none loss-week K1_lr0.001_l20.0001           231           0.7076                  0.7009                 0.7007          0.7537                      0.6963
    jgcf unsigned none loss-week   K2_lr0.01_l21e-05          2721           0.7018                  0.6943                 0.6937          0.7462                      0.6500
lightgcn   signed leaf loss-week K1_lr0.001_l20.0001           401           0.7090                  0.7018                 0.7016          0.7543                      0.6959
lightgcn unsigned none loss-week K2_lr0.001_l20.0001           881           0.7058                  0.6987                 0.6982          0.7488                      0.6885
```


### All variants

```
   model   design      qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
    jgcf   signed jaccard edge-month K1_lr0.001_l20.0001           411           0.7039                  0.6986                 0.6984          0.7509                      0.6957
    jgcf   signed jaccard  edge-week K1_lr0.001_l20.0001           401           0.7037                  0.6988                 0.6986          0.7508                      0.6963
    jgcf   signed jaccard loss-month  K1_lr0.001_l21e-05           361           0.7055                  0.7009                 0.7006          0.7530                      0.6944
    jgcf   signed jaccard  loss-week  K1_lr0.001_l21e-05           321           0.7064                  0.7006                 0.7003          0.7531                      0.6950
    jgcf   signed jaccard       none K1_lr0.001_l20.0001           391           0.7041                  0.6979                 0.6978          0.7503                      0.6950
    jgcf   signed    leaf edge-month K1_lr0.001_l20.0001           401           0.7043                  0.6984                 0.6984          0.7509                      0.6960
    jgcf   signed    leaf  edge-week  K1_lr0.001_l21e-05           401           0.7040                  0.6986                 0.6985          0.7509                      0.6961
    jgcf   signed    leaf loss-month K1_lr0.001_l20.0001           371           0.7056                  0.7009                 0.7009          0.7533                      0.6946
    jgcf   signed    leaf  loss-week  K1_lr0.001_l21e-05           351           0.7067                  0.7004                 0.7000          0.7533                      0.6945
    jgcf   signed    leaf       none K1_lr0.001_l20.0001           431           0.7042                  0.6985                 0.6984          0.7507                      0.6944
    jgcf   signed    none edge-month  K2_lr0.001_l21e-05          2601           0.7048                  0.6998                 0.6998          0.7478                      0.6993
    jgcf   signed    none  edge-week K2_lr0.001_l20.0001           551           0.7051                  0.6984                 0.6982          0.7437                      0.6994
    jgcf   signed    none loss-month  K1_lr0.001_l21e-05           441           0.7066                  0.7001                 0.7001          0.7533                      0.6956
    jgcf   signed    none  loss-week K1_lr0.001_l20.0001           231           0.7076                  0.7009                 0.7007          0.7537                      0.6963
    jgcf   signed    none       none K1_lr0.001_l20.0001           621           0.7042                  0.6985                 0.6982          0.7507                      0.6946
    jgcf unsigned jaccard edge-month   K3_lr0.01_l21e-05          2991           0.6414                  0.6357                 0.6393          0.6800                      0.5141
    jgcf unsigned jaccard  edge-week   K2_lr0.01_l21e-05          1541           0.6457                  0.6374                 0.6356          0.6808                      0.5102
    jgcf unsigned jaccard loss-month   K3_lr0.01_l21e-05          2961           0.6527                  0.6463                 0.6495          0.6907                      0.5489
    jgcf unsigned jaccard  loss-week   K3_lr0.01_l21e-05          2961           0.6536                  0.6403                 0.6430          0.6811                      0.5489
    jgcf unsigned jaccard       none   K3_lr0.01_l21e-05          2781           0.6410                  0.6380                 0.6406          0.6794                      0.5783
    jgcf unsigned    leaf edge-month   K3_lr0.01_l21e-05          2991           0.6423                  0.6381                 0.6400          0.6841                      0.5116
    jgcf unsigned    leaf  edge-week   K3_lr0.01_l21e-05          2941           0.6485                  0.6406                 0.6430          0.6871                      0.4941
    jgcf unsigned    leaf loss-month   K3_lr0.01_l21e-05          2951           0.6527                  0.6502                 0.6536          0.6942                      0.5469
    jgcf unsigned    leaf  loss-week   K3_lr0.01_l21e-05          2961           0.6549                  0.6449                 0.6480          0.6875                      0.5417
    jgcf unsigned    leaf       none   K3_lr0.01_l21e-05          2941           0.6479                  0.6381                 0.6406          0.6807                      0.5634
    jgcf unsigned    none edge-month  K1_lr0.01_l20.0001           101           0.6985                  0.6903                 0.6899          0.7411                      0.6796
    jgcf unsigned    none  edge-week   K1_lr0.01_l21e-05           101           0.6985                  0.6905                 0.6898          0.7407                      0.6741
    jgcf unsigned    none loss-month   K2_lr0.01_l21e-05          2961           0.7009                  0.6928                 0.6918          0.7475                      0.6551
    jgcf unsigned    none  loss-week   K2_lr0.01_l21e-05          2721           0.7018                  0.6943                 0.6937          0.7462                      0.6500
    jgcf unsigned    none       none  K1_lr0.01_l20.0001           101           0.6977                  0.6877                 0.6870          0.7384                      0.6794
lightgcn   signed jaccard edge-month K3_lr0.001_l20.0001          1861           0.7057                  0.6986                 0.6985          0.7517                      0.6938
lightgcn   signed jaccard  edge-week K3_lr0.001_l20.0001          1761           0.7062                  0.6990                 0.6988          0.7522                      0.6951
lightgcn   signed jaccard loss-month  K3_lr0.001_l21e-05          1401           0.7080                  0.7010                 0.7011          0.7542                      0.6954
lightgcn   signed jaccard  loss-week K1_lr0.001_l20.0001           401           0.7089                  0.7018                 0.7016          0.7542                      0.6958
lightgcn   signed jaccard       none K3_lr0.001_l20.0001          1821           0.7054                  0.6988                 0.6986          0.7511                      0.6931
lightgcn   signed    leaf edge-month K3_lr0.001_l20.0001          1881           0.7056                  0.6994                 0.6991          0.7518                      0.6936
lightgcn   signed    leaf  edge-week  K2_lr0.001_l21e-05          1211           0.7060                  0.6986                 0.6983          0.7516                      0.6949
lightgcn   signed    leaf loss-month K3_lr0.001_l20.0001          1401           0.7078                  0.7011                 0.7011          0.7546                      0.6955
lightgcn   signed    leaf  loss-week K1_lr0.001_l20.0001           401           0.7090                  0.7018                 0.7016          0.7543                      0.6959
lightgcn   signed    leaf       none K3_lr0.001_l20.0001          1681           0.7053                  0.6998                 0.6993          0.7512                      0.6941
lightgcn   signed    none edge-month K2_lr0.001_l20.0001          1131           0.7050                  0.6990                 0.6983          0.7507                      0.6943
lightgcn   signed    none  edge-week K2_lr0.001_l20.0001          1141           0.7054                  0.6992                 0.6987          0.7514                      0.6952
lightgcn   signed    none loss-month K3_lr0.001_l20.0001          1441           0.7075                  0.7010                 0.7009          0.7541                      0.6953
lightgcn   signed    none  loss-week K3_lr0.001_l20.0001          1291           0.7085                  0.7012                 0.7010          0.7542                      0.6952
lightgcn   signed    none       none K3_lr0.001_l20.0001          1841           0.7052                  0.6981                 0.6977          0.7508                      0.6925
lightgcn unsigned jaccard edge-month K2_lr0.001_l20.0001          1141           0.7037                  0.6972                 0.6965          0.7481                      0.6866
lightgcn unsigned jaccard  edge-week K2_lr0.001_l20.0001          1141           0.7037                  0.6964                 0.6955          0.7477                      0.6824
lightgcn unsigned jaccard loss-month K2_lr0.001_l20.0001           961           0.7053                  0.6992                 0.6990          0.7509                      0.6909
lightgcn unsigned jaccard  loss-week K2_lr0.001_l20.0001           921           0.7051                  0.6992                 0.6988          0.7488                      0.6869
lightgcn unsigned jaccard       none K2_lr0.001_l20.0001          1231           0.7040                  0.6968                 0.6964          0.7479                      0.6881
lightgcn unsigned    leaf edge-month K2_lr0.001_l20.0001          1161           0.7039                  0.6972                 0.6964          0.7480                      0.6861
lightgcn unsigned    leaf  edge-week K2_lr0.001_l20.0001          1241           0.7042                  0.6962                 0.6954          0.7473                      0.6807
lightgcn unsigned    leaf loss-month K2_lr0.001_l20.0001           971           0.7052                  0.6992                 0.6990          0.7509                      0.6907
lightgcn unsigned    leaf  loss-week K2_lr0.001_l20.0001           901           0.7048                  0.6991                 0.6986          0.7485                      0.6860
lightgcn unsigned    leaf       none  K2_lr0.001_l21e-05          1201           0.7039                  0.6970                 0.6966          0.7474                      0.6877
lightgcn unsigned    none edge-month K2_lr0.001_l20.0001          1231           0.7040                  0.6972                 0.6968          0.7484                      0.6863
lightgcn unsigned    none  edge-week K2_lr0.001_l20.0001          1211           0.7044                  0.6968                 0.6966          0.7483                      0.6840
lightgcn unsigned    none loss-month K2_lr0.001_l20.0001           961           0.7058                  0.6992                 0.6988          0.7506                      0.6908
lightgcn unsigned    none  loss-week K2_lr0.001_l20.0001           881           0.7058                  0.6987                 0.6982          0.7488                      0.6885
lightgcn unsigned    none       none K2_lr0.001_l20.0001          1281           0.7041                  0.6962                 0.6959          0.7477                      0.6882
```


## S2

### Baselines

```
      baseline  val_acc_student  trainonly_test_acc_student  trainonly_test_auc  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc
always_correct           0.5026                      0.4874              0.5000                  0.4874                 0.4805          0.5000
  student_rate           0.6272                      0.6185              0.6740                  0.6241                 0.6255          0.6781
 question_rate           0.6254                      0.6211              0.6572                  0.6217                 0.6178          0.6583
   irt (C=100)           0.6954                      0.6884              0.7390                  0.6920                 0.6912          0.7434
```


### Plain models (no question graph, no temporal weighting)

```
   model   design   qq temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
    jgcf   signed none     none   K2_lr0.01_l21e-05           431           0.7054                  0.7004                 0.7000          0.7490                      0.6980
    jgcf unsigned none     none   K2_lr0.01_l21e-05          2781           0.7009                  0.6954                 0.6946          0.7467                      0.6761
lightgcn   signed none     none K3_lr0.001_l20.0001          1661           0.7056                  0.7000                 0.6996          0.7525                      0.6962
lightgcn unsigned none     none K2_lr0.001_l20.0001          1111           0.7047                  0.6995                 0.6992          0.7494                      0.6924
```


### Variant chosen on validation, per model

```
   model design   qq  temporal              point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
    jgcf signed none loss-week  K3_lr0.01_l21e-05           831           0.7078                  0.7009                 0.7011          0.7523                      0.6964
lightgcn signed none loss-week K3_lr0.01_l20.0001           141           0.7087                  0.7014                 0.7016          0.7546                      0.6964
```


### Variant chosen on validation, per model and edge design

```
   model   design   qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
    jgcf   signed none  loss-week   K3_lr0.01_l21e-05           831           0.7078                  0.7009                 0.7011          0.7523                      0.6964
    jgcf unsigned none loss-month   K2_lr0.01_l21e-05          2781           0.7028                  0.6963                 0.6960          0.7484                      0.6594
lightgcn   signed none  loss-week  K3_lr0.01_l20.0001           141           0.7087                  0.7014                 0.7016          0.7546                      0.6964
lightgcn unsigned none loss-month K2_lr0.001_l20.0001          1111           0.7064                  0.7005                 0.7002          0.7519                      0.6937
```


### All variants

```
   model   design      qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
    jgcf   signed jaccard edge-month  K1_lr0.001_l21e-05           421           0.7054                  0.6993                 0.6992          0.7518                      0.6961
    jgcf   signed jaccard  edge-week K1_lr0.001_l20.0001           421           0.7056                  0.6990                 0.6990          0.7519                      0.6967
    jgcf   signed jaccard loss-month K1_lr0.001_l20.0001           371           0.7068                  0.7023                 0.7024          0.7544                      0.6964
    jgcf   signed jaccard  loss-week K1_lr0.001_l20.0001           331           0.7077                  0.7021                 0.7020          0.7547                      0.6966
    jgcf   signed jaccard       none K1_lr0.001_l20.0001           431           0.7052                  0.6997                 0.6995          0.7515                      0.6956
    jgcf   signed    leaf edge-month K1_lr0.001_l20.0001           421           0.7055                  0.6995                 0.6995          0.7520                      0.6961
    jgcf   signed    leaf  edge-week K1_lr0.001_l20.0001           421           0.7057                  0.6989                 0.6990          0.7521                      0.6966
    jgcf   signed    leaf loss-month K1_lr0.001_l20.0001           381           0.7070                  0.7022                 0.7023          0.7544                      0.6965
    jgcf   signed    leaf  loss-week  K1_lr0.001_l21e-05           331           0.7073                  0.7020                 0.7020          0.7548                      0.6957
    jgcf   signed    leaf       none K1_lr0.001_l20.0001           431           0.7053                  0.6994                 0.6994          0.7518                      0.6957
    jgcf   signed    none edge-month K2_lr0.001_l20.0001          2411           0.7064                  0.7019                 0.7020          0.7498                      0.7012
    jgcf   signed    none  edge-week  K3_lr0.01_l20.0001          1681           0.7070                  0.7018                 0.7018          0.7533                      0.7005
    jgcf   signed    none loss-month   K3_lr0.01_l21e-05          1001           0.7071                  0.7012                 0.7008          0.7516                      0.6965
    jgcf   signed    none  loss-week   K3_lr0.01_l21e-05           831           0.7078                  0.7009                 0.7011          0.7523                      0.6964
    jgcf   signed    none       none   K2_lr0.01_l21e-05           431           0.7054                  0.7004                 0.7000          0.7490                      0.6980
    jgcf unsigned jaccard edge-month   K3_lr0.01_l21e-05          3000           0.6517                  0.6463                 0.6492          0.6920                      0.5179
    jgcf unsigned jaccard  edge-week   K3_lr0.01_l21e-05          2941           0.6590                  0.6547                 0.6554          0.6989                      0.5087
    jgcf unsigned jaccard loss-month   K3_lr0.01_l21e-05          2941           0.6483                  0.6440                 0.6468          0.6858                      0.5528
    jgcf unsigned jaccard  loss-week   K3_lr0.01_l21e-05          2951           0.6420                  0.6329                 0.6365          0.6725                      0.5381
    jgcf unsigned jaccard       none   K3_lr0.01_l21e-05          2961           0.6473                  0.6417                 0.6441          0.6844                      0.5576
    jgcf unsigned    leaf edge-month   K3_lr0.01_l21e-05          2951           0.6503                  0.6456                 0.6480          0.6905                      0.5168
    jgcf unsigned    leaf  edge-week   K3_lr0.01_l21e-05          2941           0.6568                  0.6538                 0.6542          0.6968                      0.5115
    jgcf unsigned    leaf loss-month   K3_lr0.01_l21e-05          2931           0.6489                  0.6427                 0.6444          0.6882                      0.5250
    jgcf unsigned    leaf  loss-week   K3_lr0.01_l21e-05          2951           0.6480                  0.6407                 0.6447          0.6804                      0.5297
    jgcf unsigned    leaf       none   K3_lr0.01_l21e-05          2951           0.6483                  0.6405                 0.6432          0.6791                      0.5486
    jgcf unsigned    none edge-month K1_lr0.001_l20.0001           751           0.7025                  0.6959                 0.6954          0.7473                      0.6842
    jgcf unsigned    none  edge-week K1_lr0.001_l20.0001           751           0.7018                  0.6960                 0.6956          0.7469                      0.6778
    jgcf unsigned    none loss-month   K2_lr0.01_l21e-05          2781           0.7028                  0.6963                 0.6960          0.7484                      0.6594
    jgcf unsigned    none  loss-week   K2_lr0.01_l21e-05          1271           0.7023                  0.6948                 0.6940          0.7464                      0.6685
    jgcf unsigned    none       none   K2_lr0.01_l21e-05          2781           0.7009                  0.6954                 0.6946          0.7467                      0.6761
lightgcn   signed jaccard edge-month  K3_lr0.001_l21e-05          1501           0.7064                  0.7001                 0.6999          0.7528                      0.6973
lightgcn   signed jaccard  edge-week  K3_lr0.001_l21e-05          1491           0.7062                  0.7004                 0.7004          0.7531                      0.6973
lightgcn   signed jaccard loss-month K1_lr0.001_l20.0001           431           0.7077                  0.7020                 0.7020          0.7547                      0.6965
lightgcn   signed jaccard  loss-week   K3_lr0.01_l21e-05            81           0.7086                  0.7026                 0.7028          0.7548                      0.6983
lightgcn   signed jaccard       none K3_lr0.001_l20.0001          1701           0.7059                  0.6997                 0.6994          0.7525                      0.6953
lightgcn   signed    leaf edge-month  K3_lr0.01_l20.0001           141           0.7063                  0.6998                 0.6994          0.7517                      0.6972
lightgcn   signed    leaf  edge-week K3_lr0.001_l20.0001          1351           0.7059                  0.7003                 0.7000          0.7526                      0.6972
lightgcn   signed    leaf loss-month K1_lr0.001_l20.0001           431           0.7077                  0.7021                 0.7022          0.7547                      0.6965
lightgcn   signed    leaf  loss-week  K3_lr0.01_l20.0001           141           0.7086                  0.7015                 0.7016          0.7546                      0.6958
lightgcn   signed    leaf       none K3_lr0.001_l20.0001          1691           0.7056                  0.6999                 0.6996          0.7525                      0.6952
lightgcn   signed    none edge-month K3_lr0.001_l20.0001          1631           0.7060                  0.7000                 0.6997          0.7530                      0.6966
lightgcn   signed    none  edge-week K3_lr0.001_l20.0001          1701           0.7061                  0.7000                 0.6998          0.7532                      0.6972
lightgcn   signed    none loss-month K1_lr0.001_l20.0001           431           0.7077                  0.7020                 0.7019          0.7540                      0.6963
lightgcn   signed    none  loss-week  K3_lr0.01_l20.0001           141           0.7087                  0.7014                 0.7016          0.7546                      0.6964
lightgcn   signed    none       none K3_lr0.001_l20.0001          1661           0.7056                  0.7000                 0.6996          0.7525                      0.6962
lightgcn unsigned jaccard edge-month K2_lr0.001_l20.0001          1151           0.7049                  0.6991                 0.6988          0.7499                      0.6913
lightgcn unsigned jaccard  edge-week K2_lr0.001_l20.0001          1231           0.7052                  0.6989                 0.6984          0.7500                      0.6885
lightgcn unsigned jaccard loss-month K2_lr0.001_l20.0001          1131           0.7059                  0.6996                 0.6995          0.7513                      0.6925
lightgcn unsigned jaccard  loss-week K2_lr0.001_l20.0001          1011           0.7039                  0.6986                 0.6987          0.7489                      0.6889
lightgcn unsigned jaccard       none K2_lr0.001_l20.0001          1121           0.7044                  0.6989                 0.6985          0.7492                      0.6918
lightgcn unsigned    leaf edge-month K2_lr0.001_l20.0001          1171           0.7049                  0.6992                 0.6989          0.7498                      0.6907
lightgcn unsigned    leaf  edge-week K2_lr0.001_l20.0001          1081           0.7046                  0.6983                 0.6980          0.7500                      0.6870
lightgcn unsigned    leaf loss-month K2_lr0.001_l20.0001          1121           0.7058                  0.6996                 0.6993          0.7511                      0.6923
lightgcn unsigned    leaf  loss-week K2_lr0.001_l20.0001          1131           0.7040                  0.6969                 0.6971          0.7483                      0.6874
lightgcn unsigned    leaf       none K2_lr0.001_l20.0001          1131           0.7044                  0.6989                 0.6986          0.7491                      0.6913
lightgcn unsigned    none edge-month  K2_lr0.01_l20.0001           141           0.7049                  0.6977                 0.6973          0.7488                      0.6900
lightgcn unsigned    none  edge-week K2_lr0.001_l20.0001          1141           0.7054                  0.6990                 0.6987          0.7507                      0.6899
lightgcn unsigned    none loss-month K2_lr0.001_l20.0001          1111           0.7064                  0.7005                 0.7002          0.7519                      0.6937
lightgcn unsigned    none  loss-week K2_lr0.001_l20.0001          1071           0.7058                  0.6986                 0.6989          0.7497                      0.6915
lightgcn unsigned    none       none K2_lr0.001_l20.0001          1111           0.7047                  0.6995                 0.6992          0.7494                      0.6924
```
