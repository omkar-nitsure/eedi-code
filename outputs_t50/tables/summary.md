# Eedi T34: right/wrong prediction, per-student accuracy

Refit = main result; train-only = robustness check. Every choice (grid point, epoch, variant) is by train-only validation per-student accuracy.


## S1

### Baselines

```
      baseline  val_acc_student  trainonly_test_acc_student  trainonly_test_auc  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc
always_correct           0.5155                      0.4954              0.5000                  0.4954                 0.4847          0.5000
  student_rate           0.6250                      0.6146              0.6718                  0.6200                 0.6240          0.6765
 question_rate           0.6284                      0.6167              0.6567                  0.6179                 0.6176          0.6586
   irt (C=100)           0.6933                      0.6819              0.7376                  0.6872                 0.6890          0.7426
```


### Plain models (no question graph, no temporal weighting)

```
         model design   qq temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
    hiter-tpca signed none     none  K2_lr0.01_l20.0001           131           0.7021                  0.6920                 0.6962          0.7510                      0.6886
   hiter-tproj signed none     none K3_lr0.001_l20.0001          1991           0.6985                  0.6915                 0.6942          0.7457                      0.6866
         hiter signed none     none  K3_lr0.01_l20.0001           211           0.7014                  0.6915                 0.6957          0.7502                      0.6861
 lightgcn-tpca signed none     none K3_lr0.001_l20.0001          1531           0.7017                  0.6942                 0.6978          0.7519                      0.6884
lightgcn-tproj signed none     none  K3_lr0.01_l20.0001           211           0.6973                  0.6904                 0.6931          0.7451                      0.6857
      lightgcn signed none     none K3_lr0.001_l20.0001          1591           0.7017                  0.6930                 0.6969          0.7506                      0.6880
```


### Variant chosen on validation, per model

```
         model design           qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
         hiter signed         leaf loss-month  K3_lr0.001_l21e-05          1721           0.7032                  0.6947                 0.6986          0.7534                      0.6884
    hiter-tpca signed         text loss-month   K2_lr0.01_l21e-05           101           0.7029                  0.6952                 0.6994          0.7535                      0.6904
   hiter-tproj signed text-jaccard loss-month K3_lr0.001_l20.0001          2251           0.7005                  0.6937                 0.6968          0.7490                      0.6868
      lightgcn signed         none loss-month K2_lr0.001_l20.0001           631           0.7030                  0.6939                 0.6981          0.7527                      0.6891
 lightgcn-tpca signed         text loss-month  K1_lr0.001_l21e-05           441           0.7037                  0.6960                 0.6996          0.7537                      0.6893
lightgcn-tproj signed         none loss-month K3_lr0.001_l20.0001          1691           0.7000                  0.6925                 0.6957          0.7478                      0.6861
```


### Variant chosen on validation, per model and edge design

```
         model design           qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
         hiter signed         leaf loss-month  K3_lr0.001_l21e-05          1721           0.7032                  0.6947                 0.6986          0.7534                      0.6884
    hiter-tpca signed         text loss-month   K2_lr0.01_l21e-05           101           0.7029                  0.6952                 0.6994          0.7535                      0.6904
   hiter-tproj signed text-jaccard loss-month K3_lr0.001_l20.0001          2251           0.7005                  0.6937                 0.6968          0.7490                      0.6868
      lightgcn signed         none loss-month K2_lr0.001_l20.0001           631           0.7030                  0.6939                 0.6981          0.7527                      0.6891
 lightgcn-tpca signed         text loss-month  K1_lr0.001_l21e-05           441           0.7037                  0.6960                 0.6996          0.7537                      0.6893
lightgcn-tproj signed         none loss-month K3_lr0.001_l20.0001          1691           0.7000                  0.6925                 0.6957          0.7478                      0.6861
```


### All variants

```
         model design           qq   temporal               point  refit_epochs  val_acc_student  refit_test_acc_student  refit_test_acc_pooled  refit_test_auc  trainonly_test_acc_student
         hiter signed      jaccard edge-month K3_lr0.001_l20.0001          1901           0.7020                  0.6935                 0.6969          0.7517                      0.6892
         hiter signed      jaccard loss-month K3_lr0.001_l20.0001          1961           0.7029                  0.6945                 0.6984          0.7533                      0.6881
         hiter signed      jaccard       none K3_lr0.001_l20.0001          1941           0.7015                  0.6935                 0.6967          0.7513                      0.6878
         hiter signed         leaf edge-month K3_lr0.001_l20.0001          2091           0.7026                  0.6943                 0.6973          0.7516                      0.6873
         hiter signed         leaf loss-month  K3_lr0.001_l21e-05          1721           0.7032                  0.6947                 0.6986          0.7534                      0.6884
         hiter signed         leaf       none K3_lr0.001_l20.0001          1941           0.7018                  0.6938                 0.6971          0.7513                      0.6878
         hiter signed         none edge-month K3_lr0.001_l20.0001          1931           0.7020                  0.6943                 0.6972          0.7514                      0.6881
         hiter signed         none loss-month  K3_lr0.001_l21e-05          1181           0.7025                  0.6947                 0.6987          0.7530                      0.6897
         hiter signed         none       none  K3_lr0.01_l20.0001           211           0.7014                  0.6915                 0.6957          0.7502                      0.6861
         hiter signed         text edge-month K3_lr0.001_l20.0001          1891           0.7020                  0.6939                 0.6972          0.7516                      0.6888
         hiter signed         text loss-month  K2_lr0.001_l21e-05           921           0.7026                  0.6946                 0.6986          0.7535                      0.6893
         hiter signed         text       none   K3_lr0.01_l21e-05           201           0.7014                  0.6911                 0.6956          0.7497                      0.6861
         hiter signed text-jaccard edge-month K3_lr0.001_l20.0001          1901           0.7019                  0.6942                 0.6972          0.7515                      0.6884
         hiter signed text-jaccard loss-month K2_lr0.001_l20.0001           931           0.7027                  0.6947                 0.6987          0.7535                      0.6894
         hiter signed text-jaccard       none K3_lr0.001_l20.0001          1971           0.7014                  0.6939                 0.6969          0.7513                      0.6880
    hiter-tpca signed         none edge-month  K3_lr0.001_l21e-05          1681           0.7021                  0.6936                 0.6970          0.7520                      0.6896
    hiter-tpca signed         none loss-month  K2_lr0.001_l21e-05           841           0.7027                  0.6956                 0.6993          0.7539                      0.6899
    hiter-tpca signed         none       none  K2_lr0.01_l20.0001           131           0.7021                  0.6920                 0.6962          0.7510                      0.6886
    hiter-tpca signed         text edge-month K3_lr0.001_l20.0001          1631           0.7019                  0.6939                 0.6974          0.7520                      0.6896
    hiter-tpca signed         text loss-month   K2_lr0.01_l21e-05           101           0.7029                  0.6952                 0.6994          0.7535                      0.6904
    hiter-tpca signed         text       none  K3_lr0.001_l21e-05          1631           0.7018                  0.6929                 0.6968          0.7514                      0.6882
    hiter-tpca signed text-jaccard edge-month K3_lr0.001_l20.0001          1651           0.7018                  0.6936                 0.6974          0.7521                      0.6894
    hiter-tpca signed text-jaccard loss-month K2_lr0.001_l20.0001           751           0.7028                  0.6954                 0.6992          0.7536                      0.6897
    hiter-tpca signed text-jaccard       none  K2_lr0.01_l20.0001           131           0.7021                  0.6924                 0.6964          0.7511                      0.6883
   hiter-tproj signed         none edge-month K3_lr0.001_l20.0001          1961           0.6990                  0.6923                 0.6953          0.7466                      0.6878
   hiter-tproj signed         none loss-month K2_lr0.001_l20.0001          1281           0.6984                  0.6923                 0.6951          0.7472                      0.6861
   hiter-tproj signed         none       none K3_lr0.001_l20.0001          1991           0.6985                  0.6915                 0.6942          0.7457                      0.6866
   hiter-tproj signed         text edge-month K3_lr0.001_l20.0001          2121           0.6992                  0.6920                 0.6950          0.7462                      0.6873
   hiter-tproj signed         text loss-month K3_lr0.001_l20.0001          2801           0.7003                  0.6929                 0.6958          0.7475                      0.6864
   hiter-tproj signed         text       none K3_lr0.001_l20.0001          2121           0.6988                  0.6914                 0.6942          0.7455                      0.6871
   hiter-tproj signed text-jaccard edge-month K3_lr0.001_l20.0001          2111           0.6987                  0.6920                 0.6947          0.7465                      0.6874
   hiter-tproj signed text-jaccard loss-month K3_lr0.001_l20.0001          2251           0.7005                  0.6937                 0.6968          0.7490                      0.6868
   hiter-tproj signed text-jaccard       none K3_lr0.001_l20.0001          1931           0.6983                  0.6914                 0.6940          0.7457                      0.6870
      lightgcn signed      jaccard edge-month K3_lr0.001_l20.0001          1581           0.7018                  0.6936                 0.6976          0.7516                      0.6884
      lightgcn signed      jaccard loss-month   K3_lr0.01_l21e-05           111           0.7028                  0.6943                 0.6986          0.7530                      0.6896
      lightgcn signed      jaccard       none K3_lr0.001_l20.0001          1621           0.7018                  0.6928                 0.6971          0.7510                      0.6875
      lightgcn signed         leaf edge-month  K3_lr0.001_l21e-05          1581           0.7021                  0.6935                 0.6972          0.7513                      0.6876
      lightgcn signed         leaf loss-month  K2_lr0.001_l21e-05           531           0.7028                  0.6943                 0.6984          0.7527                      0.6890
      lightgcn signed         leaf       none K3_lr0.001_l20.0001          1611           0.7023                  0.6927                 0.6971          0.7510                      0.6872
      lightgcn signed         none edge-month  K3_lr0.01_l20.0001           141           0.7012                  0.6913                 0.6949          0.7492                      0.6879
      lightgcn signed         none loss-month K2_lr0.001_l20.0001           631           0.7030                  0.6939                 0.6981          0.7527                      0.6891
      lightgcn signed         none       none K3_lr0.001_l20.0001          1591           0.7017                  0.6930                 0.6969          0.7506                      0.6880
      lightgcn signed         text edge-month  K2_lr0.01_l20.0001           101           0.7016                  0.6918                 0.6958          0.7495                      0.6876
      lightgcn signed         text loss-month K2_lr0.001_l20.0001           531           0.7029                  0.6940                 0.6980          0.7524                      0.6894
      lightgcn signed         text       none  K3_lr0.001_l21e-05          1491           0.7017                  0.6925                 0.6963          0.7504                      0.6878
      lightgcn signed text-jaccard edge-month  K2_lr0.01_l20.0001           101           0.7012                  0.6916                 0.6954          0.7492                      0.6873
      lightgcn signed text-jaccard loss-month   K3_lr0.01_l21e-05            71           0.7028                  0.6939                 0.6979          0.7512                      0.6888
      lightgcn signed text-jaccard       none K3_lr0.001_l20.0001          1611           0.7017                  0.6933                 0.6971          0.7508                      0.6875
 lightgcn-tpca signed         none edge-month  K3_lr0.01_l20.0001           151           0.7017                  0.6938                 0.6975          0.7514                      0.6890
 lightgcn-tpca signed         none loss-month  K1_lr0.001_l21e-05           451           0.7037                  0.6956                 0.6994          0.7535                      0.6891
 lightgcn-tpca signed         none       none K3_lr0.001_l20.0001          1531           0.7017                  0.6942                 0.6978          0.7519                      0.6884
 lightgcn-tpca signed         text edge-month K3_lr0.001_l20.0001          1661           0.7017                  0.6948                 0.6976          0.7523                      0.6896
 lightgcn-tpca signed         text loss-month  K1_lr0.001_l21e-05           441           0.7037                  0.6960                 0.6996          0.7537                      0.6893
 lightgcn-tpca signed         text       none K3_lr0.001_l20.0001          1501           0.7016                  0.6938                 0.6975          0.7521                      0.6886
 lightgcn-tpca signed text-jaccard edge-month K3_lr0.001_l20.0001          1341           0.7017                  0.6937                 0.6974          0.7515                      0.6897
 lightgcn-tpca signed text-jaccard loss-month  K1_lr0.001_l21e-05           451           0.7036                  0.6957                 0.6995          0.7536                      0.6894
 lightgcn-tpca signed text-jaccard       none K3_lr0.001_l20.0001          1571           0.7014                  0.6941                 0.6978          0.7521                      0.6882
lightgcn-tproj signed         none edge-month K3_lr0.001_l20.0001          1801           0.6982                  0.6921                 0.6942          0.7459                      0.6867
lightgcn-tproj signed         none loss-month K3_lr0.001_l20.0001          1691           0.7000                  0.6925                 0.6957          0.7478                      0.6861
lightgcn-tproj signed         none       none  K3_lr0.01_l20.0001           211           0.6973                  0.6904                 0.6931          0.7451                      0.6857
lightgcn-tproj signed         text edge-month K3_lr0.001_l20.0001          1641           0.6981                  0.6922                 0.6942          0.7460                      0.6874
lightgcn-tproj signed         text loss-month K3_lr0.001_l20.0001          1481           0.6996                  0.6932                 0.6960          0.7482                      0.6870
lightgcn-tproj signed         text       none K3_lr0.001_l20.0001          1571           0.6970                  0.6914                 0.6935          0.7451                      0.6856
lightgcn-tproj signed text-jaccard edge-month K3_lr0.001_l20.0001          1771           0.6983                  0.6921                 0.6941          0.7459                      0.6865
lightgcn-tproj signed text-jaccard loss-month K3_lr0.001_l20.0001          1481           0.6997                  0.6934                 0.6962          0.7484                      0.6866
lightgcn-tproj signed text-jaccard       none K3_lr0.001_l20.0001          1581           0.6972                  0.6914                 0.6936          0.7452                      0.6857
```
