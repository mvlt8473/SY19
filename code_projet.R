# ==============================================================================
library(tidyverse)
library(caret)
library(doParallel)
library(klaR)
library(mgcv)


n_cores <- detectCores() - 1 
cl <- makePSOCKcluster(n_cores)
registerDoParallel(cl)
cat(paste(" Cluster activé sur", n_cores, "coeurs.\n"))



# ======================regression=================

reg.data = read.table("TP5_a25_reg_app.txt")
X <- model.matrix(y ~ . , data = reg.data)[, -1]
#X = as.data.frame(X)
y = reg.data$y


####################### methode non lineaire #######################

###### KNN
hist(y)
boxplot(y,main = 'distribution de Y')



########################## linear model ######################


#model.lm = lm(y~.,data = reg.data)
#Residual standard error: 11.15 on 399 degrees of freedom
#Multiple R-squared:  0.9741,	Adjusted R-squared:  0.9677 
#F-statistic: 150.3 on 100 and 399 DF,  p-value: < 2.2e-16

set.seed(123)
n <- nrow(X)
K = 10
K_in = 5
fold_idx <- sample(rep(1:K, length.out = n))


MSE_OLS = numeric(K)
MSE_lasso = numeric(K)
MSE_ridge = numeric(K)
MSE_elastic =numeric(K)

best_lambda.lasso = numeric(K)
best_lambda.ridge = numeric(K)
alpha = seq(0, 1, by = 0.1) # 0->ridge / 1-> alpha
best_alpha = numeric(K)
best_lambda.elastic = numeric(K)


#CV pour lineaire, lasso, ridge,  elastic

for (k in 1:K){
  train_idx = which(fold_idx != k)
  test_idx = which(fold_idx == k)
  X_train <- X[train_idx, ]
  y_train <- y[train_idx]
  X_test <- X[test_idx, ]
  y_test <- y[test_idx]
  
  # lm OLS
  lm.fit = lm(y ~ ., data = data.frame(y = y_train, X_train))
  y_pred.lm = predict(lm.fit, newdata = as.data.frame(X_test))
  MSE_OLS[k] = mean((y_pred.lm-y_test)^2)
  
  ###############lasso regression
  #nested CV
  cv.lasso <- cv.glmnet(X_train, y_train, alpha = 1, 
                        nfolds = K_in, standardize = TRUE)  
  #plot(cv.out)
  best_lambda.lasso[k] <- cv.lasso$lambda.min
  pred.lasso = predict(cv.lasso, newx = X_test, s = "lambda.min")
  MSE_lasso[k] = mean((pred.lasso-y_test)^2)
  
  ###############ridge regression
  #nested CV
  cv.ridge <- cv.glmnet(X_train, y_train, alpha = 0, 
                        nfolds = K_in, standardize = TRUE)  
  best_lambda.ridge[k] <- cv.ridge$lambda.min
  pred.ridge = predict(cv.ridge, newx = X_test, s = "lambda.min")
  MSE_ridge[k] = mean((pred.ridge-y_test)^2)
  
  #############elastic regression
  #nested CV
  # on cherche le meilleur alpha et lambda par CV
  models = lapply(alpha, function (a) cv.glmnet(X_train, y_train, alpha = a, 
                                                nfolds = K_in, standardize = TRUE))
  rmse.model = lapply(models, function(a) sqrt(min(a$cvm)))
  idx_best = which.min(rmse.model)
  best_elastic = models[[idx_best]]
  best_alpha[k] = alpha[idx_best]
  best_lambda.elastic[k] = best_elastic$lambda.min
  
  pred.elastic = predict(best_elastic, newx = X_test, s = "lambda.min")
  MSE_elastic[k] = mean((pred.elastic-y_test)^2)
}
#evaluation et modele finale pour OLS
MSE.lm = mean(MSE_OLS) #155.6596
RMSE.lm = sqrt(MSE.lm) # 12.47636
se.lm = sd(MSE_OLS)/sqrt(K) #9.15633
fit.lm = lm(y~., data = reg.data)

#evaluation et modele finale pour lasso
MSE.lasso = mean(MSE_lasso) #151.5598
RMSE.lasso = sqrt(MSE.lasso)#12.31096
se.lasso = sd(MSE_lasso)/sqrt(K) #8.084742
fit.lasso = glmnet(X,y,alpha = 1, standardize = TRUE)

#evaluation et modele finale pour ridge
MSE.ridge = mean(MSE_ridge) #164.8626
RMSE.ridge = sqrt(MSE.ridge) #12.83988
se.ridge = sd(MSE_ridge)/sqrt(K) #9.320479
fit.ridge = glmnet(X,y,alpha = 0, standardize = TRUE)

#evaluation et modele finale pour elastique
MSE.elastic = mean(MSE_elastic) #153.2878
RMSE.elastic = sqrt(MSE.elastic) #12.38094
se.elastic = sd(MSE_elastic)/sqrt(K) #7.977113
models = lapply(alpha, function (a) cv.glmnet(X, y, alpha = a, 
                                              nfolds = K, standardize = TRUE)) #????? retrainning ?
rmse.model = lapply(models, function(a) sqrt(min(a$cvm)))
idx_best = which.min(rmse.model)
fit.elastic = models[[idx_best]]



plot(best_lambda.lasso, main = "lambda de lasso",type = "o", 
     xlab = "N", ylab = "best_lambda")

plot(best_lambda.ridge, main = "lambda de ridge",type = "o", 
     xlab = "N", ylab = "best_lambda")

plot(best_lambda.elastic, main = "lambda de elastic",type = "o", col = "blue",
     xlab = "N", ylab = "best_lambda")
text(x = 1:length(best_lambda.elastic),                     
     y = best_lambda.elastic,                               
     labels = round(best_lambda.elastic, 3),                 
     pos = 3, cex = 0.8, col = "blue")# position de texte, pos=3 est au-dessusv  


plot(best_alpha, main = "alpha",type = "o",col = "red" ,
     xlab = "N", ylab = "best_alpha")
text(x = 1:length(best_alpha),                     
     y = best_alpha,                               
     labels = round(best_alpha, 3),                 
     pos = 3, cex = 0.8, col = "red") 






########################## GAM ################
# construire la formulaire
predictors <- setdiff(names(reg.data), "y")
smooth_terms <- paste0("s(", predictors, ", k=10, bs='ts')")  
form_str <- paste("y ~", paste(smooth_terms, collapse = " + "))
formula_gam <- as.formula(form_str)


MSE_GAM = numeric(K)
# CV pour gam
for (k in 1:K){
  train_idx = which(fold_idx != k)
  test_idx = which(fold_idx == k)
  y_test <- y[test_idx]
  
  # gam
  gam.fit = bam(formula_gam, data = reg.data[train_idx,], method = 'fREML',discrete = TRUE, select = TRUE)
  y_pred.gam = predict(gam.fit, newdata = reg.data[test_idx,])
  MSE_GAM[k] = mean((y_pred.gam-y_test)^2)
}
MSE.gam = mean(MSE_GAM) # 135.4807
RMSE.gam = sqrt(MSE.gam) #11.6396

fit.gam <- gam(formula_gam, data = reg.data, method = 'REML', select = TRUE)


#################### random forest ################
fit.RF = ranger(
  formula = y ~ .,
  reg.data,
  num.trees = 800,
  importance = "none",
  seed = 123,
  num.threads = parallel::detectCores() - 2,
  oob.error = TRUE
)

RMSE.RF = fit.RF$prediction.error # 2443.468

task = makeRegrTask(data = reg.data, target = "y")

library(tuneRanger)

tune.RF <- tuneRanger(task,num.trees = 800, show.info = FALSE)

best_parms_RF = tune.RF$recommended.pars

fit.RF.refit = ranger(
  y ~ .,
  reg.data,
  num.trees     = 1000,                
  mtry          = best_parms_RF$mtry,
  min.node.size = best_parms_RF$min.node.size,
  sample.fraction = best_parms_RF$sample.fraction,
  splitrule     = best_parms_RF$splitrule,
  oob.error     = TRUE,
  seed          = 123,
  num.threads = parallel::detectCores() - 2
)

RMSE.RF.refit = fit.RF.refit$prediction.error # 1962.904


#---------------------gam avec lasso 1se reduction---------
####### glmnet
# selecter les variables
set.seed(123)
cvfit <- cv.glmnet(
  X, y,
  alpha = 1,              
  nfolds = 10,            
  family = "gaussian"     
)

# CV curve
plot(cvfit)
cvfit$lambda.min   
cvfit$lambda.1se   

#  lambda.min
coef_min <- coef(cvfit, s = "lambda.min")
#  lambda.1se
coef_1se <- coef(cvfit, s = "lambda.1se")

idx_nz_1se <- which(coef_1se != 0)   # inclure intercept

# select variable en utilisant 1-se regle
vars_selected_no_intercept_1se <- setdiff(rownames(coef_1se)[idx_nz_1se], "(Intercept)")
X_1se <- X[,vars_selected_no_intercept_1se]
dat_1se <- data.frame(X_1se)
dat_1se$y <- y

# regression avec donnes X_1se 
predictors_1se <- setdiff(names(dat_1se), "y")
smooth_terms_1se <- paste0("s(", predictors_1se, ", k=5, bs='ts')")  
form_str_1se <- paste("y ~", paste(smooth_terms_1se, collapse = " + "))
formula_gam_1se <- as.formula(form_str_1se)


MSE_GAM_1se = numeric(K)

for (k in 1:K){
  train_idx = which(fold_idx != k)
  test_idx = which(fold_idx == k)
  y_test <- y[test_idx]
  
  # gam
  gam.fit.1se = bam(formula_gam_1se, data = dat_1se[train_idx,], method = 'fREML',discrete = TRUE, select = TRUE)
  y_pred.gam = predict(gam.fit.1se, newdata = dat_1se[test_idx,])
  MSE_GAM_1se[k] = mean((y_pred.gam-y_test)^2)
}

MSE.GAM_1se <- mean(MSE_GAM_1se)

########## MoE qpres reduction
# glm
K_values <- 1:5
bic_results <- numeric(length(K_values))
for (k in K_values) {
  moe_fit <- flexmix(y ~ ., data = dat_1se, k = k, model = FLXMRglm())
  bic_results[k] <- BIC(moe_fit)
}

# selecter K via BIC
best_K_bic <- K_values[which.min(bic_results)]

MSE_moe <- numeric(K)

for (k in 1:K){
  train_idx = which(fold_idx != k)
  test_idx = which(fold_idx == k)
  y_test <- y[test_idx]
  
  
  moe_fit <- flexmix(y ~ ., data = dat_1se[train_idx,], k = best_K_bic, model = FLXMRglm())
  # posterior possibility
  # post <- posterior(moe_fit, newdata = dat_1se[test_idx,])
  # ici y_pred est une  liste à k, donnee par chaque composant
  #y_pred = predict(moe_fit, newdata = dat_1se[test_idx,])
  #y_pred <- as.data.frame(y_pred)
  # on obtien le pred par moyen en poid de posterior prob 
  #y_pred <- rowSums(y_pred*post)
  y_pred = predict(moe_fit, newdata = dat_1se[test_idx,],aggregate = TRUE, type = "response")
  MSE_moe[k] = mean((y_pred[[1]]-y_test)^2)
}

MSE.moe <- mean(MSE_moe)




#================================classification==============================
cls.data <- read.table("TP5_a25_clas_app.txt")
n <- nrow(cls.data)
p <- ncol(cls.data)


set.seed(1452)
cls.data$y <- factor(cls.data$y, levels = c("1","2","3"),
                     labels = c("C1","C2","C3"))
cat_vars <- c("X46","X47","X48","X49","X50")
cls.data[cat_vars] <- lapply(cls.data[cat_vars], as.factor)
num_vars <- names(cls.data)[sapply(cls.data, is.numeric)]

ctrl_cv <- trainControl(
  method = "repeatedcv",   
  number = 10,             
  repeats = 3,             
  classProbs = TRUE, 
  summaryFunction = multiClassSummary,
  verboseIter = TRUE,
  allowParallel = TRUE
)

preprocess_methods <- c("center", "scale")


# definir le nombre du Cores
num_cores <- detectCores()
cores_to_use <- num_cores - 2

# enregistrement
cl <- makeCluster(cores_to_use)
registerDoParallel(cl)
print(paste("calculation en paralelle，en utilisant ", cores_to_use, " noyaux"))



################## KNN ########
fit.knn <- train(y ~ ., 
                 data = cls.data,
                 method = "kknn",
                 trControl = ctrl_cv,
                 metric = "Accuracy",
                 tuneGrid = expand.grid(kmax = 1:15, distance = 2, kernel = "rectangular"))

plot(fit.knn)
best_K_KNN <- fit.knn$bestTune$kmax
Accuracy.knn <- max(fit.knn$results$Accuracy)

##############nultinomial logistic###########
fit.logit <- train(
  y ~ ., 
  data = cls.data,                
  method = "multinom", 
  trControl = ctrl_cv,    
  metric = "Accuracy",
  
)

Accuracy.multinom <- max(fit.logit$results$Accuracy)

################### QDA / LDA / Naive Bayese##################


# pas recommander, parce que certain classes sont petite, 
#impossible de calculer la matrice covariance
fit.qda <- train(
  y ~ ., 
  data = cls.data[reduced_data.rf],                
  method = "qda", 
  trControl = ctrl_cv,    
)
# lda et qda supposent variables sont distribue en loi multi-normale,  
fit.lda <- train(
  y ~ ., 
  data = cls.data,                
  method = "lda", 
  trControl = ctrl_cv,
  preProcess = "nzv", #<- remove near zero variance (y'a trop de 0 dans la matrice, matrice creuse)
  metric   = "Accuracy"
)

Accuracy.lda <- fit.lda$results$Accuracy

## rda - Regularized Discriminant Analysis
fit.rda <- train(
  y ~ ., 
  data = cls.data,                
  method = "rda", 
  trControl = ctrl_cv,
  preProcess = "nzv", #<- remove near zero variance (y'a trop de 0 dans la matrice, matrice creuse)
  metric   = "Accuracy"
)

plot(fit.rda)

best_gamma <- fit.rda$bestTune$gamma
best_lambda <- fit.rda$bestTune$lambda 

Accuracy.rda <- fit.rda$results[fit.rda$results$gamma == best_gamma & 
                                  fit.rda$results$lambda == best_lambda,"Accuracy"]


## Naive Bayes
fit.nb <- train(
  y ~ .,
  data     = cls.data,
  method   = "naive_bayes",
  trControl= ctrl_cv,
  metric   = "Accuracy"
)
Accuracy.nb <- fit.nb$results$Accuracy[1]
Accuracy.nb.kernel <- fit.nb$results$Accuracy[2]


############ regularizaiton - Regularized Generalized Linear Models #############
ridge_grid <- expand.grid(alpha = seq(0,1,by = 0.1), 
                          lambda = seq(0.001,0.1, length.out = 20))


fit.glmnet <- train(
  y~.,
  data = cls.data,
  method = "glmnet",
  metric = "Accuracy",
  trControl = ctrl_cv,
  preProcess = c(preprocess_methods,"nzv"),
  tuneGrid = ridge_grid
)

plot(fit.glmnet)

best_alpha_glmnet <- fit.glmnet$bestTune$alpha
best_lambda_glmnet <- fit.glmnet$bestTune$lambda 

Accuracy.glmnet <- fit.glmnet$results[fit.glmnet$results$alpha == best_alpha_glmnet & 
                                        fit.glmnet$results$lambda == best_lambda_glmnet,"Accuracy"]
################# random forest #####################

rf_grid <- expand.grid(
  mtry = c(5, 10, 15, 20,30,35),          
  splitrule = "gini",              
  min.node.size = c(1, 5, 10)       
)


fit.rf <- train(
  y ~ ., 
  data = cls.data, 
  method = "ranger", 
  trControl = ctrl_cv,              
  preProcess = c("nzv"),       
  tuneGrid = rf_grid,                
  metric = "Accuracy",
  num.trees = 800                   
)

best_mtry <- fit.rf$bestTune$mtry
best_splitrule <-fit.rf$bestTune$splitrule
best_nodesize <- fit.rf$bestTune$min.node.size

Accuracy.rf <- fit.rf$results[fit.rf$results$mtry == best_mtry & 
                                fit.rf$results$splitrule == best_splitrule &
                                fit.rf$results$min.node.size == best_nodesize,"Accuracy"]



################## reduire la dimension ##################
p_reduced <- 20

######  a l'aide de RF Gini Importance
rf_model <- randomForest(y ~ ., data = cls.data, importance = TRUE)
var_imp <- randomForest::importance(rf_model)
top_features.RF <- rownames(var_imp)[order(-var_imp[, "MeanDecreaseGini"])][1:p_reduced]
reduced_data.rf <-c("y",top_features.RF)
library(kernlab)
library(caret)


ctrl_cv <- trainControl(
  method = "repeatedcv",
  number = 10,
  repeats = 3,
  #classProbs = TRUE,
  summaryFunction = multiClassSummary
)

# on utilise CV pour trouver les meilleures parametres sigma et C
fit.ksvm <- caret::train(
  y ~ .,
  data      = cls.data,
  method    = "svmRadial",   # ksvm + rbfdot
  trControl = ctrl_cv,
  tuneLength = 20           #  tuneGrid
)

fit.ksvm$bestTune       #C et sigma
best_svm_sigma <- fit.ksvm$bestTune$sigma
best_svm_C <- fit.ksvm$bestTune$C
fit.ksvm$results        
Accuracu.svm<-fit.ksvm$results[fit.ksvm$results$sigma==best_svm_sigma &
                                 fit.ksvm$results$C==best_svm_C
                               ,"Accuracy"]


# ============================================test sur maggle- final models==================================

cat("\n###    RÉGRESSION (GAM)      ###\n")

# ---  Préparation ---
reg <- read.table("TP5_a25_reg_app.txt")

set.seed(777)
idx_test_reg <- createDataPartition(reg$y, p = 0.20, list = FALSE)
train_global_reg <- reg[-idx_test_reg, ]
test_global_reg  <- reg[idx_test_reg, ]

# ---  NESTED CV  ---

outer_folds_reg <- createFolds(train_global_reg$y, k = 5, list = TRUE)
vars_num <- names(reg)[names(reg) != "y"]
formula_bam <- as.formula(paste("y ~", paste0("s(", vars_num, ", bs='cr', k=10)", collapse=" + ")))

# VARIABLES 
best_gam_model <- NULL
best_gam_mse   <- Inf  # On commence à l'infini (on veut le plus petit MSE)
best_gam_fold  <- 0

for(i in 1:5) {
  cat(paste("  -> Pli", i, "/ 5... "))
  
  idx_out <- outer_folds_reg[[i]]
  d_train_out <- train_global_reg[-idx_out, ]
  d_val_out   <- train_global_reg[idx_out, ]
  
  fit_bam_nested <- bam(
    formula_bam, data = d_train_out, 
    family = gaussian(), method = "fREML", 
    discrete = TRUE, select = TRUE
  )
  
  pred_out <- predict(fit_bam_nested, newdata = d_val_out)
  mse_out  <- mean((d_val_out$y - pred_out)^2)
  
  cat(paste("MSE:", round(mse_out, 4)))
  
  
  if(mse_out < best_gam_mse) {
    best_gam_mse   <- mse_out
    best_gam_model <- fit_bam_nested # ON SAUVEGARDE L'OBJET MODÈLE
    best_gam_fold  <- i
    cat(" (Nouveau meilleur )")
  }
  cat("\n")
}

cat(paste("\n LE MEILLEUR MODÈLE EST CELUI DU PLI N°", best_gam_fold, "\n"))
cat(paste("   MSE sur son pli de validation :", round(best_gam_mse, 4), "\n"))

# --- C. VERDICT FINAL  ---
cat("\n>>> VERDICT FINAL (Sur Test Global inconnu)...\n")

pred_reg_final <- predict(best_gam_model, newdata = test_global_reg)

mse_final  <- mean((test_global_reg$y - pred_reg_final)^2)
rmse_final <- sqrt(mse_final)
r2_final   <- 1 - sum((test_global_reg$y - pred_reg_final)^2) / sum((test_global_reg$y - mean(test_global_reg$y))^2)

cat(paste("MSE Final  :", round(mse_final, 4), "\n"))
cat(paste("RMSE Final :", round(rmse_final, 4), "\n"))
cat(paste("R2 Final   :", round(r2_final, 4), "\n"))


# ==============================================================================
stopCluster(cl)
registerDoSEQ()
cat("\n terminés.\n")


# Régression (log + lasso)

library(glmnet)

# Chargement des données
df_reg <- read.table("TP5_a25_reg_app.txt")
target_y <- df_reg$y

X_base <- df_reg %>% 
  dplyr::select(-y) 


X_log_part <- X_base %>%
  mutate(across(everything(), log)) %>%  
  rename_with(~ paste0(., "_log"))       


X_final_matrix <- bind_cols(X_base, X_log_part) %>%
  as.matrix()

set.seed(1) 

cat(">>> Entraînement Lasso \n")
cv_lasso <- cv.glmnet(X_final_matrix, target_y, alpha = 1)

best_lambda <- cv_lasso$lambda.min
cat(paste("Lambda optimal :", round(best_lambda, 5), "\n"))
cat(paste("MSE Lasso      :", round(min(cv_lasso$cvm), 5), "\n"))





# ==============================================================================
library(nnet)
library(kernlab)
# Nettoyage
rm(list = ls()) 

# Cluster
n_cores <- detectCores() - 1 
cl <- makePSOCKcluster(n_cores)
registerDoParallel(cl)
cat(paste(" Cluster activé sur", n_cores, "coeurs.\n"))


# ==============================================================================
cat("\n>>> PARTIE 1 : CLASSIFICATION (RFE) \n")
clas <- read.table("TP5_a25_clas_app.txt")
y_train <- as.factor(clas$y)
X_brut <- clas[, names(clas) != "y"]

# --- NETTOYAGE ---
cat(" Nettoyage des variables constantes \n")
nzv_cols <- nearZeroVar(X_brut)

if(length(nzv_cols) > 0) {
  X_clean <- X_brut[, -nzv_cols]
  cat(paste("   Variables supprimées :", length(nzv_cols), "\n"))
} else {
  X_clean <- X_brut
  cat("   Aucune variable supprimée.\n")
}

# --- LANCEMENT DE LA RFE (RECURSIVE FEATURE ELIMINATION) ---
cat("Recherche des variables élites (RFE)\n")

set.seed(777)

# Contrôle RFE
control_rfe <- rfeControl(
  functions = rfFuncs, # On utilise Random Forest pour sélectionner
  method = "cv", 
  number = 10, 
  allowParallel = TRUE
)

# On teste différentes tailles de sous-ensembles
# De 2 variables jusqu'au total, par pas de 2
subsets <- seq(2, ncol(X_clean), by = 2)

rfe_result <- rfe(
  x = X_clean, 
  y = y_train,
  sizes = subsets,
  rfeControl = control_rfe
)

# RÉSULTATS
best_vars <- predictors(rfe_result)
cat(paste("\nNOMBRE OPTIMAL :", length(best_vars), "variables sur", ncol(X_clean), "\n"))
cat("   Les élues :\n")
print(best_vars)
cat(paste("ACCURACY ESTIMÉE (CV) :", round(max(rfe_result$results$Accuracy), 4), "\n"))






# Cluster
n_cores <- detectCores() - 1 
cl <- makePSOCKcluster(n_cores)
registerDoParallel(cl)
cat(paste(" Cluster activé sur", n_cores, "coeurs.\n"))

# ==============================================================================
cat("\n>>> PARTIE 1 : PRÉPARATION DES DONNÉES...\n")
clas <- read.table("TP5_a25_clas_app.txt")
y <- as.factor(clas$y)

# --- ️ FIX "VALID NAMES" ️ ---
# On renomme 1->Class1, 2->Class2 pour que le Voting marche
levels(y) <- paste0("Class", levels(y))

# Tes variables élites (RFE)
best_vars <- c("X47", "X50", "X29", "X48", "X46", "X49", "X30", "X27", "X36",
               "X33", "X38", "X39", "X22", "X21", "X24", "X35", "X41", "X45",
               "X28", "X26", "X34", "X40", "X9",  "X19")

# On ne garde que les meilleurs variables
X_elite <- clas[, best_vars]

# ==============================================================================
# SPLIT 
# ==============================================================================
set.seed(777)
idx_test <- createDataPartition(y, p = 0.20, list = FALSE)

X_train_80 <- X_elite[-idx_test, ]
y_train_80 <- y[-idx_test]
X_test_20  <- X_elite[idx_test, ]
y_test_20  <- y[idx_test]

# Scaling 
proc_local <- preProcess(X_train_80, method = c("center", "scale"))
X_tr_final <- predict(proc_local, X_train_80)
X_te_final <- predict(proc_local, X_test_20)

# ==============================================================================
# ENTRAÎNEMENT DES 3 EXPERTS 
# ==============================================================================
ctrl_local <- trainControl(
  method = "cv", 
  number = 5,       # 5 plis suffisent pour le test local
  classProbs = TRUE,
  allowParallel = TRUE
)

cat(" Entraînement RF \n")
fit_rf_local <- train(
  x = X_tr_final, y = y_train_80, method = "rf",
  trControl = ctrl_local, ntree = 500,
  tuneGrid = expand.grid(mtry = c(2, 5, 8))
)

cat(" Entraînement RDA \n")
fit_rda_local <- train(
  x = X_tr_final, y = y_train_80, method = "rda",
  trControl = ctrl_local,
  tuneGrid = expand.grid(gamma = seq(0, 1, by=0.05), lambda = seq(0, 1, by=0.05))
)

cat(" Entraînement SVM \n")
fit_svm_local <- train(
  x = X_tr_final, y = y_train_80, method = "svmRadial",
  trControl = ctrl_local, tuneLength = 20
)

# ==============================================================================
#  LE VOTE
# ==============================================================================
cat("\n️ CALCUL DU VOTE LE TEST.\n")

# Prédictions individuelles
p_rf  <- predict(fit_rf_local, newdata = X_te_final)
p_rda <- predict(fit_rda_local, newdata = X_te_final)
p_svm <- predict(fit_svm_local, newdata = X_te_final)

# Calcul du Vote Majoritaire
votes_df <- data.frame(
  v1 = as.character(p_svm),
  v2 = as.character(p_rda),
  v3 = as.character(p_rf),
  stringsAsFactors = FALSE
)

get_mode <- function(v) { 
  uniqv <- unique(v)
  uniqv[which.max(tabulate(match(v, uniqv)))] 
}

final_vote_local <- apply(votes_df, 1, get_mode)
final_vote_local <- factor(final_vote_local, levels = levels(y))

# ==============================================================================
# RÉSULTATS COMPARATIFS
# ==============================================================================
acc_rf  <- confusionMatrix(p_rf, y_test_20)$overall["Accuracy"]
acc_rda <- confusionMatrix(p_rda, y_test_20)$overall["Accuracy"]
acc_svm <- confusionMatrix(p_svm, y_test_20)$overall["Accuracy"]
acc_vote <- confusionMatrix(final_vote_local, y_test_20)$overall["Accuracy"]

cat("\n --- TABLEAU DES SCORES ---\n")
cat(paste("1. Random Forest seul :", round(acc_rf, 4), "\n"))
cat(paste("2. RDA seule          :", round(acc_rda, 4), "\n"))
cat(paste("3. SVM seul           :", round(acc_svm, 4), "\n"))
cat("--------------------------------------------\n")
cat(paste("VOTING CLASSIFIER  :", round(acc_vote, 4), "\n"))
cat("--------------------------------------------\n")

if(acc_vote >= max(acc_rf, acc_rda, acc_svm)) {
  cat("SUCCÈS : Le vote est égal ou supérieur au meilleur modèle !\n")
  cat(" Tu peux lancer la phase de production (Sauvegarde).\n")
} else {
  cat("ÉCHEC : Le vote fait moins bien que le meilleur expert.\n")
  cat(" Conseil : Garde uniquement le meilleur modèle (ex: RF) pour la soumission.\n")
}













# ==============================================================================
# CRÉATION DU FICHIER DE SOUMISSION
# ==============================================================================
cat("\n>>> GÉNÉRATION DU FICHIER 'env.Rdata'\n")

stopCluster(cl)
registerDoSEQ()


# ==============================================================================
# 
# ==============================================================================

# ---  FONCTION CLASSIFIEUR ---
classifieur <- function(test_set) {
  library(caret); library(randomForest); library(klaR); library(kernlab)
  
  # 1. Sélection des variables 
  X_te <- test_set[, best_vars]
  
  # 2. Scaling
  X_sc <- predict(proc_local, X_te)
  
  # 3. Prédictions des 3 experts
  p1 <- predict(fit_rf_local, newdata = X_sc)
  p2 <- predict(fit_rda_local, newdata = X_sc)
  p3 <- predict(fit_svm_local, newdata = X_sc)
  
  # 4. Vote Majoritaire
  votes <- data.frame(
    v1 = as.character(p1), 
    v2 = as.character(p2), 
    v3 = as.character(p3), 
    stringsAsFactors = FALSE
  )
  
  get_mode <- function(v) { 
    uniqv <- unique(v)
    uniqv[which.max(tabulate(match(v, uniqv)))] 
  }
  
  res <- apply(votes, 1, get_mode)
  
  #  Nettoyage final 
  res_clean <- gsub("Class", "", res)
  
  return(factor(res_clean, levels = c("1", "2", "3")))
}

# --- FONCTION REGRESSEUR (Basée sur code ) ---
regresseur <- function(test_set) {
  library(glmnet)
  
  
  X_base <- as.matrix(test_set)
  
  # Sécurité : Remplacer les valeurs <= 0 par un epsilon pour éviter erreur log()
  X_safe <- X_base
  X_safe[X_safe <= 0] <- 1e-6 
  

  X_log <- log(X_safe)
  colnames(X_log) <- paste0(colnames(X_base), "_log")
  
 
  X_final <- cbind(X_base, X_log)
  

  preds <- predict(cv_lasso, newx = X_final, s = "lambda.min")
  
  return(as.vector(preds))
}

# --- SAUVEGARDE ---
save(
  "classifieur", "regresseur",
  "fit_rf_local", "fit_rda_local", "fit_svm_local",
  "proc_local", "best_vars",
  "cv_lasso",
  file = "env.Rdata"
)

cat("Fichier 'env.Rdata' généré.\n")

# Vérification finale
load("env.Rdata", envir = new.env(), verbose = TRUE)
