## -------------------------------------------------
##  Ghouls, Goblins, Ghosts – Naive Bayes
##  → .74669 score
## -------------------------------------------------
library(tidyverse)
library(tidymodels)
library(vroom)
library(kknn)
library(discrim)
tidymodels_prefer()

## 1. Load data – FRESH every run
train_raw <- vroom("/kaggle/input/ghouls-goblins-and-ghosts-boo/train.csv.zip")
test_raw  <- vroom("/kaggle/input/ghouls-goblins-and-ghosts-boo/test.csv.zip")

# ----- Save the EXACT test IDs (529 rows) -----
test_id <- test_raw %>% select(id)

# ----- Drop id and color as color is just noise
train <- train_raw %>% 
  select(-id) %>% 
  mutate(type  = as.factor(type),
         color = as.factor(color)) %>% select(-color)

test  <- test_raw %>% 
  select(-id) %>% 
  mutate(color = as.factor(color)) %>% select(-color)

## 2. Recipe – safe dummy coding
ggg_recipe <- recipe(type ~ ., data = train) %>% 
  # step_mutate(all_factor_predictors()) %>% 
  # step_dummy(all_nominal_predictors()) %>% 
  # step_discretize(all_numeric_predictors(), options = list(cuts = 4)) %>%
  step_normalize(all_numeric_predictors())


## 3. Prep recipe (locks in column structure)
prepped <- prep(ggg_recipe, training = train)

naive_bayes_model <- naive_Bayes(Laplace=10, smoothness=1.6) %>%
  set_engine("naivebayes") %>%
  set_mode("classification")

# ## 4. KNN spec – tune K and p
# knn_spec <- nearest_neighbor(
#               neighbors   = tune(),
#               dist_power  = tune(),
#               weight_func = "rectangular"
#             ) %>%
#   set_engine("kknn") %>%
#   set_mode("classification")

## 5. Workflow
# knn_wf <- workflow() %>%
#   add_recipe(ggg_recipe) %>%
#   add_model(knn_spec)

# ## 6. Tuning grid
# set.seed(123)
# tune_grid <- grid_regular(
#   neighbors(range = c(1, 30)),
#   dist_power(range = c(1, 4)),
#   levels = c(neighbors = 15, dist_power = 8)
# )

# ## 7. 10-fold CV
# folds <- vfold_cv(train, v = 10)

# cv_res <- knn_wf %>%
#   tune_grid(
#     resamples = folds,
#     grid      = tune_grid,
#     metrics   = metric_set(accuracy)
#   )

## -------------------------------------------------
## 8. Save best parameters
## -------------------------------------------------
# best_params <- cv_res %>% select_best(metric = "accuracy")
# vroom_write(best_params, "best_params.csv", delim = ",")
# cat("\nBEST PARAMETERS (saved to best_params.csv):\n")
# print(best_params)

## 9. Final model
final_wf <- workflow() %>%
  add_recipe(ggg_recipe) %>%
  add_model(naive_bayes_model) %>%
  fit(data=train)

preds <- predict(final_wf, new_data = test, type = "class")

submission <- test_id %>%               # 529 rows
  bind_cols(preds) %>%                  # 529 rows
  rename(type = .pred_class)

vroom_write(submission, "submission.csv", delim = ",")