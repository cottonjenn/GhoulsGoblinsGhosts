library(tidyverse)
library(vroom)
library(maxLik)

train <- vroom("C:/Users/Jenna/Downloads/ghouls-goblins-and-ghosts-boo/train.csv/train.csv")

# Assuming your data frame is named 'my_data'
train$type <- as.factor(train$type)
train$color <- as.factor(train$color)
# Numeric variables should remain as numeric/integer

# Use family = binomial for binary logistic regression
model <- glm(type ~ bone_length * rotting_flesh * hair_length * has_soul,
             data = train,
             family = binomial(link = "logit"))

# View the model results
summary(model)

#has soul
#bone_length + has soul
# hair_length:has_soul
# bone_length:hair_length:has_soul