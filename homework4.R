packages <- c("caret", "rpart", "rpart.plot",
              "randomForest", "ggplot2")
missing <- packages[!vapply(
  packages, requireNamespace, logical(1), quietly = TRUE
)]
if (length(missing) > 0) install.packages(missing)

library(caret)
library(rpart)
library(rpart.plot)
library(randomForest)
library(ggplot2)

out_dir <- file.path(getwd(), "HW4_outputs")
dir.create(out_dir, showWarnings = FALSE)
sink(file.path(out_dir, "HW4_results.txt"), split = TRUE)

# QUESTION 1: DECISION TREE

# Q1(a)

flowers <- datasets::iris
print(head(flowers))
print(dim(flowers))
print(table(flowers$Species))


# Q1(b)

set.seed(1400)
train_rows <- createDataPartition(
  flowers$Species, p = 0.80, list = FALSE
)

train_data <- flowers[train_rows, ]
test_data <- flowers[-train_rows, ]

print(data.frame(
  training_rows = nrow(train_data),
  test_rows = nrow(test_data)
))

print(table(train_data$Species))
print(table(test_data$Species))


# Q1(c)

control <- trainControl(method = "none")

set.seed(1401)
tree_fit <- train(
  Species ~ ., data = train_data,
  method = "rpart",
  trControl = control,
  tuneGrid = data.frame(cp = 0.01)
)

print(tree_fit)

png(file.path(out_dir, "Q1c_decision_tree.png"),
    width = 1200, height = 900, res = 140)
rpart.plot(tree_fit$finalModel, extra = 0)
dev.off()

rpart.plot(tree_fit$finalModel, extra = 0)


# Q1(d)

tree_pred <- predict(tree_fit, newdata = test_data)

tree_results <- data.frame(
  observed = test_data$Species,
  predicted = tree_pred
)

print(head(tree_results))
print(length(tree_pred))


# Q1(e)

tree_cm <- confusionMatrix(
  data = tree_pred,
  reference = test_data$Species
)

print(tree_cm$table)


# Q1(f)

root_var <- as.character(
  tree_fit$finalModel$frame$var[1]
)

root_cutoff <- tree_fit$finalModel$splits[1, "index"]

leaf_rows <- which(
  tree_fit$finalModel$frame$var == "<leaf>"
)

leaf_label <- tree_fit$finalModel$ylevels[
  tree_fit$finalModel$frame$yval[leaf_rows[1]]
]

(sprintf(
  "The first split uses %s at cutoff %.3f. One terminal node predicts %s.\n",
  root_var, root_cutoff, leaf_label
))

# QUESTION 2: RANDOM FOREST


# Q2(a)

set.seed(1402)
forest_25 <- train(
  Species ~ ., data = train_data, method = "rf",
  trControl = control,
  tuneGrid = data.frame(mtry = 2),
  ntree = 25, importance = TRUE
)

set.seed(1402)
forest_100 <- train(
  Species ~ ., data = train_data, method = "rf",
  trControl = control,
  tuneGrid = data.frame(mtry = 2),
  ntree = 100, importance = TRUE
)

set.seed(1402)
forest_500 <- train(
  Species ~ ., data = train_data, method = "rf",
  trControl = control,
  tuneGrid = data.frame(mtry = 2),
  ntree = 500, importance = TRUE
)

print(forest_500)


# Q2(b)

forest_comparison <- data.frame(
  trees = c(25, 100, 500),
  oob_error = c(
    forest_25$finalModel$err.rate[25, "OOB"],
    forest_100$finalModel$err.rate[100, "OOB"],
    forest_500$finalModel$err.rate[500, "OOB"]
  )
)

print(forest_comparison)

p_comparison <- ggplot(
  forest_comparison, aes(trees, oob_error)
) +
  geom_line() +
  geom_point(size = 3) +
  scale_x_continuous(breaks = c(25, 100, 500)) +
  scale_y_continuous(limits = c(0, NA)) +
  labs(
    x = "Number of trees",
    y = "OOB error (proportion)",
    title = "Three random forests: same data and mtry"
  ) +
  theme_bw()

print(p_comparison)

ggsave(
  file.path(out_dir, "Q2b_oob_comparison.png"),
  p_comparison, width = 8, height = 5, dpi = 160
)


# Q2(c)

lowest <- forest_comparison$trees[
  forest_comparison$oob_error ==
    min(forest_comparison$oob_error)
]

if (all(diff(forest_comparison$oob_error) < 0)) {
  ("The OOB error decreases each time.\n")
} else if (all(diff(forest_comparison$oob_error) <= 0)) {
  ("The OOB error never increases; there is a tie.\n")
} else {
  ("The OOB error does not decrease at every step.\n")
}


# Q2(d)

oob_curve <- data.frame(
  trees = 1:500,
  oob_error = forest_500$finalModel$err.rate[, "OOB"]
)

p_curve <- ggplot(oob_curve, aes(trees, oob_error)) +
  geom_line() +
  scale_y_continuous(limits = c(0, NA)) +
  labs(
    x = "Number of trees used so far",
    y = "OOB error (proportion)",
    title = "OOB error as the 500-tree forest grows"
  ) +
  theme_bw()

print(p_curve)

ggsave(
  file.path(out_dir, "Q2d_oob_curve.png"),
  p_curve, width = 8, height = 5, dpi = 160
)

("Inspect the OOB curve to identify where it stabilizes.\n")


# Q2(e)

forest_importance <- varImp(forest_500)

png(
  file.path(out_dir, "Q2e_variable_importance.png"),
  width = 1200,
  height = 800,
  res = 150
)

print(plot(forest_importance))

dev.off()

importance_scores <- forest_importance$importance
importance_scores$Measurement <- rownames(importance_scores)

importance_scores$DisplayedScore <- apply(
  importance_scores[
    , setdiff(names(importance_scores), "Measurement"),
    drop = FALSE
  ],
  1, max
)

importance_scores <- importance_scores[
  order(-importance_scores$DisplayedScore), ,
  drop = FALSE
]

print(importance_scores[, c(
  "Measurement", "DisplayedScore"
)])


# Q2(f)

forest_pred <- predict(
  forest_500, newdata = test_data
)

print(length(forest_pred))

forest_cm <- confusionMatrix(
  data = forest_pred,
  reference = test_data$Species
)

print(forest_cm$table)


sink()

