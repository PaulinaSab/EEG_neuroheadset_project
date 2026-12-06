library(foreign)
df <- read.arff("data/dataset_1471.arff")
write.csv(df, "data/dataset_1471.csv", row.names = FALSE)
