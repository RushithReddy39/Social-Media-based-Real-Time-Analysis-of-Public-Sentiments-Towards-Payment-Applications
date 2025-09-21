# Load required libraries
install.packages("ldatuning")
install.packages("devtools")

# Use devtools to install ldatuning from GitHub
devtools::install_github("nikita-moor/ldatuning")
1# Load required libraries
library(readxl) # To read Excel files
library(topicmodels)
library(lda)
library(slam)
library(stm)
library(ggplot2)
library(dplyr)
library(tidytext)
library(furrr)
plan(multicore)
library(tm)
library(tidyverse)
library(ggplot2)
library(wordcloud)
library(Rtsne)
library(rsvd)
library(geometry)
library(NLP)
library(ldatuning)

# Clear up data in global environment
rm(list = ls())

# Load data from Excel file
file_path <-  "D:/ml lab/Ashwanth_Gpay.xlsx"
news <- read_excel(file_path, sheet = "Sheet1")

# Check for NAs
sapply(news, function(x) sum(is.na(x)))

# Overview of original dataset
str(news)
sapply(news, typeof)

# Randomly sample 1000 rows (or all rows if less than 1000) & remove unnecessary columns
set.seed(830)
news_sample <- news[sample(nrow(news), min(1000, nrow(news))), ]

# Rename columns for easier use
colnames(news_sample) <- c("customer_id", "website", "comment", "score", "label")

# Format and transform columns
news_sample$label <- as.factor(news_sample$label)

# Double-check format
sapply(news_sample, typeof)

# Preprocess text data (using the 'comment' column for topic modeling)
processed <- textProcessor(news_sample$comment, metadata = news_sample,
                           lowercase = TRUE,
                           removestopwords = TRUE,
                           removenumbers = TRUE,
                           removepunctuation = TRUE,
                           stem = TRUE,
                           wordLengths = c(3, Inf),
                           sparselevel = 1,
                           language = "en",
                           verbose = TRUE,
                           onlycharacter = TRUE,
                           striphtml = FALSE,
                           customstopwords = NULL,
                           v1 = FALSE)

# Filter out terms that don’t appear in more than 10 documents
out <- prepDocuments(processed$documents, processed$vocab, processed$meta, lower.thresh = 10)

docs <- out$documents
vocab <- out$vocab
meta <- out$meta

# First STM model
set.seed(831)
system.time({
  First_STM <- stm(docs, vocab, 15,
                   prevalence =~ label,
                   data = meta,
                   seed = 15, max.em.its = 5)
})

# Plot first Topic Model
plot(First_STM)

# Second STM model
set.seed(832)
system.time({
  Second_STM <- stm(documents = out$documents, vocab = out$vocab,
                    K = 18, prevalence =~ label,
                    max.em.its = 75, data = out$meta,
                    init.type = "Spectral", verbose = FALSE)
})

# Plot second Topic Model
plot(Second_STM)

# Finding k: Approach 1
set.seed(833)
system.time({
  findingk <- searchK(out$documents, out$vocab, K = c(10:30),
                      prevalence =~ label, data = meta, verbose = FALSE)
})

# Plot
plot(findingk)

# Finding k: Approach 2
set.seed(834)
system.time({
  findingk_ver2 <- searchK(documents = out$documents, 
                           vocab = out$vocab,
                           K = c(10, 20, 30, 40, 50, 60, 70), # Specify K to try
                           N = 500,
                           proportion = 0.5,
                           heldout.seed = 1234,
                           M = 10,
                           cores = 1,
                           prevalence =~ label,
                           max.em.its = 75,
                           data = meta,
                           init.type = "Spectral",
                           verbose = TRUE)
})

# Plot
plot(findingk_ver2)

# Finding k: Approach 3 (Lee-Mimno)
set.seed(835)
system.time({
  findingk_ver3_lee_mimno <- stm(documents = out$documents, 
                                 vocab = out$vocab,
                                 K = 0, # K=0 instructs STM to run Lee-Mimno
                                 seed = 1234,
                                 prevalence =~ label,
                                 max.em.its = 75,
                                 data = meta,
                                 init.type = "Spectral",
                                 verbose = TRUE)
})

# Plot
plot(findingk_ver3_lee_mimno)

# Run final topic model at 20 topics
set.seed(836)
system.time({
  Third_STM <- stm(documents = out$documents, vocab = out$vocab,
                   K = 20, prevalence =~ label,
                   max.em.its = 75, data = out$meta,
                   init.type = "Spectral", verbose = FALSE)
})

# Plot final Topic Model
plot(Third_STM)

# Top Words
labelTopics(Third_STM)

# Find top 2 comments for Topics 1 to 10
findThoughts(Third_STM, texts = meta$comment, n = 2, topics = 1:10)

# Find top 3 comments for Topics 1 to 15
findThoughts(Third_STM, texts = meta$comment, n = 3, topics = 1:15)

# Graphical display of topic correlations
topic_correlation <- topicCorr(Third_STM)
plot(topic_correlation)

# Graphical display of convergence
plot(Third_STM$convergence$bound, type = "l",
     ylab = "Approximate Objective",
     main = "Convergence")

# Wordcloud for topic 17
set.seed(837)
cloud(Third_STM, topic = 17, scale = c(10, 2))

# Estimate effect of metadata
set.seed(837)
predict_topics <- estimateEffect(formula = 1:10 ~ label, 
                                 stmobj = Third_STM, 
                                 metadata = out$meta, 
                                 uncertainty = "Global",
                                 prior = 1e-5)

# Plot effect of label categories
set.seed(837)
plot(predict_topics, covariate = "label", topics = c(1, 4, 10),
     model = Third_STM, method = "difference",
     cov.value1 = "-1", cov.value2 = "1",
     xlab = "More Label -1 ... More Label 1",
     main = "Effect of Label -1 vs. 1",
     xlim = c(-.1, .1), labeltype = "custom",
     custom.labels = c('Topic 1', 'Topic 4', 'Topic 10'))

# Topic proportions
plot(Third_STM, type = "hist", topics = sample(1:20, size = 9))
plot(Third_STM, type = "hist")

# Plot topic quality
topicQuality(model = Third_STM, documents = docs)

