# Load necessary libraries
library(openxlsx)  # For reading Excel files
library(topicmodels)
library(lda)
library(slam)
library(stm)
library(ggplot2)
library(dplyr)
library(tidytext)
library(furrr)  # For parallel processing
plan(multicore)
library(tm)  # Framework for text mining
library(tidyverse)  # Data preparation and pipes %>%
library(wordcloud)  # Wordclouds!
library(Rtsne)
library(rsvd)
library(geometry)
library(NLP)
library(ldatuning)  # For tuning topic models

# Clear up data in the global environment
rm(list = ls())

# Load data from Excel file
news <- read.xlsx("C:\\Users\\ROG\\Desktop\\FDS_Phonepe.xlsx")

# Check for NAs
sapply(news, function(x) sum(is.na(x)))

# Overview of the original dataset
str(news)
sapply(news, typeof)

# Adjust sample size based on the dataset's size
sample_size <- min(1000, nrow(news))

# Randomly sample the dataset & remove unnecessary columns
set.seed(830)
news_sample <- news[sample(nrow(news), sample_size), ]

# Ensure the 'date' column is of Date type and handle invalid dates
news_sample$date <- as.Date(news_sample$date, format = "%Y-%m-%d")

# Remove rows with invalid or NA dates
news_sample <- news_sample[!is.na(news_sample$date), ]

# Convert the date to a numeric day-of-year format
news_sample$date <- as.integer(strftime(news_sample$date, format = "%j"))

# Convert categorical variables to factors
news_sample$publisher <- as.factor(news_sample$publisher)
news_sample$stock <- as.factor(news_sample$stock)

# Double-check format
sapply(news_sample, typeof)

# Process text data
processed <- textProcessor(news_sample$headline, metadata = news_sample,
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
                           striphtml = FALSE)

# Filter out terms that don’t appear in more than 10 documents
out <- prepDocuments(processed$documents, processed$vocab, processed$meta, lower.thresh = 10)

docs <- out$documents
vocab <- out$vocab
meta <- out$meta

# First STM Model
set.seed(831)
system.time({
    First_STM <- stm(docs, vocab, K = 15,
                     prevalence =~ publisher + s(date),
                     data = meta,
                     seed = 15, max.em.its = 5)
})

# Plot first Topic Model
plot(First_STM)

# Second STM Model with more iterations
set.seed(832)
system.time({
    Second_STM <- stm(documents = out$documents, vocab = out$vocab,
                      K = 18, prevalence =~ publisher + s(date),
                      max.em.its = 75, data = out$meta,
                      init.type = "Spectral", verbose = FALSE)
})

# Plot second Topic Model
plot(Second_STM)

# Finding optimal K: Approach 1 
set.seed(833)
system.time({
    findingk <- searchK(out$documents, out$vocab, K = c(10:30),
                       prevalence =~ publisher + s(date), data = meta, verbose = FALSE)
})

# Plot
plot(findingk)

# Finding optimal K: Approach 2
set.seed(834)
system.time({
    findingk_ver2 <- searchK(documents = out$documents, 
                             vocab = out$vocab,
                             K = c(10, 20, 30, 40, 50, 60, 70),
                             N = 500,
                             proportion = 0.5,
                             heldout.seed = 1234,
                             M = 10,
                             cores = 1,
                             prevalence =~ publisher + s(date),
                             max.em.its = 75,
                             data = meta,
                             init.type = "Spectral",
                             verbose = TRUE)
})

# Plot
plot(findingk_ver2)

# Finding optimal K: Approach 3 using Lee-Mimno
set.seed(835)
system.time({
    findingk_ver3_lee_mimno <- stm(documents = out$documents, 
                                   vocab = out$vocab,
                                   K = 0,  # K=0 instructs STM to run Lee-Mimno method
                                   seed = 1234,
                                   prevalence =~ publisher + s(date),
                                   max.em.its = 75,
                                   data = meta,
                                   init.type = "Spectral",
                                   verbose = TRUE)
})

# Plot
plot(findingk_ver3_lee_mimno)

# Final Topic Model with 20 topics
set.seed(836)
system.time({
    Third_STM <- stm(documents = out$documents, vocab = out$vocab,
                     K = 20, prevalence =~ publisher + s(date),
                     max.em.its = 75, data = out$meta,
                     init.type = "Spectral", verbose = FALSE)
})

# Plot final Topic Model
plot(Third_STM)
