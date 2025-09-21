# ================================================
# Topic Modeling Analysis with STM Package in R
# ================================================

# ---------------------------
# 1. Package Installation and Loading
# ---------------------------

# List of required packages
required_packages <- c(
  "topicmodels", "lda", "slam", "stm", "ggplot2", "dplyr", 
  "tidytext", "furrr", "tm", "tidyverse", "wordcloud", 
  "Rtsne", "rsvd", "geometry", "NLP", "ldatuning", "readxl"
)

# Install any missing packages
installed_packages <- rownames(installed.packages())
for(pkg in required_packages){
  if(!pkg %in% installed_packages){
    install.packages(pkg, dependencies = TRUE)
  }
}

# Load all required libraries
library(topicmodels)
library(lda)
library(slam)
library(stm)
library(ggplot2)
library(dplyr)
library(tidytext)
library(furrr)
library(tm)
library(tidyverse)
library(wordcloud)
library(Rtsne)
library(rsvd)
library(geometry)
library(NLP)
library(ldatuning)
library(readxl)

# ---------------------------
# 2. Environment Setup
# ---------------------------

# Clear the workspace
rm(list=ls())

# ---------------------------
# 3. Data Loading and Preparation
# ---------------------------

# Define the file path
file_path <- "C:/Users/ROG/Desktop/Abhiram_paytm.xlsx"

# Check if the file exists
if(!file.exists(file_path)){
  stop(paste("File not found at path:", file_path))
}

# Load the dataset
print("Loading dataset...")
paytm_data <- read_excel(file_path)

# Check for missing values
print("Checking for NAs...")
na_counts <- sapply(paytm_data, function(x) sum(is.na(x)))
print(na_counts)

# Overview of the dataset structure
print("Overview of dataset...")
str(paytm_data)

# Set seed for reproducibility
set.seed(830)

# Sample the data (remove unnecessary columns)
num_rows <- min(1000, nrow(paytm_data))
paytm_sample <- paytm_data[sample(nrow(paytm_data), num_rows), -c(1, 2, 3)] 

# Convert 'Outcome' to factor and 'Comment' to character
paytm_sample$Outcome <- as.factor(paytm_sample$Outcome)
paytm_sample$Comment <- as.character(paytm_sample$Comment)

# ---------------------------
# 4. Text Processing
# ---------------------------

print("Processing text...")
processed <- textProcessor(
  documents = paytm_sample$Comment, 
  metadata = paytm_sample,
  lowercase = TRUE, 
  removestopwords = TRUE, 
  removenumbers = TRUE, 
  removepunctuation = TRUE, 
  stem = TRUE, 
  wordLengths = c(3, Inf), 
  sparselevel = 1, 
  language = "en", 
  verbose = TRUE
)

# ---------------------------
# 5. Preparing Documents for Topic Modeling
# ---------------------------

print("Preparing documents for topic modeling...")
output <- prepDocuments(
  documents = processed$documents, 
  vocab = processed$vocab, 
  meta = processed$meta, 
  lower.thresh = 10
)

docs <- output$documents
vocab <- output$vocab
meta <- output$meta

# ---------------------------
# 6. Fitting STM Models
# ---------------------------

# First STM model with 10 topics
set.seed(831)
print("Fitting the first STM model with 10 topics...")
First_STM <- stm(
  documents = docs, 
  vocab = vocab, 
  K = 10,
  prevalence =~ factor(Outcome),
  data = meta, 
  seed = 15, 
  max.em.its = 75
)

# Plot the first topic model
plot(First_STM)
Sys.sleep(10)  # 10-second delay

# ---------------------------
# 7. Finding Optimal Number of Topics (K)
# ---------------------------

set.seed(833)
print("Finding the optimal number of topics (Approach 1)...")
findingk <- searchK(
  documents = docs, 
  vocab = vocab, 
  K = 5:25,
  prevalence =~ factor(Outcome), 
  data = meta
)

# Plot optimal number of topics
plot(findingk)
Sys.sleep(10)

# ---------------------------
# 8. Final STM Model with 15 Topics
# ---------------------------

set.seed(836)
print("Fitting the final STM model with 15 topics...")
Third_STM <- stm(
  documents = docs, 
  vocab = vocab,
  K = 15, 
  prevalence =~ factor(Outcome),
  data = meta,
  max.em.its = 100, 
  init.type = "Spectral"
)

# Plot the final topic model
plot(Third_STM)
Sys.sleep(10)

# ---------------------------
# 9. Estimating Topic Effects and Visualization
# ---------------------------

# Estimate the effect of Outcome on topics
set.seed(838)
predict_topics <- estimateEffect(
  formula = 1:15 ~ Outcome, 
  stmobj = Third_STM, 
  metadata = meta
)

# Plot the effect of Outcome on topics
plot(predict_topics, covariate = "Outcome", topics = 1:15, method = "pointestimate")
Sys.sleep(10)

# ---------------------------
# 10. Alternative Evaluation Metrics
# ---------------------------

# Calculate semantic coherence and exclusivity
semantic_coherence <- semanticCoherence(Third_STM, docs)
exclusivity <- exclusivity(Third_STM)

print("Semantic Coherence:")
print(semantic_coherence)

print("Exclusivity:")
print(exclusivity)

