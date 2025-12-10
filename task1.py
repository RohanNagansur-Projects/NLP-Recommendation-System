#!/usr/bin/env python
# coding: utf-8

# # Assignment 2: Milestone I Natural Language Processing
# ## Task 1. Basic Text Pre-processing
# #### Student Name: Rohan Nagansur
# #### Student ID: 3863457
# 
# 
# Environment: Python 3 and Jupyter notebook
# 
# Libraries used:
# * pandas
# * re
# * nltk
# * Counter
# * stopwords
# * RegexpTokenizer
# 
# ## Introduction
# * In this task, I am working with a dataset of 19,662 clothing reviews. 
# * The primary goal is to perform basic text pre-processing on the "Review Text" feature and generate a cleaned dataset along with a vocabulary file. 
# * The pre-processing steps include tokenization, removing stopwords, filtering out rare and frequent words, and other necessary clean-up tasks.
# * The expected output in this task includes a cleaned dataset and a sorted vocab.txt file with unigram vocabulary.

# ## Importing libraries
# 
# #### Brief details about the each library that I used:
# 
# * Pandas is used for handling data in table format (like CSV files)
# * Regular expression library, used for finding and matching patterns in text
# * Counter helps count how many times each word appears
# * NLTK is a library used for natural language processing
# * Stopwords are common words (like 'the', 'and') that we may want to remove

# In[1]:


#Importing necessary libraries
import pandas as pd
import re
import numpy as np 
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer

#Downloading NLTK's English stopwords
nltk.download('stopwords')


# ### 1.1 Examining and loading data

# ### Loading the given data set 

# In[2]:


#Loading the given data set 
clothing_df = pd.read_csv('assignment3.csv')


# ### T1. 1, Examining the loaded data set
# * .head() to first few rows of the dataset
# * .info() to fetch information about the columns and data type
# * len() to get the number of reviews and the length of the longest review
# * .isnull() to check if there are any null values in the dataset
# * .sum() to count the total number of null valus

# In[3]:


print("Data set information:")
clothing_df.info() #Provides information about the columns and data types
print("\nFirst five rows of the data set:")
clothing_df.head() #Displays the first few rows of the datase


# In[4]:


reviews = clothing_df['Review Text']

#Checking for missing values in column "Review Text" 
missing_reviews = reviews.isnull().sum()  #Counting how many missing (NaN) values are present in the column
print(f"\nNumber of missing reviews: {missing_reviews}")

#Number of reviews and the length of the longest review
num_reviews = len(reviews)
longest_review_length = clothing_df['Review Text'].str.len().max()
print(f"\nTotal number of reviews: {num_reviews}")
print(f"Length of the longest review: {longest_review_length} characters")

#Displaying sample reviews for a quick check
print("\nSample reviews:")
print(clothing_df['Review Text'].sample(5)) #Show 5 random sample reviews to inspect


# ### 1.2 Pre-processing data

# In[5]:


#Definign the given regular expression pattern to match words.
regex_pattern = r"[a-zA-Z]+(?:[-'][a-zA-Z]+)?"


# ###### T1.2,3 Code to tokenize the review text and converting all the words into lower case

# In[6]:


tokenizer = RegexpTokenizer(regex_pattern)

def tokenize_review(review):
    tokens = tokenizer.tokenize(review) #Tokenizing the review text using RegexpTokenizer
    lowercase_tokens = [token.lower() for token in tokens] #Converting each token to lowercase
    return lowercase_tokens

tokenized_reviews = clothing_df['Review Text'].astype(str).apply(tokenize_review) #Applying the tokenization function to each review in the 'Review Text' column

print(tokenized_reviews)

token_counts = tokenized_reviews.apply(len) #To calculate the number of tokens (words) in each review
print("\nCount of tokens in each row: ")
print(token_counts.head())


# ###### T1. 4, Code to remove words with a length less than 2 (e.g., 'e', 'i', 'a')
# - The Count of number of tokens in each row proves words with a length less than 2 were removed

# In[7]:


def remove_short_words(tokens):
    return [word for word in tokens if len(word) >= 2]  #retains words with 2 or more characters

cleaned_reviews = tokenized_reviews.apply(remove_short_words)

print(cleaned_reviews)

token_counts = cleaned_reviews.apply(len) #to calculates the number of tokens (words) in each review
print("\nCount of tokens in each row: ")
print(token_counts.head())


# ##### T1. 5, The code below does the following operations (This is required for removing stopwords from the tokenized reviews)
# 
# - Loading the stopwords from the provided stopwords_en.txt file
# - Reading each line from the file, removing extra spaces, and creating a set (unique words only)
# - Combine the provided stopwords with NLTK's built-in English stopwords
# - Combining both sets of stopwords into one

# In[8]:


with open('stopwords_en.txt', 'r') as f:
    stopwords = set([line.strip() for line in f]) 
print ("The list of stopwords is as below: \n")
print(stopwords)
print ("\nThe length of stopwords is: " + str(len(stopwords)))


# ##### T1. 5, Code to remove stopwords from the tokenized reviews

# In[9]:


#Function to remove stopwords
def remove_stopwords(tokens):
    return [word for word in tokens if word not in stopwords] #Removes words that are in stopwords list

cleaned_reviews = cleaned_reviews.apply(remove_stopwords)#Applying the function to remove stopwords from each review

print(cleaned_reviews)


# In[10]:


#Combining all tokens into one list (from all reviews)
all_tokens = [word for review in cleaned_reviews for word in review]


# In[11]:


word_freq = Counter(all_tokens)
print(word_freq)


# ##### T1.6, Code to remove word that appears only once in the document collection, based on term frequency

# In[12]:


def remove_rare_words(tokens):
    return [word for word in tokens if word_freq[word] > 1]  # Keep words that appear more than once

# Apply the function to remove rare words from each review
cleaned_reviews = cleaned_reviews.apply(remove_rare_words)

print(cleaned_reviews)

# Calculate the number of tokens (words) in each review
token_counts = cleaned_reviews.apply(len)
print("\nCount of tokens in each row: ")
print(token_counts.head())


# ##### T1.7, Code to calculate how many reviews each word appears in (document frequency)

# In[13]:


def calculate_doc_frequency(reviews):
    doc_freq = Counter()
    for review in reviews:
        unique_tokens = set(review) #Converting review to a set to remove duplicate words within a review
        for token in unique_tokens:
            doc_freq[token] += 1  #Incrementing count for each unique word
    return doc_freq

doc_freq = calculate_doc_frequency(cleaned_reviews) #To calculate how many reviews each word appears in


# In[14]:


print (doc_freq)


# In[15]:


top_20_words = [word for word, count in doc_freq.most_common(20)] #To get the top 20 words by document frequency

print("Below are top 20 words by document frequency:\n" + str(top_20_words))


# ##### T1. 7, Function to remove the top 20 most common words from each review

# In[16]:


def remove_top_words(tokens):
    return [word for word in tokens if word not in top_20_words] #Removes the most common words from the list
cleaned_reviews = cleaned_reviews.apply(remove_top_words) #Applying the function to remove the top 20 most common words from each review


# In[17]:


print (cleaned_reviews)


# ## T1. 8, Saving required outputs
# * I dropped the rows that has empty strings
# * I the saved the original dataframe with the new "Processed Review Text" column to 'processed.csv'

# In[18]:


clothing_df['Processed Review Text'] = cleaned_reviews.apply(lambda tokens: ' '.join(tokens)) #Joining the list of tokens back into a single string
clothing_df['Processed Review Text'] = clothing_df['Processed Review Text'].fillna('')#Replace NaN values with an empty string in 'Processed Review Text'
clothing_df = clothing_df.drop(clothing_df[clothing_df['Processed Review Text'].str.strip() == ''].index) #dropping the rows that has empty strings
clothing_df.to_csv('processed.csv', index=False) #Saving the original dataframe with the new "Processed Review Text" column to 'processed.csv'


# ##### T1. 9, Creating a sorted vocabulary of all the words from the cleaned reviews

# In[19]:


Filtered_tokens = [word for review in cleaned_reviews for word in review]
vocabulary = sorted(set(Filtered_tokens)) #Getting the unique words and sorting them alphabetically


# In[20]:


vocabulary


# ##### T1. 9, Saving the vocabulary to a text file in the format word:index

# In[21]:


with open('vocab.txt', 'w') as vocab_file:
    for idx, word in enumerate(vocabulary): #Loop through the vocabulary, giving each word an index
        vocab_file.write(f"{word}:{idx}\n") #Writes each word and its index to the file


# #### Function to calculate statistics for cleaned reviews

# In[22]:


def calculate_stats(cleaned_reviews):
    words = [word for review in cleaned_reviews for word in review]#Flatten the list of tokenized reviews into one list of tokens
    vocab = set(words) #Create a vocabulary by using set() to remove duplicate
    lexical_diversity = len(vocab) / len(words) if len(words) > 0 else 0 #Lexical diversity is the ratio of unique words (vocab size) to total tokens
    review_lengths = [len(review) for review in cleaned_reviews] #Calculate the number of tokens in each review

    print(f"Vocabulary size: {len(vocab)}")
    print(f"Total number of tokens: {len(words)}")
    print(f"Lexical diversity: {lexical_diversity}")
    print(f"Total number of reviews: {len(cleaned_reviews)}")
    print(f"Average review length: {np.mean(review_lengths):.2f}")
    print(f"Max review length: {np.max(review_lengths)}")
    print(f"Min review length: {np.min(review_lengths)}")
    print(f"Standard deviation of review length: {np.std(review_lengths):.2f}")
    
calculate_stats(cleaned_reviews) #Calculate and display the statistics for cleaned reviews


# ## Summary
# 
# * In this task, I performed several important text pre-processing steps on clothing reviews. I learned to effectively tokenize text by applying the given regular expression pattern, converting tokens to lowercase, and filtering out short words. By removing the provided stopwords, I gained a deeper understanding of how to eliminate common words that may not contribute to meaningful analysis.
# 
# * I also understood the importance of removing rare words that appear only once in the dataset, as well as the top 20 most frequent words, to refine the data further. This helped me recognize how word frequency impacts the quality of the vocabulary for modeling.
# 
# * I also learned to calculate various statistics, such as vocabulary size, total tokens, lexical diversity, and average review length, which provided insights into the dataset's characteristics. 
# 
# * Overall, this task enhanced my practical skills in text pre-processing and deepened my understanding of its significance in preparing data for analysis and modeling. I now feel more confident in handling and analyzing textual data efficiently.

# # References
# * Rmit Canvas >> Advanced Programming >> Syllabus >> Week6: https://rmit.instructure.com/courses/125024/pages/week-6-activities-2?module_item_id=6449435
# * Rmit Canvas >> Advanced Programming >> Syllabus >> Week7: https://rmit.instructure.com/courses/125024/pages/week-7-activities-2?module_item_id=6449435
# * Rmit Canvas >> Advanced Programming >> Syllabus >> Week8: https://rmit.instructure.com/courses/125024/pages/week-8-activities-2?module_item_id=6449435
# * Installing NLTK Data: https://www.nltk.org/data.html
# * NLTK stop words:https://pythonspot.com/nltk-stop-words/
# * tokenize — Tokenizer for Python source: https://docs.python.org/3/library/tokenize.html
