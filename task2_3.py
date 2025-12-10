#!/usr/bin/env python
# coding: utf-8

# # Assignment 2: Milestone I Natural Language Processing
# ## Task 2&3
# #### Student Name: Rohan Nagansur
# #### Student ID: 3863467
# 
# 
# Environment: Python 3 and Jupyter notebook
# 
# Libraries used: please include all the libraries you used in your assignment, e.g.,:
# * pandas
# * re
# * numpy
# * CountVectorizer
# * TfidfVectorizer
# * RegexpTokenizer
# * gensim.downloader
# 
# ## Introduction 
# ##### Task 2: Generating Feature Representations for Clothing Reviews
# * In this task, I will focus on creating various types of feature representations for clothing reviews
# * The main goal is to represent the review descriptions using different models while ignoring the review titles.
# * I will generate a Count vector representation for each review based on the vocabulary created in Task 1. This will help quantify how often words appear in the reviews.(Bag-of-words mode)
# * I have choosen GoogleNews300 language model
# * I will create two types of feature representations for the reviews:
#    i) TF-IDF Weighted Representation - This highlights important words in the reviews based on their frequency and importance. ii) Unweighted Representation - This treats all words equally, providing a simpler view of the review content.
#     
# * I will then produce a file named count_vectors.txt that will contain the sparse count vector representation for the clothing reviews. Each entry will include the review's index and its word frequency in a given format.
# 
# ##### Task 3: Clothing Review Classification
# * In this task, I will build machine learning models to classify clothing item reviews using Linear Regression model. 
# * I will compare different Word2Vec models from Task 2 using Linear Regression to find the best-performing model.
# * I will test if adding the review title along with the review text improves accuracy by conducting experiments with:
# i) Only the title
# ii) Only the review text
# iii) Both title and review text combined.
# 
# * I will then evaluate model performance using 5-fold cross-validation for reliable comparisons.
# * At the end, I will investigate how different Word2Vec models and features affect classification accuracy.

# ## Importing libraries 

# In[1]:


#Importing necessary libraries
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from nltk.tokenize import RegexpTokenizer
import numpy as np
from collections import Counter
import gensim.downloader as api


# ## Task 2. Generating Feature Representations for Clothing Items Reviews

# #### Explanation:
# * I loaded the processed.csv file into a DataFrame named df. (rows with nan string values are dropped in task 1)
# * Split each review into individual words, creating a list of lists called tokenized_reviews.
# * Read the vocabulary from vocab.txt into a dictionary that mapped words to their frequency counts.
# * I then Set up a CountVectorizer using the vocabulary to convert the text data into numerical format.
# * Transformed the processed review texts into a count vector representation, resulting in a matrix of word counts for each review.
# #### This code prepared the review data for analysis by cleaning, tokenizing, and converting it into a format suitable for computer to read.

# In[2]:


processed_df = pd.read_csv('processed.csv') #Loading the processed reviews (rows with nan string values are dropped in task 1)
tokenized_reviews = [review.split() for review in processed_df['Processed Review Text']]
#Loading the vocabulary from Task 1
with open('vocab.txt','r') as f:
    vocab = {line.split(':')[0]:int(line.split(':')[1]) for line in f}
cVectorizer = CountVectorizer(analyzer="word", vocabulary=vocab) #Initialising the CountVectorizer using the provided vocabulary
count_features = cVectorizer.fit_transform(processed_df['Processed Review Text']) #Generating the count vector representation for the reviews
processed_df['Processed Review Text'] = tokenized_reviews


# In[3]:


processed_df.head() #checking the first five rows of the DataFrame


# In[4]:


processed_df.info() #getting a summary of the DataFrame's structure (column names, data types, non-null counts, etc.,)


# In[5]:


tokenized_reviews[1] #checking the list of words (tokens) from the first review (index 0) in the tokenized_reviews list.


# ### Saving Output

# #### Explaination
# * The code below saves the count vector representations to a file called count_vectors.txt. 
# * For each row in the count_features matrix, it changes the row into a coordinate format, organises the non-zero counts as column:index, and writes this data to the file, starting with the row index.

# In[6]:


with open('count_vectors.txt','w') as f_out:
    for idx, row in enumerate(count_features):
        row_data = row.tocoo()  #Convert to sparse matrix format (row, column, data)
        row_rep = ','.join([f"{col}:{count}" for col, count in zip(row_data.col,row_data.data)]) #Sparse representation
        f_out.write(f"#{idx},{row_rep}\n")


# #### Validation

# In[7]:


def validator(data_features, vocab, review_index, review_texts, processed_review_texts, tokenized_reviews):
    print("Review ID:", review_index) #Print out the Review ID (index in this case)
    print("-"*115)
    
    print("Original Review Text:",review_texts[review_index]) #Printing the original text of the review
    print("-"*115)
    
    print("processed Review:", tokenized_reviews[review_index]) #Printing the tokenized version of the review
    print("-"*115)
    
    print("Vector representation (word:value):") #Printing the vector representation (word:value format)
    
    for word, value in zip(vocab.keys(), data_features.toarray()[review_index]): #We zip the vocabulary and the vector representation (count or TF-IDF) for this review
        if value > 0:  #only printing words that are present (with a value > 0)
            print(f"{word}:{value}", end=' ')
    print("\n")


# In[8]:


review_index = 1
validator(count_features, vocab, review_index, processed_df['Review Text'], processed_df['Processed Review Text'], tokenized_reviews)


# #### Explanation: Unweighted document vectors
# * I loaded a pre-trained Word2Vec model and defined a function called docvecs to generate unweighted document embeddings from a list of tokenized documents. 
# * I then initialised an array for the document vectors and iterated through each document, filtering out valid words that were present in the Word2Vec model. 
# * Computed the sum vector of these valid words. If a document had no valid words, I assigned a zero vector.
# * Finally, I generated the unweighted document vectors and saved them to a file named unweighted_word2vec_embeddings.txt.

# In[9]:


word2vec_model = api.load('word2vec-google-news-300')

def docvecs(embeddings, docs):#Function to generate unweighted document embeddings using Word2Vec
    vecs = np.zeros((len(docs), embeddings.vector_size))  # Create an empty array for document vectors
    for i, doc in enumerate(docs):
        valid_keys = [term for term in doc if term in embeddings.key_to_index] #Filtering valid words (those present in the Word2Vec model's vocabulary)
        #code to handle case with no valid words
        if valid_keys:
            docvec = np.vstack([embeddings[term] for term in valid_keys])  #Stack word vectors
            docvec = np.sum(docvec, axis=0)  # word vectors for the document
            vecs[i, :] = docvec
        else:
            vecs[i, :] = np.zeros(embeddings.vector_size) #Returns zero vector if no valid words
    return vecs

unweighted_word2vec_embeddings = docvecs(word2vec_model, tokenized_reviews) #Generating unweighted document vectors using Word2Vec


# In[10]:


unweighted_word2vec_embeddings[1] #Checking unweighted embeddings of index 1


# #### Explanation: TF-IDF weighted Word2Vec document embeddings
# 
# I created a TF-IDF vectorizer using a pre-defined vocabulary and generated a TF-IDF matrix for the processed reviews. Then, I defined the doc_wordweights function to build a dictionary mapping each word to its TF-IDF weight for every document. I used this to generate the TF-IDF weights for each document.
# 
# I then wrote the weighted_docvecs function to calculate weighted document embeddings by multiplying the Word2Vec vectors of valid words with their corresponding TF-IDF weights. For each document, I calculated the weighted sum of word vectors and stored the document embeddings.
# 
# Finally, I generated the TF-IDF weighted Word2Vec document embeddings and saved them to a file called tfidf_weighted_word2vec_embeddings.txt.

# In[11]:


processed_df = pd.read_csv('processed.csv')
# Loading the vocabulary from Task 1
with open('vocab.txt', 'r') as f:
    vocab = {line.split(':')[0]: int(line.split(':')[1]) for line in f}
    
tfidf_vectorizer = TfidfVectorizer(analyzer='word', vocabulary=vocab) #Creating the TF-IDF vectorizer
tfidf_matrix = tfidf_vectorizer.fit_transform(processed_df['Processed Review Text']) #Generating the TF-IDF matrix for the reviews

#Creating a dictionary of word:TF-IDF for each document
def doc_wordweights(tfidf_matrix, vocab):
    tfidf_weights = []
    feature_names = tfidf_vectorizer.get_feature_names_out()
    
    for doc_idx in range(tfidf_matrix.shape[0]):
        feature_index = tfidf_matrix[doc_idx, :].nonzero()[1]
        tfidf_scores = zip(feature_index, [tfidf_matrix[doc_idx, x] for x in feature_index])
        tfidf_weights.append({feature_names[i]: s for i, s in tfidf_scores})    
    
    return tfidf_weights

tfidf_weights = doc_wordweights(tfidf_matrix, vocab) #To get TF-IDF weights for each document

#Function to generate weighted document vectors using Word2Vec and TF-IDF
def weighted_docvecs(embeddings, tfidf, docs):
    vecs = np.zeros((len(docs), embeddings.vector_size))
    for i, doc in enumerate(docs):
        valid_keys = [term for term in doc if term in embeddings.key_to_index]
        tf_weights = [float(tfidf[i].get(term, 0.)) for term in valid_keys]
        assert len(valid_keys) == len(tf_weights)
        weighted = [embeddings[term] * w for term, w in zip(valid_keys, tf_weights)]
        if weighted:  #Checking if weighted vectors are available
            docvec = np.vstack(weighted)
            docvec = np.sum(docvec, axis=0)
            vecs[i, :] = docvec  #Assigning the document vector
    return vecs

weighted_word2vec_embeddings = weighted_docvecs(word2vec_model, tfidf_weights, tokenized_reviews) #Generating TF-IDF weighted document vectors using Word2Vec


# In[12]:


tfidf_weights


# In[13]:


weighted_word2vec_embeddings[0]


# ## Task 3. Clothing Review Classification
# 
# #### Explaination
# 
# * I trained a logistic regression model on three different feature sets: count vectors, unweighted Word2Vec embeddings, and TF-IDF weighted Word2Vec embeddings. 
# * For each, I split the data into training and test sets, trained the model, and evaluated its accuracy to compare the performance of the different representations.

# In[14]:


seed = 0
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression


# In[15]:


# creating training and test split
X_train, X_test, y_train, y_test,train_indices,test_indices = train_test_split(count_features, processed_df['Recommended IND'], list(range(0,len(processed_df))),test_size=0.33, random_state=seed)

model = LogisticRegression(max_iter = 400,random_state=seed)
model.fit(X_train, y_train)
model.score(X_test, y_test)


# In[16]:


# creating training and test split
X_train, X_test, y_train, y_test,train_indices,test_indices = train_test_split(unweighted_word2vec_embeddings, processed_df['Recommended IND'], list(range(0,len(processed_df))),test_size=0.33, random_state=seed)

model = LogisticRegression(max_iter = 400,random_state=seed)
model.fit(X_train, y_train)
model.score(X_test, y_test)


# In[17]:


# creating training and test split
X_train, X_test, y_train, y_test,train_indices,test_indices = train_test_split(weighted_word2vec_embeddings, processed_df['Recommended IND'], list(range(0,len(processed_df))),test_size=0.33, random_state=seed)

model = LogisticRegression(max_iter = 400,random_state=seed)
model.fit(X_train, y_train)
model.score(X_test, y_test)


# ###### Explaination for code below:
# * I looped through three feature sets (count vectors, unweighted Word2Vec embeddings, and TF-IDF weighted Word2Vec embeddings), trained a logistic regression model on each, and printed the accuracy. 
# * This is just for overall visualisation of accuracies 

# In[18]:


models = [count_features,unweighted_word2vec_embeddings,weighted_word2vec_embeddings]
model_names = ["count_features","unweighted_word2vec_embeddings","weighted_word2vec_embeddings"]
for i in range(0,len(models)): #loop through each model
    dv = models[i]
    name = model_names[i]
    # features = dv.to_numpy() # convert the dataframe stored features to an numpy array
    #features = dv
    #print(name + ": tSNE 2 dimensional projected Feature space")
    #plotTSNE(df['Recommended IND'],features)
    
    # creating training and test split
    X_train, X_test, y_train, y_test,train_indices,test_indices = train_test_split(dv, processed_df['Recommended IND'], list(range(0,len(processed_df))),test_size=0.33, random_state=seed)

    model = LogisticRegression(max_iter = 2000,random_state=seed)
    model.fit(X_train, y_train)
    print("Accuracy: ", model.score(X_test, y_test))
    print('\n\n')


# ##### Explaiantion
# 
# In the following code, I am using K-Fold cross-validation with 5 splits to evaluate the performance of three different feature representations
# * I initialized a 5-fold cross-validation object that splits the dataset into 5 parts, basically shuffling the data before splitting.
# * I then defined a function evaluate() to train a logistic regression model and return its accuracy score on the test set.
# * A DataFrame cv_df is created to store the accuracy scores for each fold across the three models: count vector features, unweighted Word2Vec embeddings, and TF-IDF weighted Word2Vec embeddings.
# * For each fold (5 total), I Split the dataset into training and test sets for both the features and labels. Trained the logistic regression model using each feature set, Stored the accuracy of each model in the DataFrame for the corresponding fold.
# 
# ###### This allowed me to evaluate how well each model performs across different folds of the data, hence giving a more reliable estimate of model performance

# In[19]:


from sklearn.model_selection import KFold
num_folds = 5
kf = KFold(n_splits= num_folds, random_state=seed, shuffle = True) # initialise a 5 fold validation
print(kf)


# In[20]:


def evaluate(X_train,X_test,y_train, y_test,seed):
    model = LogisticRegression(random_state=seed)
    model.fit(X_train, y_train)
    return model.score(X_test, y_test)


# In[21]:


labels = processed_df['Recommended IND']


# In[22]:


num_models = 3
cv_df = pd.DataFrame(columns = ['count_features','Unweighted_Embedding','Weighted_Embedding'],index=range(num_folds)) # creates a dataframe to store the accuracy scores in all the folds

fold = 0
for train_index, test_index in kf.split(list(range(0,len(labels)))):
    y_train = [labels[i] for i in train_index]
    y_test = [labels[i] for i in test_index]

    X_train_count, X_test_count = count_features[train_index], count_features[test_index]
    cv_df.loc[fold,'count_features'] = evaluate(count_features[train_index],count_features[test_index],y_train,y_test,seed)
    
    X_train_unweighted, X_test_unweighted = unweighted_word2vec_embeddings[train_index], unweighted_word2vec_embeddings[test_index]
    cv_df.loc[fold,'Unweighted_Embedding'] = evaluate(unweighted_word2vec_embeddings[train_index],unweighted_word2vec_embeddings[test_index],y_train,y_test,seed)

    X_train_weighted, X_test_weighted = weighted_word2vec_embeddings[train_index], weighted_word2vec_embeddings[test_index]
    cv_df.loc[fold,'Weighted_Embedding'] = evaluate(weighted_word2vec_embeddings[train_index],weighted_word2vec_embeddings[test_index],y_train,y_test,seed)
    
    fold +=1


# # Accuracies of only description/text of the review

# In[23]:


cv_df


# ### Q1: Language model comparisons:
# To answer this question, I compared three language models based on their performance in classifying clothing reviews using a Logistic Regression classifier. The models evaluated were:
# 
# * Count Features: This approach achieved the highest accuracy across all folds, with a maximum score of 87.99% in fold 4. It consistently outperformed the other models, indicating that a simple count of words is effective for this classification task.
# * Unweighted Word2Vec Embedding: This model showed good performance, with the best accuracy reaching 86.70% in fold 1. While it was competitive, it did not reach the performance level of the Count Features method.
# * Weighted Word2Vec Embedding: This model had the lowest accuracy, peaking at 86.16% in fold 1. It suggests that while weighting can be beneficial, it was not as effective in this specific context.
# 
# ##### Overall, the Count Features model performed the best among the three evaluated models, highlighting the effectiveness of basic word counting techniques in this classification task.

# ## Q2:Does more information provide higher accuracy?
# 
# ##### Answer
# To investigate whether including additional information from clothing reviews improves model accuracy, I followed these steps:
# 
# * Data Preparation: I ensured the dataset included both the title and description of the clothing reviews.
# * Feature Representation: Created a feature representation using only the title.
# * Used the previously generated features for only the description.
# * Generated combined features by concatenating the title and description.
# 
# Model Training and Evaluation
# 
# * I trained a Logistic Regression model for each representation.
# * Applied 5-fold cross-validation to evaluate model performance and accuracy.
# 
# ##### Note: I am not explaining the code below as I have used the same method that I used in task 1 and task 2. the explaination for this code has already been covered above.
# 

# In[24]:


print("Data set information:")
processed_df.info() #Provides information about the columns and data types
print("\nFirst five rows of the data set:")
processed_df.head() #Displays the first few rows of the datase


# In[25]:


reviews = processed_df['Title']

#Checking for missing values in column "Review Text" 
missing_reviews = reviews.isnull().sum()  #Counting how many missing (NaN) values are present in the column
print(f"\nNumber of missing reviews: {missing_reviews}")

#Number of reviews and the length of the longest review
num_reviews = len(reviews)
longest_review_length = processed_df['Title'].str.len().max()
print(f"\nTotal number of reviews: {num_reviews}")
print(f"Length of the longest review: {longest_review_length} characters")

#Displaying sample reviews for a quick check
print("\nSample reviews:")
print(processed_df['Title'].sample(5)) #Show 5 random sample reviews to inspect


# In[26]:


reviews.head()


# In[27]:


#Definign the given regular expression pattern to match words.
regex_pattern = r"[a-zA-Z]+(?:[-'][a-zA-Z]+)?"


# In[28]:


tokenizer = RegexpTokenizer(regex_pattern)

def tokenize_review(review):
    tokens = tokenizer.tokenize(review) #Tokenizing the review text using RegexpTokenizer
    lowercase_tokens = [token.lower() for token in tokens] #Converting each token to lowercase
    return lowercase_tokens

tokenized_reviews = processed_df['Title'].astype(str).apply(tokenize_review) #Applying the tokenization function to each review in the 'Review Text' column

print(tokenized_reviews)

token_counts = tokenized_reviews.apply(len) #To calculate the number of tokens (words) in each review
print("\nCount of tokens in each row: ")
print(token_counts.head())


# In[29]:


def remove_short_words(tokens):
    return [word for word in tokens if len(word) >= 2]  #retains words with 2 or more characters
cleaned_titles = tokenized_reviews.apply(remove_short_words)

print(cleaned_titles)

token_counts = cleaned_titles.apply(len) #to calculates the number of tokens (words) in each review
print("\nCount of tokens in each row: ")
print(token_counts.head())


# In[30]:


with open('stopwords_en.txt', 'r') as f:
    stopwords = set([line.strip() for line in f]) 
print ("The list of stopwords is as below: \n")
print(stopwords)
print ("\nThe length of stopwords is: " + str(len(stopwords)))


# In[31]:


#Function to remove stopwords
def remove_stopwords(tokens):
    return [word for word in tokens if word not in stopwords] #Removes words that are in stopwords list

cleaned_titles = cleaned_titles.apply(remove_stopwords)#Applying the function to remove stopwords from each review

print(cleaned_titles)


# In[32]:


#Combining all tokens into one list (from all reviews)
all_tokens = [word for review in cleaned_titles for word in review]


# In[33]:


print(cleaned_titles)


# In[34]:


word_freq = Counter(all_tokens)
print(word_freq)


# In[35]:


def remove_rare_words(tokens):
    return [word for word in tokens if word_freq[word] > 1]  # Keep words that appear more than once

# Apply the function to remove rare words from each review
cleaned_titles = cleaned_titles.apply(remove_rare_words)

print(cleaned_titles)

# Calculate the number of tokens (words) in each review
token_counts = cleaned_titles.apply(len)
print("\nCount of tokens in each row: ")
print(token_counts.head())


# In[36]:


def calculate_doc_frequency(reviews):
    doc_freq = Counter()
    for review in reviews:
        unique_tokens = set(review) #Converting review to a set to remove duplicate words within a review
        for token in unique_tokens:
            doc_freq[token] += 1  #Incrementing count for each unique word
    return doc_freq

doc_freq = calculate_doc_frequency(cleaned_titles) #To calculate how many reviews each word appears in
print (doc_freq)


# In[37]:


top_20_words = [word for word, count in doc_freq.most_common(20)] #To get the top 20 words by document frequency

print("Below are top 20 words by document frequency:\n" + str(top_20_words))


# In[38]:


def remove_top_words(tokens):
    return [word for word in tokens if word not in top_20_words] #Removes the most common words from the list

cleaned_titles = cleaned_titles.apply(remove_top_words) #Applying the function to remove the top 20 most common words from each review

print (cleaned_titles)


# In[39]:


processed_df['Processed Title'] = cleaned_titles


# In[40]:


processed_df.head()


# In[41]:


processed_df['Processed Title'] = processed_df['Processed Title'].apply(lambda x: ' '.join(x) if isinstance(x, list) else x)
# Drop rows where 'cleaned_titles' is an empty string
processed_df = processed_df.drop(processed_df[processed_df['Processed Title'].str.strip() == ''].index)
processed_df['Combined Text'] = processed_df['Processed Review Text'] + ' ' + processed_df['Processed Title']


# In[42]:


processed_df.head()


# In[43]:


#Loading the vocabulary from Task 1
tokenized_reviews = [review.split() for review in processed_df['Processed Title']]
#processed_df['Processed Title'] = [' '.join(tokens) for tokens in processed_df['Processed Title']] #Since I haev tokenized and need to revert back to raw text format
with open('vocab.txt', 'r') as f:
    vocab = {line.split(':')[0]: int(line.split(':')[1]) for line in f}
cVectorizer = CountVectorizer(analyzer="word", vocabulary=vocab) #Initialising the CountVectorizer using the provided vocabulary
count_features = cVectorizer.fit_transform(processed_df['Processed Title']) #Generating the count vector representation for the reviews
processed_df['Processed Title'] = tokenized_reviews


# In[44]:


unweighted_word2vec_embeddings = docvecs(word2vec_model, tokenized_reviews) #Generating unweighted document vectors 


# In[45]:


unweighted_word2vec_embeddings[1]


# In[46]:


processed_df['Processed Title'] = [' '.join(tokens) for tokens in processed_df['Processed Title']]
tfidf_vectorizer = TfidfVectorizer(analyzer='word', vocabulary=vocab) #Creating the TF-IDF vectorizer
tfidf_matrix = tfidf_vectorizer.fit_transform(processed_df['Processed Title']) #Generating the TF-IDF matrix for the reviews


# In[47]:


weighted_word2vec_embeddings = weighted_docvecs(word2vec_model, tfidf_weights, tokenized_reviews) #Generating TF-IDF weighted document vectors using Word2Vec


# In[48]:


tfidf_weights = doc_wordweights(tfidf_matrix, vocab)


# In[49]:


tfidf_weights[1] #


# In[50]:


# Debugging check if Number of documents in tfidf_weights is same as Number of documents in tokenized_reviews
print(f"Number of documents in tfidf_weights: {len(tfidf_weights)}")
print(f"Number of documents in tokenized_reviews: {len(tokenized_reviews)}")


# In[51]:


weighted_word2vec_embeddings = weighted_docvecs(word2vec_model, tfidf_weights, tokenized_reviews)


# In[52]:


weighted_word2vec_embeddings[1]


# In[53]:


seed = 0
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression


# In[54]:


# creating training and test split
X_train, X_test, y_train, y_test,train_indices,test_indices = train_test_split(count_features, processed_df['Recommended IND'], list(range(0,len(processed_df))),test_size=0.33, random_state=seed)

model = LogisticRegression(max_iter = 400,random_state=seed)
model.fit(X_train, y_train)
model.score(X_test, y_test)


# In[55]:


# creating training and test split
X_train, X_test, y_train, y_test,train_indices,test_indices = train_test_split(unweighted_word2vec_embeddings, processed_df['Recommended IND'], list(range(0,len(processed_df))),test_size=0.33, random_state=seed)

model = LogisticRegression(max_iter = 400,random_state=seed)
model.fit(X_train, y_train)
model.score(X_test, y_test)


# In[56]:


# creating training and test split
X_train, X_test, y_train, y_test,train_indices,test_indices = train_test_split(weighted_word2vec_embeddings, processed_df['Recommended IND'], list(range(0,len(processed_df))),test_size=0.33, random_state=seed)

model = LogisticRegression(max_iter = 400,random_state=seed)
model.fit(X_train, y_train)
model.score(X_test, y_test)


# In[57]:


models = [count_features,unweighted_word2vec_embeddings,weighted_word2vec_embeddings]
model_names = ["count_features","unweighted_word2vec_embeddings","weighted_word2vec_embeddings"]
for i in range(0,len(models)): #loop through each model
    dv = models[i]
    name = model_names[i]
    # features = dv.to_numpy() # convert the dataframe stored features to an numpy array
    #features = dv
    #print(name + ": tSNE 2 dimensional projected Feature space")
    #plotTSNE(df['Recommended IND'],features)
    
    # creating training and test split
    X_train, X_test, y_train, y_test,train_indices,test_indices = train_test_split(dv, processed_df['Recommended IND'], list(range(0,len(processed_df))),test_size=0.33, random_state=seed)

    model = LogisticRegression(max_iter = 2000,random_state=seed)
    model.fit(X_train, y_train)
    print("Accuracy: ", model.score(X_test, y_test))
    print('\n\n')


# In[58]:


from sklearn.model_selection import KFold
num_folds = 5
kf = KFold(n_splits= num_folds, random_state=seed, shuffle = True) # initialise a 5 fold validation
print(kf)


# In[59]:


def evaluate(X_train,X_test,y_train, y_test,seed):
    model = LogisticRegression(random_state=seed)
    model.fit(X_train, y_train)
    return model.score(X_test, y_test)


# In[60]:


labels = processed_df['Recommended IND']


# In[61]:


print(labels.head())  #Inspecting first few rows of labels
print(labels.index)    #Checking the index values of labels


# In[62]:


labels = labels.reset_index(drop=True)  # Reset index to make it a range (0, 1, 2, ...)


# In[63]:


num_models = 3
cv_df = pd.DataFrame(columns = ['count_features','Unweighted_Embedding','Weighted_Embedding'],index=range(num_folds)) # creates a dataframe to store the accuracy scores in all the folds

fold = 0
for train_index, test_index in kf.split(list(range(0,len(labels)))):
    y_train = [labels[i] for i in train_index]
    y_test = [labels[i] for i in test_index]

    X_train_count, X_test_count = count_features[train_index], count_features[test_index]
    cv_df.loc[fold,'count_features'] = evaluate(count_features[train_index],count_features[test_index],y_train,y_test,seed)
    
    X_train_unweighted, X_test_unweighted = unweighted_word2vec_embeddings[train_index], unweighted_word2vec_embeddings[test_index]
    cv_df.loc[fold,'Unweighted_Embedding'] = evaluate(unweighted_word2vec_embeddings[train_index],unweighted_word2vec_embeddings[test_index],y_train,y_test,seed)

    X_train_weighted, X_test_weighted = weighted_word2vec_embeddings[train_index], weighted_word2vec_embeddings[test_index]
    cv_df.loc[fold,'Weighted_Embedding'] = evaluate(weighted_word2vec_embeddings[train_index],weighted_word2vec_embeddings[test_index],y_train,y_test,seed)
    
    fold +=1


# # Accuracies of only title of the review

# In[64]:


cv_df


# In[65]:


#Loading the vocabulary from Task 1
tokenized_reviews = [review.split() for review in processed_df['Combined Text']]
#processed_df['Processed Title'] = [' '.join(tokens) for tokens in processed_df['Processed Title']] #Since I haev tokenized and need to revert back to raw text format
with open('vocab.txt', 'r') as f:
    vocab = {line.split(':')[0]: int(line.split(':')[1]) for line in f}
cVectorizer = CountVectorizer(analyzer="word", vocabulary=vocab) #Initialising the CountVectorizer using the provided vocabulary
count_features = cVectorizer.fit_transform(processed_df['Combined Text']) #Generating the count vector representation for the reviews
processed_df['Combined Text'] = tokenized_reviews


# In[66]:


unweighted_word2vec_embeddings = docvecs(word2vec_model, tokenized_reviews) #Generating unweighted document vectors 


# In[67]:


unweighted_word2vec_embeddings[1]


# In[68]:


processed_df['Combined Text'] = [' '.join(tokens) for tokens in processed_df['Combined Text']]
tfidf_vectorizer = TfidfVectorizer(analyzer='word', vocabulary=vocab) #Creating the TF-IDF vectorizer
tfidf_matrix = tfidf_vectorizer.fit_transform(processed_df['Combined Text']) #Generating the TF-IDF matrix for the reviews


# In[69]:


weighted_word2vec_embeddings = weighted_docvecs(word2vec_model, tfidf_weights, tokenized_reviews) #Generating TF-IDF weighted document vectors using Word2Vec


# In[70]:


tfidf_weights = doc_wordweights(tfidf_matrix, vocab)


# In[71]:


tfidf_weights[1] #


# In[72]:


#checking if Number of documents in tfidf_weights is same as Number of documents in tokenized_reviews
print(f"Number of documents in tfidf_weights: {len(tfidf_weights)}")
print(f"Number of documents in tokenized_reviews: {len(tokenized_reviews)}")


# In[73]:


weighted_word2vec_embeddings = weighted_docvecs(word2vec_model, tfidf_weights, tokenized_reviews)


# In[74]:


weighted_word2vec_embeddings[1]


# In[75]:


seed = 0
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression


# In[76]:


# creating training and test split
X_train, X_test, y_train, y_test,train_indices,test_indices = train_test_split(count_features, processed_df['Recommended IND'], list(range(0,len(processed_df))),test_size=0.33, random_state=seed)

model = LogisticRegression(max_iter = 400,random_state=seed)
model.fit(X_train, y_train)
model.score(X_test, y_test)


# In[77]:


# creating training and test split
X_train, X_test, y_train, y_test,train_indices,test_indices = train_test_split(unweighted_word2vec_embeddings, processed_df['Recommended IND'], list(range(0,len(processed_df))),test_size=0.33, random_state=seed)

model = LogisticRegression(max_iter = 400,random_state=seed)
model.fit(X_train, y_train)
model.score(X_test, y_test)


# In[78]:


# creating training and test split
X_train, X_test, y_train, y_test,train_indices,test_indices = train_test_split(weighted_word2vec_embeddings, processed_df['Recommended IND'], list(range(0,len(processed_df))),test_size=0.33, random_state=seed)

model = LogisticRegression(max_iter = 400,random_state=seed)
model.fit(X_train, y_train)
model.score(X_test, y_test)


# In[79]:


models = [count_features,unweighted_word2vec_embeddings,weighted_word2vec_embeddings]
model_names = ["count_features","unweighted_word2vec_embeddings","weighted_word2vec_embeddings"]
for i in range(0,len(models)): #loop through each model
    dv = models[i]
    name = model_names[i]
    # features = dv.to_numpy() # convert the dataframe stored features to an numpy array
    #features = dv
    #print(name + ": tSNE 2 dimensional projected Feature space")
    #plotTSNE(df['Recommended IND'],features)
    
    # creating training and test split
    X_train, X_test, y_train, y_test,train_indices,test_indices = train_test_split(dv, processed_df['Recommended IND'], list(range(0,len(processed_df))),test_size=0.33, random_state=seed)

    model = LogisticRegression(max_iter = 2000,random_state=seed)
    model.fit(X_train, y_train)
    print("Accuracy: ", model.score(X_test, y_test))
    print('\n\n')


# In[80]:


from sklearn.model_selection import KFold
num_folds = 5
kf = KFold(n_splits= num_folds, random_state=seed, shuffle = True) # initialise a 5 fold validation
print(kf)


# In[81]:


def evaluate(X_train,X_test,y_train, y_test,seed):
    model = LogisticRegression(random_state=seed)
    model.fit(X_train, y_train)
    return model.score(X_test, y_test)


# In[82]:


num_models = 3
cv_df = pd.DataFrame(columns = ['count_features','Unweighted_Embedding','Weighted_Embedding'],index=range(num_folds)) # creates a dataframe to store the accuracy scores in all the folds

fold = 0
for train_index, test_index in kf.split(list(range(0,len(labels)))):
    y_train = [labels[i] for i in train_index]
    y_test = [labels[i] for i in test_index]

    X_train_count, X_test_count = count_features[train_index], count_features[test_index]
    cv_df.loc[fold,'count_features'] = evaluate(count_features[train_index],count_features[test_index],y_train,y_test,seed)
    
    X_train_unweighted, X_test_unweighted = unweighted_word2vec_embeddings[train_index], unweighted_word2vec_embeddings[test_index]
    cv_df.loc[fold,'Unweighted_Embedding'] = evaluate(unweighted_word2vec_embeddings[train_index],unweighted_word2vec_embeddings[test_index],y_train,y_test,seed)

    X_train_weighted, X_test_weighted = weighted_word2vec_embeddings[train_index], weighted_word2vec_embeddings[test_index]
    cv_df.loc[fold,'Weighted_Embedding'] = evaluate(weighted_word2vec_embeddings[train_index],weighted_word2vec_embeddings[test_index],y_train,y_test,seed)
    
    fold +=1


# # Accuracies of both title and Review Text of a clothing item

# In[83]:


cv_df


# 
# ## Q2: Does More Information Provide Higher Accuracy?
# ###### Answer
# 
# In this task, I explored whether adding more information to the review data would improve the accuracy of the classification models. I conducted experiments using three different sets of features:
# 
# * Only the Description/Text of the Review: The accuracies for this feature set showed strong performance, with the highest accuracy reaching 0.879898 for the count features.
# * Only the Title of the Review: The accuracies here were lower, with the best accuracy at 0.860395. This indicates that the title alone does not provide enough information for accurate predictions.
# * Both Title and Detailed Review: Combining both features yielded the highest accuracies, with the maximum accuracy at 0.881152 for the count features. 
# 
# This clearly demonstrates that including both the title and the description significantly boosts model performance.
# 
# 

# ## Summary
# Task 2:
# * I focused on building different feature representations of clothing reviews to prepare for sentiment analysis. 
# * I explored techniques like Count Vectorization, TF-IDF, and Word Embeddings (both unweighted and weighted). 
# * I learned how to preprocess text data, including tokenization and stop word removal. 
# 
# This task helped me understand the importance of feature representation in improving the performance of machine learning models.
# 
# In Task 3:
# * I conducted experiments to compare the accuracy of models built on various feature representations. 
# * I trained models using only the title of the review, only the description, and both combined. 
# * By applying 5-fold cross-validation, I was able to evaluate the models effectively. 
# 
# From this task, I gained insights into how adding more information, such as the title, can impact the accuracy of the model. I also learned that considering additional features can enhance the model's ability to understand sentiment in reviews.

# # References
# * Rmit Canvas >> Advanced Programming >> Syllabus >> Week7: https://rmit.instructure.com/courses/125024/pages/week-7-activities-2?module_item_id=6449435
# * Rmit Canvas >> Advanced Programming >> Syllabus >> Week8: https://rmit.instructure.com/courses/125024/pages/week-8-activities-2?module_item_id=6449435
# * Rmit Canvas >> Advanced Programming >> Syllabus >> Week9: https://rmit.instructure.com/courses/125024/pages/week-9-activities-2?module_item_id=6449435
# * Word2Vec embeddings with TF-IDF: https://datascience.stackexchange.com/questions/28598/word2vec-embeddings-with-tf-idf
# * What does a weighted word embedding mean?: https://stackoverflow.com/questions/47727078/what-does-a-weighted-word-embedding-mean
# * Machine Learning Concept 9 : Word2Vec, Avg Word2Vec, Tf-Idf Word2Vec: https://medium.com/@chandu.bathula16/machine-learning-concept-9-71b6bd2ea77d
# * Weighted word2vec based on the distance of words: https://ieeexplore.ieee.org/document/8108974
# * What does a weighted word embedding mean?: https://stackoverflow.com/questions/47727078/what-does-a-weighted-word-embedding-mean
