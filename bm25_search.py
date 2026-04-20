#-------------------------------------------------------------------------
# AUTHOR: your name
# FILENAME: bm25_search.py
# SPECIFICATION: description of the program
# FOR: CS 5180- Assignment #4
# TIME SPENT: about a few hours
#-----------------------------------------------------------*/

# importing required libraries
import pandas as pd

from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# ---------------------------------------------------------
# Helper function: tokenize text and remove stopwords only
# ---------------------------------------------------------
def preprocess(text):
    tokens = text.lower().split()
    filtered_tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
    return filtered_tokens


# ---------------------------------------------------------
# 1. Load the input files
# ---------------------------------------------------------
docs = pd.read_csv("docs.csv")
queries = pd.read_csv("queries.csv")
relevance = pd.read_csv("relevance_judgments.csv")


# ---------------------------------------------------------
# 2. Build the BM25 index for the documents
# ---------------------------------------------------------
tokenized_docs = [preprocess(text) for text in docs["text"]]
bm25 = BM25Okapi(tokenized_docs)
doc_ids = docs["doc_id"].tolist()

# ---------------------------------------------------------
# 3. Process each query and compute AP values
# ---------------------------------------------------------
ap_results = {}

for _, row in queries.iterrows():
    query_id = row["query_id"]
    query_text = row["query_text"]

    tokenized_query = preprocess(query_text)

    scores = bm25.get_scores(tokenized_query)

    ranked_doc_ids = [doc_ids[i] for i in sorted(range(len(scores)),
                                                 key=lambda i: scores[i],
                                                 reverse=True)]
    
    relevant_set = set(relevance[(relevance["query_id"] == query_id) 
                                 & (relevance["judgment"] == "R")]["doc_id"])
    # -----------------------------------------------------
    # 4. Compute Average Precision (AP)
    # -----------------------------------------------------
    num_relevant = len(relevant_set)
    if num_relevant == 0:
        ap_results[query_id] = 0.0
        continue
    relevant_found = 0
    precision_sum = 0.0

    for rank, doc_id in enumerate(ranked_doc_ids, start = 1):
        if doc_id in relevant_set:
            relevant_found += 1
            precision_sum += relevant_found / rank

    ap = precision_sum / num_relevant
    ap_results[query_id] = ap
    
# ---------------------------------------------------------
# 5. Sort queries by AP in descending order
# ---------------------------------------------------------
sorted_queries = sorted(ap_results.items(), key=lambda x: x[1], reverse=True)


# ---------------------------------------------------------
# 6. Print the sorted queries and their AP scores
# ---------------------------------------------------------
print("====================================================")
print("Queries sorted by Average Precision (AP):")
for query_id, ap in sorted_queries:
    query_text = queries.loc[queries["query_id"] == query_id, "query_text"].values[0]
    print(f"  {query_id} ({query_text}): AP = {ap:.4f}")