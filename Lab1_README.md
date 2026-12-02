# MIT8309 Lab 1: The NLP Ecosystem and Preprocessing Foundations

**Student:** Joy Faustina Okpara  |  **Course:** MIT8309 Natural Language Processing, MIVA Open University  |  **Lecturer:** Dr Ridwan Kolapo

## What this lab does
Takes the Rotten Tomatoes movie-review dataset from Hugging Face, cleans the text, and turns it into a TF-IDF matrix. Then it tests the two discussion points: what stop-word removal does to meaning, and what sparse matrices cost in memory.

**Notebook:** `MIT8309_Lab1_NLP_Preprocessing.ipynb` (open in Google Colab and use Runtime, then Run all).

## Pipeline
1. Load the data and inspect it (size, missing values, duplicates, class balance).
2. Measure the noise (punctuation, digits, contractions, HTML, URLs).
3. Clean: lowercase, strip HTML and URLs, expand n't, remove non-letters, tokenise, remove stop words, lemmatise.
4. Vectorise with TF-IDF into a sparse matrix.
5. Experiment on stop words (4 variants) and on memory.
6. Save the pipeline and outputs for Lab 2.

## Results

### Data
- Source: Hugging Face `rotten_tomatoes` (Cornell movie review data). 8,530 reviews (training split), 4,265 negative and 4,265 positive. The classes are perfectly balanced.
- No missing values and no duplicate reviews.
- Average review length: 21 words (shortest 1, longest 59).
- Noise found: HTML tags 0, URLs 0, uppercase letters 0. Punctuation in 8,485 reviews (99.5%), digits in 442 (5.2%), contractions with n't in 702 (8.2%), extra spaces in 9.

### Preprocessing
- Cleaning 8,530 reviews took 1.5 seconds.
- Words before cleaning: 179,069. After: 91,001 (49% removed).
- Example: "so we got ten little indians meets friday the 13th by way of clean and sober..." became "get ten little indian meet friday th way clean sober...".
- Lemmatisation worked: sustains → sustain, coincidences → coincidence, effects → effect, offering → offer.
- Weakness: removing digits left a stray "th" from "13th".

### TF-IDF
- Matrix shape: 8,530 x 12,832. Non-zero values: 89,305. Density: 0.082% (so 99.9% of the matrix is zero).
- The top words in both classes overlap a lot: film, movie, one, make, like, story, time. TF-IDF averages favour common words.
- Words that mark the classes apart: negative reviews: bad, much, character, get, feel. Positive reviews: performance, comedy, good, funny, work.

### Stop words experiment (discussion 1)
| Variant | Vocabulary | Accuracy | F1 |
|---|---|---|---|
| A. Minimal (no stop-word removal) | 14,639 | 0.7685 | 0.7650 |
| B. Brief pipeline (stop words removed) | 11,595 | 0.7614 | 0.7646 |
| C. Keep negations | 11,597 | 0.7673 | 0.7696 |
| D. Stemming | 10,327 | 0.7591 | 0.7650 |

- Removing stop words destroyed negation. "This film is not good" became "film good". "It was not bad at all, a joy to watch" became "bad joy watch". "No fun, no charm" became "fun charm". A reader would see the opposite meaning.
- Keeping the negation words (Variant C) gave back +0.59 points of accuracy over Variant B and gave the best F1 (0.7696).
- All four variants are within about 1 point of each other. The test set has 1,706 reviews, so a 1-point gap is about 17 reviews. This is small, so I treat the ranking as a hint and not as proof.
- Stemming (D) gave the smallest vocabulary but the lowest accuracy. Porter turned "was" into "wa" and "studies" into "studi". Lemmatising gave "be" and "study". The lemmatiser did not change "beautifully", because it only handles verbs and nouns here.

### Memory (discussion 2)
| Setting | Vocabulary | Sparse | Dense would need |
|---|---|---|---|
| All words | 12,832 | 1.1 MB | 876 MB |
| min_df=5 | 3,348 | 0.9 MB | 228 MB |
| max_features=5000 | 5,000 | 1.0 MB | 341 MB |
| max_features=500 | 500 | 0.5 MB | 34 MB |
| 1-2 word phrases | 84,054 | 2.1 MB | 5,736 MB |

- The sparse matrix keeps only the 89,305 non-zero values, so it needs 1.1 MB. A dense matrix needs 876 MB, which is about 800 times more.
- Projection for 1,000,000 documents with a 500,000-word vocabulary: dense 4,000 GB (impossible on a normal machine), sparse 1.2 GB (fits in memory), about 3,333 times smaller.
- Adding 2-word phrases makes the vocabulary 6.5 times bigger (84,054), but the sparse matrix only doubles in size. Sparse storage grows with the number of non-zero values, not with the vocabulary.
- `max_features` and `min_df` cut rare words. This saves memory but may drop rare words that carry useful meaning.

### Conclusion
The pipeline turned 8,530 raw reviews into a 8,530 x 12,832 TF-IDF matrix and saved it for Lab 2. Cleaning removed 49% of the words in 1.5 seconds. The stop-word experiment showed the risk: the standard stop-word list removes "not" and "no", which flips the meaning of a sentence. Keeping negation words was better than the standard pipeline (0.7673 vs 0.7614), but the gaps are small, so more tests would be needed to be sure. Sparse storage is what makes TF-IDF possible at scale: 1.1 MB instead of 876 MB here, and 1.2 GB instead of 4,000 GB for a large corpus.

### Limitations and further work
- Bag-of-words ignores word order. "Not good" and "good, not" look alike. Lab 3 uses models that read in order.
- The accuracy numbers come from one 80/20 split. Cross-validation would give a more stable result.
- English only. Hausa, Igbo and Yoruba need their own stop-word lists and care with diacritics (Lab 6).
- Sarcasm cannot be solved by cleaning alone.
- Digit removal leaves stray tokens such as "th".

## References
- Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.
- Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
- Pang, B., & Lee, L. (2005). Seeing stars: Exploiting class relationships for sentiment categorization. *ACL 2005*.
- Lhoest, Q., et al. (2021). Datasets: A community library for NLP. *EMNLP 2021 (Demos)*.
