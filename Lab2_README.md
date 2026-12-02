# MIT8309 Lab 2: Sentiment Analysis with Machine Learning

**Student:** Joy Faustina Okpara  |  **Course:** MIT8309 Natural Language Processing, MIVA Open University  |  **Lecturer:** Dr Ridwan Kolapo

## What this lab does
Trains a Multinomial Naive Bayes model on TF-IDF features to label movie reviews as positive or negative. It follows the 8 steps in the brief, then adds checks and experiments for the two discussion points.

**Notebook:** `MIT8309_Lab2_Sentiment_Naive_Bayes.ipynb` (open in Google Colab and use Runtime, then Run all).

## Pipeline
1. Load Rotten Tomatoes and clean it with the Lab 1 pipeline.
2. Build TF-IDF, split 80/20, train Naive Bayes, report, confusion matrix (the brief).
3. Leakage check (TF-IDF on all data vs. on training data only).
4. Baselines and 5-fold cross-validation (majority guess, Naive Bayes, Logistic Regression, Linear SVM).
5. Discussion 1: error rates per class, prior, word counts, strongest words.
6. Discussion 2: negation tests with three setups and probe sentences.
7. Tune on training data, then test once on the official test part.
8. Error analysis, saved model, and a function to score any review.

## Results

### The brief's model (Steps 1–8)
- Data: Rotten Tomatoes train part, 8,530 reviews, split 80/20: 6,824 for training and 1,706 for testing. Both parts have the same positive/negative mix.
- Accuracy: 76.1% (0.7614) on 1,706 unseen reviews.
- Negative class: precision 0.768, recall 0.749, F1 0.758. Positive class: precision 0.755, recall 0.774, F1 0.764.
- Confusion matrix: true negatives 639, false positives 214, false negatives 193, true positives 660.

### Checks
- Leakage check: the brief's method and the pipeline both scored 0.7614. For Naive Bayes the leak has no visible effect here. The pipeline is still the correct method.
- Baselines (5-fold CV accuracy): majority guess 0.5000, Naive Bayes 0.7634 (std 0.0087), Logistic Regression 0.7496 (std 0.0108), Linear SVM 0.7419 (std 0.0083).
- Naive Bayes was the best of the four. The reviews are short (about 21 words) and the data is small. On this kind of data, Naive Bayes is known to be hard to beat (Wang & Manning, 2012).

### Discussion 1: does the model struggle more with one class?
- Brief model: 25.1% of negative reviews were called positive (false-positive rate). 22.6% of positive reviews were called negative (false-negative rate).
- The gap is 2.5 points. With about 853 reviews per class, the normal noise is about 2 points, so this gap is not clear evidence of bias.
- The prior is 0.5 / 0.5, so the model does not start out favouring a class.
- The two classes use words in the same way: average clean words per review is 10.57 (negative) and 10.77 (positive). Unique words are 9,073 (negative) and 8,944 (positive).
- The final model on the official test part is also balanced: false-positive rate 20.5% (109 of 533), false-negative rate 21.4% (114 of 533).
- Answer: no. The model errs in both directions about equally, and the training data is balanced in size and in word use. The model does not show a bias towards one class.
- One weakness in the words: the strongest words include some that are not about sentiment ("tv", "portrait", "culture"). They appeared by chance in one class, and Naive Bayes trusts them too much. Strong sentiment words are also there: bore, unfunny, dull, mediocre, lame (negative); wonderful, refreshing, powerful, beautiful, lively (positive).

### Discussion 2: the naive assumption
| Setup | CV accuracy |
|---|---|
| 1. Brief (negations lost) | 0.7634 |
| 2. Keep negations | 0.7653 |
| 3. Keep negations + word pairs | 0.7725 |

| Sentence | 1. Brief | 2. Keep negations | 3. + word pairs |
|---|---|---|---|
| This film is good. | 0.57 | 0.57 | 0.63 |
| This film is not good. | 0.57 | 0.51 | 0.31 |
| It was not bad at all, a joy to watch. | 0.32 | 0.30 | 0.41 |
| I never loved it. | 0.56 | 0.56 | 0.56 |
| No fun, no charm. | 0.72 | 0.51 | 0.45 |

(Numbers are the chance of "positive".)
- In the brief's setup the model gives "This film is good" and "This film is not good" the same score (0.57). Stop-word removal deleted "not", and the model cannot see it.
- Keeping negations helped a little. Adding word pairs helped more: "not good" fell from 0.57 to 0.31, and "No fun, no charm" went from a wrong 0.72 to 0.45.
- The CV gain from setup 1 to setup 3 is 0.9 points, about the size of one standard deviation. The gain is small but it points the right way.
- The problem is not solved. "Not bad at all, a joy to watch" is still scored below 0.5. "I never loved it" stays at 0.56 in every setup.
- Answer: the independence assumption limits the model on negation, contrast and sarcasm. Word pairs help only for pairs seen in training.

### Final model
- Best settings from the search (training data only): alpha 1.0, min_df 1, word pairs (1, 2). CV accuracy 0.7725.
- Validation 0.7711. Official test 0.7908. The brief's setup on the same test part: 0.7795. The final model is about 1.1 points better (about 12 reviews).
- Test report: negative precision 0.788, recall 0.795, F1 0.792. Positive precision 0.794, recall 0.786, F1 0.790. Confusion matrix: 424 / 109 / 114 / 419.
- Most confident mistakes:
  - Negative reviews called positive: "a very familiar tale, one that's been told by countless filmmakers…" (0.82). "definitely a crowd-pleaser, but then, so was the roman colosseum." (0.79). "never again, while nothing special, is pleasant, diverting and modest" (0.74). These use polite or positive words, or sarcasm.
  - Positive reviews called negative: "devotees of star trek ii: the wrath of khan will feel a nagging sense of deja vu" (0.28). "goldmember is funny enough to justify the embarrassment of bringing a barf bag…" (0.28). These use negative words as jokes or as part of praise.
- Demo: "An absolute joy from start to finish" was called negative (0.491, wrong, close to 50/50). "Dull, slow and a complete waste of time" negative (0.115, correct). "It was not bad at all" negative (0.25, wrong). "I wanted to love it, but I did not" negative (0.492, correct, close to 50/50).

### Conclusion
A Multinomial Naive Bayes model on TF-IDF features reached 76.1% accuracy on unseen reviews, and it beat Logistic Regression and Linear SVM in cross-validation. It makes mistakes in both directions about equally, so it shows no clear bias to one class. The experiments show the cost of the naive assumption: with stop words removed, "good" and "not good" scored the same. Keeping negations and adding word pairs lifted CV accuracy from 76.3% to 77.3% and test accuracy to 79.1%. Sarcasm, contrast and praise-with-complaint remain hard for any bag-of-words model.

### Limitations and further work
- Bag-of-words ignores word order and context. Lab 3 uses a neural network that reads in order.
- The gains from word pairs and tuning are small, about one standard deviation, so more data or repeated tests would be needed to be sure.
- The probe sentences are my own and few in number. They show the pattern, but they are not a test set.
- The reviews are short single sentences from one domain (movies).

## References
- McCallum, A., & Nigam, K. (1998). A comparison of event models for Naive Bayes text classification. *AAAI-98 Workshop on Learning for Text Categorization*.
- Wang, S., & Manning, C. D. (2012). Baselines and bigrams: Simple, good sentiment and topic classification. *ACL 2012*.
- Pang, B., & Lee, L. (2005). Seeing stars: Exploiting class relationships for sentiment categorization. *ACL 2005*.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
- Lhoest, Q., et al. (2021). Datasets: A community library for NLP. *EMNLP 2021 (Demos)*.
