# MIT8309 Lab 3: Implementing Neural NLP Models (LSTM and Transformer)

**Student:** Joy Faustina Okpara  |  **Course:** MIT8309 Natural Language Processing, MIVA Open University  |  **Lecturer:** Dr Ridwan Kolapo

## What this lab does
Builds an LSTM from scratch with Keras and compares it with Naive Bayes and a pre-trained Transformer (DistilBERT).

**Note on the brief:** the scenario is about movie reviews, but the steps say to use `ade_corpus_v2` (medical sentences about adverse drug events). I did both:
- **Part A** follows the brief's steps on the medical data: tokenise, pad with `padding='pre'`, Embedding + LSTM, class weights, and the "Sequence Trap" Context Audit.
- **Part B** follows the brief's scenario on movie reviews, with tricky sentences such as sarcasm and negation.

**Notebook:** `MIT8309_Lab3_Neural_NLP_LSTM_Transformer.ipynb` (open in Google Colab and use Runtime, then Run all; a GPU is optional).

## Pipeline
1. Load and clean the ADE data (remove duplicates), split train / validation / test.
2. Tokenise, pad, build and train the LSTM with class weights and early stopping.
3. Evaluate with recall, precision, F1 and PR-AUC. Tune the threshold on validation data.
4. Compare with Logistic Regression and two ablations (no class weights, post-padding).
5. Context Audit with "Sequence Trap" phrases.
6. Part B: LSTM vs Naive Bayes vs Transformer on movie reviews and on tricky sentences.
7. Test the Transformer on the medical task, time RNN vs attention, compare size and speed.

## Results

### Part A: the LSTM on medical ADE sentences
- Data: 23,516 sentences. I removed 2,620 duplicates, which left **20,896 unique sentences**. 4,271 of them (20.4%) describe an adverse drug event ("related").
- Split: train 15,044, validation 1,672, test 4,180. All three have about 20.4% related sentences.
- Vocabulary: 15,457 distinct words. The top 10,000 cover 98.0% of word occurrences. `MAX_LEN` = 34 tokens (covers 95% of sentences; the longest has 140).
- Model: Embedding (640,000 parameters) + LSTM (33,024) + Dropout + Dense (65). Total **673,089 parameters (2.57 MB)**.
- Class weights: not related 0.63, related 2.45.
- Training: 43 s. It ran 4 epochs. The best validation loss was at epoch 2 (0.3998), and early stopping restored those weights. After epoch 2 the model started to over-fit (train accuracy kept rising to 0.95 while validation loss went up to 0.60).

**Test set (4,180 sentences), threshold 0.5**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| not related | 0.946 | 0.840 | 0.890 | 3,326 |
| related | 0.567 | 0.815 | 0.669 | 854 |

Accuracy 0.835, macro F1 0.779, ROC-AUC 0.909, PR-AUC 0.750. The model finds 81.5% of the real adverse events. About 43% of its flags are false alarms.

**Tuned threshold.** The best threshold on the validation set was 0.611. On the test set it gave accuracy 0.857, precision 0.622, recall 0.765, F1 0.686 (before: F1 0.669).

**Baseline and ablations (test set, threshold 0.5)**

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| LSTM (class weights, pre-padding) | 0.567 | 0.815 | 0.669 | 0.909 | 0.750 |
| TF-IDF + Logistic Regression | 0.613 | 0.781 | 0.687 | 0.913 | 0.743 |
| LSTM, no class weights | 0.690 | 0.710 | 0.700 | 0.907 | 0.750 |
| LSTM, padding='post' | 0.673 | 0.724 | 0.697 | 0.904 | 0.730 |

- **Class weights** raised recall from 0.710 to 0.815 and lowered precision from 0.690 to 0.567. PR-AUC stayed the same (0.750). So class weights did not make the model better at ranking sentences. They moved the balance towards finding more events at the cost of more false alarms. This is what the brief asks for ("prioritise the detection of rare events"), but it is a trade-off. Tuning the threshold has a similar effect.
- **Pre-padding** gave a PR-AUC of 0.750 against 0.730 for post-padding. This supports the brief's choice, but the gap is small and comes from one run each.
- **Logistic Regression** was almost as good as the LSTM (PR-AUC 0.743 against 0.750, and a slightly higher F1 at the default threshold). For this data the LSTM is not clearly better than a simple model.

**Context Audit** (10 "Sequence Trap" sentences that I wrote; 5 pairs)
- LSTM got **8/10** right. Logistic Regression got **9/10**.
- The LSTM separated most pairs in the right direction: "Severe nausea and vomiting were reported following cisplatin" 0.80 against "Cisplatin was given to relieve nausea and vomiting" 0.31; "Liver toxicity was observed" 0.99 against "effective… without toxicity" 0.46; "The drug caused hallucinations" 0.75 against "Hallucinations were controlled with the drug" 0.05.
- It failed on two: "The patient did **not** develop any skin rash after starting amoxicillin" (0.79, wrong) and "Amoxicillin was started **after** the patient developed a severe skin rash" (0.72, wrong). Logistic Regression failed only on the second one (0.60).
- The sample is 10 sentences, so 8 against 9 is not a real difference. The finding is that this LSTM does not reliably read negation and word order, even though it sees the whole sequence.

### Part B: movie reviews (Rotten Tomatoes)
| Model | Test accuracy | Size | Training / scoring |
|---|---|---|---|
| Naive Bayes (bag of words) | 0.806 | tiny | seconds |
| LSTM (ours) | 0.766 | 545,089 parameters, about 6 MB | trained in 12 s |
| DistilBERT (pre-trained) | 0.897 | 66,955,010 parameters, about 268 MB | 62 s to score 1,066 reviews on CPU |

- Our LSTM was **worse** than Naive Bayes (0.766 against 0.806). With only 8,530 training reviews, the LSTM has too little data to learn word order well.
- The Transformer's 0.897 is probably too high. It was fine-tuned on SST-2, which comes from the same Rotten Tomatoes collection, so it may have seen some test sentences.

**Tricky sentences** (11 sentences that I wrote; 9 clear-cut ones were scored)
- Naive Bayes 4/9, LSTM 4/9, Transformer **7/9**.
- Naive Bayes and the LSTM both failed on "Not a single dull moment" (0.28 and 0.06), "This film is not bad at all" (0.28 and 0.09), "I expected to hate it, but I was pleasantly surprised" (0.44 and 0.37) and "A masterpiece of boredom" (0.60 and 0.81).
- The Transformer got those right but failed on sarcasm ("Oh great, another two hours of my life…" 0.82 positive) and on "Never have I enjoyed a film less" (1.00 positive, a confident mistake). Its scores are nearly always close to 0 or 1, even when wrong.
- The brief's example, "I wouldn't say this movie is brilliant, but it's definitely not the worst": Naive Bayes 0.42, LSTM 0.56, Transformer 0.95.

**Does a general sentiment model fit the medical task?** On 1,000 test sentences, the Transformer (negative = related) got precision 0.225, recall 0.935, F1 **0.363** and PR-AUC 0.229, which is about the same as chance (20% of sentences are related). Our LSTM trained on the medical data got precision 0.527, recall 0.839, F1 **0.647** and PR-AUC 0.711.

### Discussion 1: why is sequential processing a bottleneck?
An LSTM must finish word 1 before it starts word 2, because each step needs the memory from the step before. These steps cannot run at the same time. Self-attention compares all pairs of words in one big matrix multiplication, so all positions can be computed in parallel on a GPU.

My timing test ran on a **CPU** (not a GPU), so it could not show this advantage. One forward and backward pass took:

| Sequence length | LSTM | Attention |
|---|---|---|
| 32 | 11.8 ms | 10.0 ms |
| 128 | 34.4 ms | 59.1 ms |
| 512 | 133.2 ms | 1,039.3 ms |

The LSTM time grew in a straight line (about 11 times for 16 times the length). The attention time grew much faster (about 100 times), because attention compares every word with every other word, so its cost grows with the square of the length. On a CPU, attention is slower for long inputs. The parallel advantage needs a GPU, which I could not use in this run. For short sentences (under about 128 tokens) the two are close.

### Discussion 2: when is a small custom LSTM more practical?
- **Size and cost:** our LSTM has 545,089 parameters (about 6 MB). DistilBERT has about 67 million (about 268 MB), roughly 120 times more. The LSTM was trained from scratch in 12 s. The Transformer needed 62 s just to score 1,066 reviews on CPU.
- **Fit to the task:** on the medical task the general Transformer reached F1 0.363, and the small LSTM trained on the right data reached 0.647. A pre-trained model is only useful if its training matches the task.
- **Deployment:** a small model fits on a phone or a cheap server, works offline, and needs no GPU. That matters where data cannot leave the building (medical records) or where internet or money is limited.
- **But a custom LSTM is not automatically better:** on movie reviews, with only 8,530 training sentences, our LSTM (0.766) lost to plain Naive Bayes (0.806). On the medical task, Logistic Regression matched it. A small LSTM makes sense when there is enough in-domain data and a simple model is not enough.

### Conclusion
I built an LSTM from scratch on 20,896 medical sentences. It found 81.5% of adverse drug events, with 56.7% precision. Class weights helped it find more events but did not make it a better ranker, and a simple Logistic Regression model matched it. On movie reviews the pre-trained Transformer was the best (7/9 on tricky sentences and 0.897 accuracy, though that number is probably too high). The small LSTM did not beat Naive Bayes there. The Transformer is big and overconfident, and it failed on the medical task. Which model is best depends on the data, the task and the cost, so I would always test a simple baseline first.

### Limitations and further work
- The Context Audit and tricky sentences are small and hand-made, with my own labels.
- Each model was trained once (one seed), so small differences (for example pre- against post-padding) may be noise.
- The Transformer's movie accuracy is probably inflated by overlap with its training data.
- The timing test ran on a CPU. Repeat it on a GPU.
- Next (Lab 4): fine-tune a Transformer on our own data.

## References
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
- Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS 2017*.
- Sanh, V., et al. (2019). DistilBERT, a distilled version of BERT. *arXiv:1910.01108*.
- Socher, R., et al. (2013). Recursive deep models for semantic compositionality over a sentiment treebank. *EMNLP 2013*.
- Gurulingappa, H., et al. (2012). Development of a benchmark corpus to support the automatic extraction of drug-related adverse effects from medical case reports. *Journal of Biomedical Informatics*, 45(5), 885–892.
- Pang, B., & Lee, L. (2005). Seeing stars: Exploiting class relationships for sentiment categorization. *ACL 2005*.
- Lhoest, Q., et al. (2021). Datasets: A community library for NLP. *EMNLP 2021 (Demos)*.
