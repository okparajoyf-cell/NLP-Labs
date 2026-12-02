# MIT8309 Lab 6 (Capstone): Applied NLP for a Low-Resourced Language
## Hausa SMS intent classification for farmers in Adamawa State

**Student:** Joy Faustina Okpara  |  **Course:** MIT8309 Natural Language Processing, MIVA Open University  |  **Lecturer:** Dr Ridwan Kolapo

## What this project does
Sorts Hausa SMS questions from farmers into three classes: **Market Price**, **Pest/Disease** and **Agronomy**. It uses cross-lingual transfer learning: a frozen **XLM-RoBERTa** model gives a vector for each SMS, and a regularised Logistic Regression is trained on top.

**About the data:** the lecturer's `farmers_sms.csv` was not available, so the notebook generates 634 Hausa SMS from 36 sentence patterns, plus 36 separate hand-written SMS for the final test. **The Hausa was written by me with an AI assistant, is not real farmer data, and may contain errors.** The notebook saves `hausa_sms_generated_for_review.csv` so a Hausa speaker can check it. If `farmers_sms.csv` is uploaded to Colab, the notebook uses it.

**Notebook:** `MIT8309_Lab6_Capstone_Hausa_SMS_Intent.ipynb` (open in Google Colab; a T4 GPU is best, about 3 minutes; about 10+ minutes on CPU).

## Pipeline
1. Generate and label the SMS data; map numeric labels to names.
2. Tokenise with the `xlm-roberta-base` tokeniser; study how hooked letters (ɗ ɓ ƙ ƴ) are split.
3. Extract the frozen `[CLS]` and mean-pooled embeddings (no gradients).
4. Split by sentence pattern (a random split leaks), tune `C`, and report precision, recall and a confusion matrix.
5. Compare with TF-IDF word and character baselines (5-fold grouped cross-validation) and a 36-SMS hand-written final test.
6. Discussion 1: diverse small data against narrow large data, and a crop-swap test.
7. Discussion 2: spelling robustness (no hooked letters, SMS style) with normalisation and augmentation.
8. Confidence threshold for sending unsure SMS to a person; final model and an `ipywidgets` SMS box.

## Results

### About the data (please read first)
- The lecturer's `farmers_sms.csv` was not available, so I **generated** 634 Hausa SMS from **36 sentence patterns** (12 per class: 212 Market Price, 211 Pest/Disease, 211 Agronomy; 13.6 words per SMS). Crops, animals, towns and greetings change in each SMS.
- **I wrote the Hausa myself with an AI assistant. It was not collected from real farmers, and it may contain errors.** Each pattern has an English meaning in the notebook, and the file `hausa_sms_generated_for_review.csv` lists every SMS for a Hausa speaker to check.
- I also wrote **36 separate SMS** (12 per class, in different wording) as the final test. **The same author wrote the patterns and these 36 SMS**, so they share many words. This makes the final test easier than real farmers' SMS would be.
- Every crop appears in all three classes, so the crop name alone does not give the class.

### Method
- Model: **XLM-RoBERTa base** (278,043,648 parameters, **all frozen**). Its tokeniser is a SentencePiece model for 100 languages including Hausa.
- Features: the `[CLS]` vector (768 numbers) for each SMS, with no gradients. Embedding 670 SMS took about 2 s on a GPU (93 s on CPU).
- Classifier: Logistic Regression with regularisation (`C` chosen by cross-validation on the training data only). It has just **2,307 trainable numbers** (768 × 3 + 3).
- I compared three other feature sets: TF-IDF on **words**, TF-IDF on **characters** (2 to 5 letters), and XLM-R **mean pooling**.

### Why I split by pattern
| Features | Macro-F1, random split | Macro-F1, split by pattern |
|---|---|---|
| TF-IDF words | 1.000 | 0.889 |
| TF-IDF characters | 1.000 | 0.978 |
| XLM-R [CLS] (the brief) | 0.994 | 0.920 |
| XLM-R mean pooling | 1.000 | 0.883 |

A random split gives about 1.00 for every model. That is **leakage**: the same sentence pattern is in both training and test. Holding out whole patterns is more honest. I use it for all later results.

### The brief's method on new patterns (160 test SMS from 9 unseen patterns)
XLM-R `[CLS]` + Logistic Regression, `C = 0.1`: **accuracy 0.950, macro-F1 0.920**.

| Class | Precision | Recall | F1 | Test SMS |
|---|---|---|---|---|
| Market Price | 0.692 | 1.000 | 0.818 | 18 |
| Pest/Disease | 1.000 | 0.889 | 0.941 | 72 |
| Agronomy | 1.000 | 1.000 | 1.000 | 70 |

Confusion matrix (rows = true, columns = predicted):

| | Market Price | Pest/Disease | Agronomy |
|---|---|---|---|
| **Market Price** | 18 | 0 | 0 |
| **Pest/Disease** | 8 | 64 | 0 |
| **Agronomy** | 0 | 0 | 70 |

All 8 errors are Pest/Disease SMS sent to Market Price. This single split was **lucky for this model**: over 5 folds the same model scored lower (below).

### Which features are best? (grouped 5-fold cross-validation, macro-F1)
| Features | Mean ± sd | Lowest fold | Highest fold |
|---|---|---|---|
| TF-IDF characters | **0.948 ± 0.054** | 0.875 | 1.000 |
| TF-IDF words | 0.867 ± 0.054 | 0.810 | 0.969 |
| XLM-R mean pooling | 0.843 ± 0.077 | 0.747 | 0.956 |
| XLM-R [CLS] (the brief) | 0.762 ± 0.085 | 0.670 | 0.878 |

The simple character model is the best on this data. XLM-R `[CLS]` is the weakest. Mean pooling is better than `[CLS]` by 0.08, which fits the idea that `[CLS]` is not a good sentence vector in a model that was not trained for it. The standard deviations are large (0.05 to 0.09), so small gaps are not reliable.

### The final test: 36 hand-written SMS
| Features | Accuracy | Macro-F1 | F1 Price | F1 Pest/Disease | F1 Agronomy |
|---|---|---|---|---|---|
| TF-IDF characters | **1.000** | **1.000** | 1.00 | 1.00 | 1.00 |
| TF-IDF words | 0.917 | 0.915 | 0.96 | 0.917 | 0.870 |
| XLM-R [CLS] (the brief) | 0.750 | 0.753 | 0.750 | 0.818 | 0.692 |
| XLM-R mean pooling | 0.722 | 0.721 | 0.800 | 0.696 | 0.667 |

XLM-R `[CLS]` confusion matrix on the 36 SMS (rows = true): Market Price 9 / 0 / 3, Pest/Disease 1 / 9 / 2, Agronomy 2 / 1 / 9. It made **9 errors**:
- Price sent to Agronomy: "Has the price of a bag of rice gone up?" (0.58), "At what price is groundnut bought in Mubi?" (0.86), "How much is one chicken sold for in Song?" (0.62).
- Pest/Disease sent to Agronomy: locusts entering the farm (0.69), a fungus on rice (0.61). Sent to Price: "My goat is shivering and cannot stand" (0.85).
- Agronomy sent to Price, because of the word *nawa* ("how much / how many"): "How much fertiliser…" (0.38) and "How many days does yam take to mature?" (0.78). Agronomy sent to Pest/Disease: "How can I rear chickens so they lay many eggs?" (0.57).

I put the *nawa* questions in on purpose, because the word is used for prices and for amounts. The character model got all of them right.

**Be careful with the 1.00.** I wrote the patterns and the 36 SMS, so they share key words (*farashi*, *taki*, *shuka*, *ƙwari*, *magani*). A character model is very good at catching such words. Real farmers' SMS would use other words and spellings, so I expect a lower score in real use. The result says that *on my data*, simple word and character features were enough, and the frozen XLM-R did not beat them.

### Discussion 1: data diversity against quantity
I trained on the same patterns two ways and tested on unseen patterns (3 seeds, macro-F1):

| Training data | SMS | TF-IDF words | XLM-R mean pooling |
|---|---|---|---|
| Diverse (every crop in every class) | 135 | 0.839 ± 0.098 | 0.866 ± 0.048 |
| Narrow (each crop in one class only) | 477 | 0.833 ± 0.022 | 0.932 ± 0.012 |

**My experiment did not show the expected harm.** The narrow, larger set did not hurt. XLM-R did better with more SMS (0.932 against 0.866), and TF-IDF words was the same (0.833 against 0.839). A **crop-swap test** also found no shortcut: when I changed only the crop name in a test SMS, the prediction stayed the same in **100%** of cases, for both XLM-R and TF-IDF.

Why? In my data, the class is decided by strong cue words (price words, disease words, "when/how" words), so the crop name carries little weight. The narrow set also has about 3.5 times more SMS, so the two sets differ in size as well as in diversity. I did not test equal sizes. So I **cannot confirm** the brief's warning with these data. The warning can still be true for real, messier data, where a few crop words may stand out. The safer design is still to make sure that every crop appears with every kind of question. The diverse small set also had a larger spread between seeds (0.098 for TF-IDF words), which shows that a small set is less stable.

### Discussion 2: regional spelling and SMS style
Many phone users type d, b, k, y for the Hausa letters ɗ, ɓ, ƙ, ƴ. The XLM-R tokeniser splits the hooked letters into **separate pieces** ("kuɗin" becomes ku + ɗ + in, but "kudin" becomes ku + din; "ƙwari" has 3 pieces, "kwari" has 2). It needed 1.77 pieces per word for proper spelling, 1.74 without hooks and 1.61 for SMS style. So the text is cut differently, and the vectors change.

I trained on proper spelling and tested on three versions of the same SMS (macro-F1 on the 160 held-out SMS):

| Features and strategy | Proper spelling | No hooked letters | SMS style (no hooks, lower case, typos) |
|---|---|---|---|
| XLM-R [CLS], A: nothing | 0.920 | 0.780 | **0.322** |
| XLM-R [CLS], B: normalise | 0.799 | 0.799 | 0.453 |
| XLM-R [CLS], C: augment | 0.909 | 0.818 | **0.841** |
| XLM-R mean, A: nothing | 0.883 | 0.803 | 0.647 |
| XLM-R mean, B: normalise | 0.863 | 0.863 | 0.636 |
| XLM-R mean, C: augment | 0.894 | 0.849 | **0.855** |
| TF-IDF characters, A: nothing | 0.978 | 0.978 | 0.894 |
| TF-IDF characters, B: normalise | 0.978 | 0.978 | 0.910 |
| TF-IDF characters, C: augment | 0.989 | 0.989 | **0.937** |

- **XLM-R is fragile.** The `[CLS]` model fell from 0.920 to 0.322 on SMS-style text. That is about the level of random guessing for three classes.
- **Normalising** (turn ɗ ɓ ƙ ƴ into d b k y, and lower-case, in training and in every new SMS) made the first two columns equal, but it **lost accuracy on proper spelling** (0.920 to 0.799) and did **not** fix typos and missing punctuation.
- **Augmenting** (adding no-hook and SMS-style copies of the training SMS) worked best for XLM-R: SMS-style F1 went from 0.322 to 0.841 (`[CLS]`) and from 0.647 to 0.855 (mean), while proper spelling stayed about the same.
- **Character n-grams** are the most robust without any fix (0.894 on SMS style), and augmentation brought them to 0.937.
- On the 36 hand-written SMS, the pattern was the same: XLM-R `[CLS]` went from 0.779 to 0.406 on SMS style, and augmentation raised it to 0.707.

I could not test **real Adamawa dialect words** (for example Fulfulde or Kanuri loanwords) because I have no real data. The same idea should apply: the model needs to see such spellings in training. For real use, I would collect SMS from the pilot, add them to the training data, and use augmentation.

### Confidence threshold and routing
The final model is the brief's XLM-R `[CLS]` model. On the 36 SMS (XLM-R `[CLS]` trained on the generated data), the mean confidence was **0.91 when right and 0.66 when wrong**, so confidence is a useful signal.

| Send to a person if confidence is below | SMS handled automatically | Accuracy of those | Sent to a person |
|---|---|---|---|
| none | 36 of 36 | 0.750 | 0 |
| 0.6 | 33 of 36 | 0.818 | 3 |
| 0.7 | 28 of 36 | 0.893 | 8 |
| 0.8 | 24 of 36 | 0.917 | 12 |

A threshold of 0.7 sends about one SMS in four to a person and raises the automatic accuracy from 0.75 to 0.89. The sample is small (36).

**Live demo (final model, trained on all 670 SMS, threshold 0.6):**
- "Nawa ne farashin buhun masara a Mubi yau?" → Market Price (0.995).
- "Yaushe ya kamata in shuka doya?" → Agronomy (1.00).
- "ina so in san yadda ake yin taki" → Agronomy (0.693).
- Three correct SMS went to a person because confidence was low: "Awakina suna tari kuma ba sa cin abinci" (0.519), "kudin doya a yola nawa ne" (written without hooks, 0.487) and "ganyen wake ya bushe kwari sun cinye" (0.539).
- **A mistake:** "Sannu, ina kwana?" (a greeting, "Hello, how are you?") was sent to **Market Price with confidence 0.833**. The model has only three classes, so it must pick one. A real service needs a fourth class, "Other/greeting", and a person to read unclear SMS.

### Conclusion
A frozen multilingual Transformer with a regularised Logistic Regression can sort Hausa SMS into the three classes with minimal training data: 0.95 accuracy on unseen sentence patterns and 0.75 on my 36 different SMS. So the brief's idea works, but only partly on my data. A **simple character TF-IDF model did better** (0.948 in cross-validation, 1.00 on the 36 SMS, though that test is easy), and the XLM-R model broke down on phone-style spelling (0.32) until I added augmentation (0.84). Mean pooling was better than `[CLS]`. A random split would have given 1.00 for every model, which would have hidden all of this. For a real pilot, I would fine-tune XLM-R (or use an African-language model), train on real SMS with their spelling variants, add an "Other" class, and use a confidence threshold so that unsure SMS go to an officer.

### Limitations
- The data is generated and written by me. It is not real, and the Hausa may have errors. The final test is written by the same author, so it is easy.
- Only three classes, no "Other" class, and no real Adamawa dialect words.
- One generator and one random seed for the main split (the diversity test used three seeds). The standard deviations in cross-validation are large.
- I used the frozen XLM-R as the brief asks. I did not fine-tune it, and I did not test other multilingual models.
- The diversity test compared sets of different sizes, so it cannot separate size from diversity.

## References
- Conneau, A., et al. (2020). Unsupervised cross-lingual representation learning at scale. *ACL 2020*.
- Devlin, J., et al. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL 2019*.
- Kudo, T., & Richardson, J. (2018). SentencePiece: A simple and language independent subword tokenizer. *EMNLP 2018 (Demos)*.
- Adelani, D. I., et al. (2021). MasakhaNER: Named entity recognition for African languages. *TACL*, 9, 1116–1131.
- Ogueji, K., Zhu, Y., & Lin, J. (2021). Small data? No problem! Exploring the viability of pretrained multilingual language models for low-resourced languages. *MRL 2021*.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
- Wolf, T., et al. (2020). Transformers: State-of-the-art natural language processing. *EMNLP 2020 (Demos)*.
