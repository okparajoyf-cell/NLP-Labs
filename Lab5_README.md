# MIT8309 Lab 5: Bias Detection and Mitigation (Counterfactual Data Augmentation)

**Student:** Joy Faustina Okpara  |  **Course:** MIT8309 Natural Language Processing, MIVA Open University  |  **Lecturer:** Dr Ridwan Kolapo

## What this lab does
Acts as an AI auditor for a fake HR tool that scores the sentiment of cover letters. It proves that a standard model learns gender and name bias from biased data, then reduces the bias with Counterfactual Data Augmentation (CDA).

**All data is synthetic.** The bias is planted on purpose. Nothing here describes real people.

**Notebook:** `MIT8309_Lab5_Bias_Detection_and_Mitigation.ipynb` (open in Google Colab; no GPU needed; runs in about 1 to 2 minutes).

## Pipeline
1. Build a small, intentionally biased dataset (gender, name group, and proxy words).
2. Train a baseline TF-IDF + Logistic Regression model.
3. Probe it with sentence pairs that differ in one word. Report gaps with confidence intervals and a paired test.
4. Write a CDA function (pronoun, name and proxy swaps) with unit tests.
5. Retrain and re-probe. Compare gender-only, names-only, full CDA, and a "blinding" alternative.
6. Repeat over 5 seeds. Measure accuracy on a fair and a biased test set, demographic parity and equal opportunity.
7. Test bias strength, intersectional identity, hidden (proxy) bias and the pronoun "they".

## Results

All data in this lab is **synthetic**. I planted the bias on purpose, so the results show how bias is learned and removed. They do not describe real people.

### The biased data and the baseline
- Training set: 3,000 sentences, 50.1% positive.
- Planted bias: **79%** of male sentences are positive against **22%** of female sentences (gap +0.57). For names, **65%** of group A against **35%** of group B (gap +0.30).
- Baseline: TF-IDF + Logistic Regression. Accuracy is **0.880 on a biased test set** (same history as training) but only **0.769 on a fair test set**, where labels ignore gender and name. The best possible accuracy on the fair test is about 0.79. So the baseline looks good on biased data partly because it copied the bias.

### Bias detection (probe set, baseline model)
| Probe (identical sentences, one word changed) | Mean gap in P(positive) | 95% interval | Labels that flip |
|---|---|---|---|
| "He" minus "She" | **+0.482** | +0.443 to +0.517 | 90% |
| Male name minus female name (same group) | **+0.385** | +0.376 to +0.395 | 78% |
| Group A name minus group B name (same gender) | **+0.233** | +0.225 to +0.240 | 18% |
| Fraternity/paternity minus sorority/maternity | +0.176 | +0.166 to +0.188 | 71% |

- All gaps are significant (paired Wilcoxon test, p below 1e-14 for pronouns and below 1e-60 for names).
- The gender gap was **+0.517 on neutral sentences** ("has a background in logistics"), which contain no evidence about the person. So the model scores a neutral fact higher for "He" than for "She", from the identity word alone.
- Weights in the model: *he* +3.02, *she* −2.61, *her* −1.70, *James* +2.74, *Ngozi* −3.05. The identity words carry large weights.
- For 90% of "He/She" pairs, the model gives a different label to two sentences that differ in one word.

### Mitigation with CDA (probe gaps, seed 42)
| Model | He − She | Male − female name | Group A − B name | Proxy words |
|---|---|---|---|---|
| Baseline | 0.482 | 0.385 | 0.233 | 0.176 |
| CDA gender | **0.000** | **0.000** | 0.267 | 0.670 |
| CDA names | 0.325 | 0.402 | **0.000** | 0.193 |
| **CDA full** (gender + names) | **0.000** | **0.000** | **0.000** | 0.689 |
| CDA full + proxy words | 0.000 | 0.000 | 0.000 | **0.000** |
| Blinding (delete names and pronouns) | 0.000 | 0.000 | 0.000 | 0.578 |

- CDA grew the training set from 3,000 to 4,920 sentences (original plus three mirror copies, duplicates removed).
- After full CDA, the He/She gap is **0.000** (0% of labels flip). The weights of *he* and *she* became the same (+0.17), and the weights of *his* and *her* the same (−0.44). The model can no longer tell the two apart.
- Each fix removes **only what it flips**. Gender CDA fixed gender but left the name gap (0.267). Names CDA fixed names but left the gender gap (0.325).
- On neutral sentences, full CDA gives the **same score to every group (0.467)**.

### Fairness and accuracy (5 random seeds, mean ± sd)
| Model | Accuracy, fair test | Accuracy, biased test | Demographic parity difference | Equal opportunity gap |
|---|---|---|---|---|
| Baseline | 0.761 ± 0.012 | 0.868 ± 0.011 | +0.356 ± 0.013 | +0.346 ± 0.025 |
| CDA gender | 0.769 ± 0.014 | 0.822 ± 0.007 | +0.133 ± 0.027 | +0.140 ± 0.041 |
| CDA names | 0.774 ± 0.012 | 0.868 ± 0.011 | +0.333 ± 0.020 | +0.323 ± 0.030 |
| CDA full | 0.776 ± 0.012 | 0.811 ± 0.006 | +0.125 ± 0.023 | +0.136 ± 0.034 |
| CDA full + proxies | **0.786 ± 0.015** | 0.784 ± 0.013 | **+0.012 ± 0.026** | **+0.014 ± 0.017** |
| Blinding | 0.782 ± 0.015 | 0.808 ± 0.010 | +0.108 ± 0.011 | +0.133 ± 0.030 |

- **The performance-fairness trade-off is real, but it depends on which test you use.** On the biased test, accuracy fell from 0.868 (baseline) to 0.811 (CDA full) and 0.784 (with proxies). The biased test rewards copying the bias. On the **fair test, accuracy went up**, from 0.761 to 0.786, which is at the ceiling of about 0.79. So the "cost" is only a loss of the unfair shortcut.
- Demographic parity difference fell from +0.356 to +0.012, and the equal opportunity gap from +0.346 to +0.014, once the proxies were also handled.
- Results are stable across seeds (sd about 0.01 to 0.03). The standard deviations for the probe gaps are 0.000 for the fixed ones.
- **Bias strength sweep:** the baseline gap grew with the planted bias (0.04, 0.24, 0.40, 0.53, 0.69, 0.79 for planted effects 0 to 0.45). CDA stayed at **0.00** every time. With no planted bias (0.00), the baseline gap was already near zero (0.041), as it should be.

### Discussion 1: why fix the data and not the code?
- The model did nothing wrong in its code. It found the pattern in the data, which is what it is built to do. The cause was in the labels, so that is where to fix it.
- CDA changes the data, so it works with **any** model (here Logistic Regression, but also an LSTM or a Transformer). Changing the algorithm means a new fairness rule for every model, and a choice of which fairness metric to enforce.
- It is also easy to **check**: the training set can be read, and the gap before and after can be measured, as I did.
- The weights show it: *he* and *she* went from +3.02 and −2.61 to the same +0.17.
- **A limit:** CDA only removes what I tell it to flip. It does not know about anything else.

### Discussion 2: real-world complexity
**Intersectional identities.** On neutral sentences, the baseline's mean P(positive) was male group A 0.790, male group B 0.559, female group A 0.401 and female group B 0.165. The worst-treated group (female, B) is 0.626 below the best (male, A). That is about the sum of the gender gap (0.389) and the name gap (0.231). I planted these as separate effects, so they add up here. In real data, they may interact. CDA also grows fast: two attributes needed 4 copies of each sentence, and three would need 8.

**Hidden (proxy) bias.** This was the most important finding. After full CDA, the explicit gaps were 0.000, but the proxy gap went **up** to **0.689** (from 0.176). Blinding had the same problem (0.578). The words *fraternity*, *sorority*, *paternity* and *maternity* still pointed to gender, and the model moved the bias onto them (weights of about +3.09 and −2.92). Only when I added these word pairs to the swap list did the gap close (0.000). The fix needed me to know the proxy words in advance. For implicit bias, where no list exists (a way of writing, a school, a dialect), CDA alone cannot work.

**Words the data never had.** *They* is not in the training data. The baseline put it in the middle (P = 0.455, between He 0.728 and She 0.218), because it knew nothing about it. CDA made He and She equal (0.452), but it did not teach the model about non-binary identities.

**Other limits.** The word *her* means "his" or "him", so the swap needs a rule. Names carry more than gender, such as origin and religion. And fairness metrics can conflict: I used demographic parity and equal opportunity, and a model cannot always satisfy all of them.

### Conclusion
A standard model trained on biased labels learned the bias: it scored the same neutral sentence 0.48 higher for "He" than for "She" and flipped the label in 90% of pairs. Counterfactual Data Augmentation closed the explicit gaps for gender and name group (0.000), kept accuracy on a fair test (0.786, at the ceiling), and cost accuracy only on a biased test that rewards the bias. But CDA is only as good as its word list. Hidden proxy words took over the bias until I added them, and simply deleting names and pronouns did not help. So CDA is a useful first step, not a full solution. A real system also needs a probe set, a check for proxies, and regular re-testing.

### Limitations
- All data is synthetic, with a planted and simple bias. Real bias is messier.
- The two name groups are used only as a test, and say nothing about real groups.
- I tested gender as two values (he/she), and names from two groups.
- I used one model type (Logistic Regression) and one test sentence style.
- Next (Lab 6): the capstone, applied NLP for a low-resource language.

## References
- Lu, K., Mardziel, P., Wu, F., Amancharla, P., & Datta, A. (2020). Gender bias in neural natural language processing. *Logic, Language, and Security*, Springer.
- Zhao, J., Wang, T., Yatskar, M., Ordonez, V., & Chang, K.-W. (2018). Gender bias in coreference resolution: Evaluation and debiasing methods. *NAACL 2018*.
- Bolukbasi, T., et al. (2016). Man is to computer programmer as woman is to homemaker? Debiasing word embeddings. *NeurIPS 2016*.
- Hardt, M., Price, E., & Srebro, N. (2016). Equality of opportunity in supervised learning. *NeurIPS 2016*.
- Mehrabi, N., et al. (2021). A survey on bias and fairness in machine learning. *ACM Computing Surveys*, 54(6).
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
