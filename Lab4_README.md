# MIT8309 Lab 4: Fine-Tuning Transformer Models (t5-small for news summarisation)

**Student:** Joy Faustina Okpara  |  **Course:** MIT8309 Natural Language Processing, MIVA Open University  |  **Lecturer:** Dr Ridwan Kolapo

## What this lab does
Fine-tunes the pre-trained `t5-small` model with `Seq2SeqTrainer` to summarise BBC news articles (XSum dataset), and tests two risks: catastrophic forgetting and hallucination.

**Notebook:** `MIT8309_Lab4_Fine_Tuning_T5_Summarisation.ipynb` (open in Google Colab; use a T4 GPU and Runtime, then Run all; about 15 minutes. Without a GPU it switches to a smaller mode).

## Pipeline
1. Load a small slice of XSum (1,985 train, 198 validation, 199 test) and clean it.
2. Tokenise articles (with the `summarize:` prefix) and summaries (`text_target`).
3. Baselines: the untuned model and a "copy the first sentence" rule.
4. Fine-tune with `Seq2SeqTrainer` (learning rate 1e-4, 3 epochs).
5. Score with ROUGE on the test set, with a bootstrap check that the gain is real.
6. Summarise a new, unseen article.
7. Catastrophic forgetting: train a copy with a 100 times higher learning rate and test whether it can still translate.
8. Hallucination: count names and numbers in summaries that are not in the article.

## Results

### Data and setup
- Dataset: **XSum** (BBC news with a one-sentence human summary). I used a small slice: **1,985 train, 198 validation, 199 test** articles (after cleaning 18 of 2,400).
- Articles average 378 words. Human summaries average 21 words.
- Tokens: inputs were cut at 512 tokens. **39.1% of articles were longer than that**, so the model did not see their end. Only 0.4% of summaries were cut at 64 tokens.
- Model: **t5-small, 60,506,624 parameters** (all trained). Settings: learning rate 1e-4, 3 epochs, batch size 8, weight decay 0.01, fp32, on a T4 GPU.
- Training took **250 s** (about 4 minutes). Generating a summary takes about 0.1 s per article. The saved model is 244 MB.

### Training
| Epoch | Validation loss |
|---|---|
| 1 | 2.6048 |
| 2 | 2.5775 |
| 3 | 2.5736 |

The training loss fell from 3.656 to 2.724. The validation loss fell mostly in epoch 1 and then almost stopped (2.605 to 2.574). So 3 epochs on this small slice were enough, and more epochs would likely bring little.

### Test-set ROUGE (199 articles)
| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | Words per summary |
|---|---|---|---|---|
| Lead rule (first sentence) | 16.56 | 1.77 | 12.40 | 21.5 |
| t5-small, untuned | 20.12 | 2.91 | 13.41 | 35.9 |
| **t5-small, fine-tuned** | **26.57** | **6.74** | **19.98** | 17.4 |
| Human summary | n/a | n/a | n/a | 21.3 |

- Fine-tuning raised ROUGE-1 by **6.45 points** over the untuned model (95% interval 4.77 to 8.12) and by **10.00 points** over the Lead rule (8.21 to 11.88). Both intervals are above zero, so the gain is real and not noise on this test set.
- ROUGE-2 more than doubled (2.91 to 6.74). The model learned to write the short, one-sentence XSum style. The untuned model wrote long summaries (35.9 words) and often copied sentences. The tuned model writes 17.4 words, close to the human 21.3.
- The Lead rule is weak on XSum, because XSum summaries are written, not copied from the first sentence. This is why I chose XSum.
- The scores are modest in absolute terms because I used only about 2,000 training articles, a small model, and a 512-token limit.

### New, unseen article (my fictional Lagos ferry story)
- **Untuned:** "a new ferry route linking Ikorodu and Victoria Island will open to the public next month. the route will run from six in the morning until eight at night on weekdays. a second route to lekki is planned for later in the year." (three copied sentences, lower-case)
- **Fine-tuned:** "A new ferry service to Lekki is set to open to the public next month, according to a state official."

The fine-tuned summary is short and reads like a headline. But it is **wrong**: the Lekki route is planned for later in the year. The service that opens next month is Ikorodu to Victoria Island. This is a hallucination, made in good grammar, and a reader could not tell.

### Discussion 1: catastrophic forgetting
I trained a second copy with a learning rate 100 times higher (**1e-2**, 2 epochs, 800 articles). Its validation loss ended at **3.42**, against **2.57** for the gentle model.

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| Untuned | 20.12 | 2.91 | 13.41 |
| Gentle (lr 1e-4) | 26.57 | 6.74 | 19.98 |
| Aggressive (lr 1e-2) | 22.57 | 4.69 | 17.57 |

The aggressive model still beat the untuned one on ROUGE, but it was clearly worse than the gentle one. The damage shows better in the **translation probe**. t5-small can translate English to German and French. The brief task never asked for that.

- **Gentle model:** it still translated all 6 test sentences. Four were the same as the untuned model. Two changed a little, with wording that is still correct ("Wir treffen uns morgen Morgen an der Station" and "La maison est magnifique…").
- **Aggressive model:** it translated **0 of 6**. It ignored the translate instruction and wrote news-style English instead, for example "The house of a house has been reopened after a garden in a large garden in the south of England." It also repeated words and invented places. The model had forgotten the skill and, in this case, lost fluency.

So the forgetting did not show in ROUGE alone. Without the probe, I might have judged the aggressive model as "only a bit worse". One limit: the aggressive model also used fewer articles (800) and fewer epochs (2), so the comparison is not only about the learning rate.

**How to balance new skill and old knowledge:** use a small learning rate (1e-4 here), few epochs, and watch the validation loss. Stop when it stops improving. Other methods I did not test: freeze most layers or use LoRA, so fewer weights change; mix some of the old tasks into the training data; and re-test old skills (like my translation probe) after every training run.

### Discussion 2: hallucination
My simple check counts names and numbers in a summary that are not in the article.

| Source | Summaries flagged | Facts not in article |
|---|---|---|
| Human summary | 67.8% | 38.5% |
| Lead rule | 14.6% | 3.6% |
| Untuned t5-small | 10.6% | 2.9% |
| **Fine-tuned t5-small** | **15.6%** | **6.0%** |
| Aggressive (lr 1e-2) | 36.7% | 23.6% |

- The fine-tuned model flagged **more** than the untuned one (15.6% against 10.6%; 6.0% against 2.9% of facts). Fine-tuning gave better ROUGE, but it also made the model more willing to write new content. The untuned model mostly copied, which is safe but not a good summary.
- The **human** summaries have the highest rate (67.8%). This is a known feature of XSum: the BBC writers add background that is not in the article text. So the model **learns from training examples that summaries may include facts that are not in the article**. This is one cause of hallucination.
- The aggressive model was the worst (36.7%), because it lost its grip on the text.
- **Why a generative Transformer hallucinates:** it does not look facts up. It predicts the next most likely word from patterns it learned. When the pattern "news story, then a place and a date" is strong, it can fill in a likely name. Other causes here: the 512-token cut (39.1% of articles were cut, so the model did not see the end), a small model, and training targets that contain outside facts.
- **Impact on a news organisation:** a fluent but false summary can spread wrong facts, damage trust, and create legal risk. My own example shows it: it put the wrong route as the one opening next month.
- **What to do:** have an editor check every summary; automatically check that every name, number and place appears in the source; keep summaries more extractive for facts like dates and amounts; and use a larger model and the full article text.

**Limits of this check:** it only catches new names and numbers. It cannot catch a wrong claim built from words that are in the article (like my Lekki example, which the check would miss, because "Lekki" is in the article). So real hallucination is higher than the table shows.

### Cost and size
Fine-tuning t5-small took 4 minutes on one T4 GPU, with 60.5 million parameters (244 MB saved). Building a model like this from scratch would need far more data and compute. This is the point of transfer learning.

### Conclusion
I fine-tuned t5-small on 1,985 XSum articles. It beat both baselines clearly (ROUGE-1 26.57 against 20.12 untuned and 16.56 for the Lead rule), and the gain is outside the noise range. It learned the short XSum style. A gentle learning rate kept its old skills (translation). A learning rate 100 times higher destroyed them. But fine-tuning also raised the share of invented names and numbers (6.0% against 2.9%), and my new-article test contained a confident, wrong summary. For a newsroom, the tool is useful as a **draft writer**, not as a final summary. An editor must check it.

### Limitations and further work
- One run per model (one seed), a small test set (199 articles), and a 512-token limit.
- ROUGE counts word overlap, not truth or quality. A person should also rate the summaries.
- My hallucination check is a rough proxy and under-counts.
- The aggressive model differs from the gentle one in learning rate, epochs and data size.
- Further work: a larger model (t5-base), more training data, the full article with a longer input, and a fact-checking step.

## References
- Raffel, C., et al. (2020). Exploring the limits of transfer learning with a unified text-to-text Transformer. *Journal of Machine Learning Research*, 21(140), 1–67.
- Narayan, S., Cohen, S. B., & Lapata, M. (2018). Don't give me the details, just the summary! Topic-aware convolutional neural networks for extreme summarization. *EMNLP 2018*.
- Lin, C.-Y. (2004). ROUGE: A package for automatic evaluation of summaries. *ACL Workshop on Text Summarization Branches Out*.
- Maynez, J., et al. (2020). On faithfulness and factuality in abstractive summarization. *ACL 2020*.
- Kirkpatrick, J., et al. (2017). Overcoming catastrophic forgetting in neural networks. *PNAS*, 114(13), 3521–3526.
- Wolf, T., et al. (2020). Transformers: State-of-the-art natural language processing. *EMNLP 2020 (Demos)*.
