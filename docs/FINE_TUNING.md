# Fine-tuning manual

AtOCR is meant to be changed. This repository holds the model and the tools to train it: supervised fine-tuning, preference training, reinforcement learning, distillation, and an evaluation that tells you whether it helped. Everything runs on one GPU.

[Which method](#1-which-method-do-you-need) · [Steps](#2-the-recommended-path) · [Training data rules](#3-training-data-rules) · [Test data rules](#4-test-data-rules) · [SFT](#5-supervised-fine-tuning-sft) · [Evaluation](#6-evaluation) · [Averaging](#7-averaging) · [DPO](#8-preference-training-dpo) · [GRPO](#9-reinforcement-learning-grpo) · [Distillation](#10-distillation) · [Problems](#11-when-something-goes-wrong) · [Memory and time](#12-memory-and-time)

## 1. Which method do you need?

| What you see | Use | Command |
|---|---|---|
| The model makes mistakes that are typical of your documents | **SFT** on labelled pages | `atocr.finetune` |
| It is better on your pages but worse elsewhere, or loops more | **Averaging** with the starting model | `atocr.blend` |
| It repeats lines until it hits the limit | **DPO** on its own failures | `atocr.pairs`, `atocr.dpo` |
| You can score an answer with a rule, and more labels no longer help | **GRPO** with that score as the reward | `atocr.grpo` |
| A larger model reads your documents better | **Distillation** from it | `atocr.distill` |

Start with SFT. The other methods repair or refine what SFT leaves behind.

How we used them for AtOCR itself: distillation, then SFT, then three rounds of DPO, then averaging. GRPO was used for three of the teacher models, not for AtOCR directly. The code here is a compact, cleaned-up version of ours with the same losses. Details are in the [technical report](TECHNICAL_REPORT.md#4-model-and-training).

## 2. The recommended path

```bash
pip install -e ".[vllm,train]"
hf download atdev-company/AtOCR --local-dir atocr-model
```

1. **Look first.** Run AtOCR on 50 to 100 of your pages and note what goes wrong. If it is already right, you do not need to train.
2. **Make the test set** and put it away ([rules](#4-test-data-rules)).
3. **Make the training set** ([rules](#3-training-data-rules)) and check it.
   ```bash
   python -m atocr.check train.jsonl --test test.jsonl
   ```
4. **Measure the starting model.**
   ```bash
   python -m atocr.evaluate --model atocr-model --data test.jsonl --out before.json
   ```
5. **Train.**
   ```bash
   python -m atocr.finetune --model atocr-model --data train.jsonl --out runs/my_domain
   ```
6. **Measure again** and compare on the same pages.
   ```bash
   python -m atocr.evaluate --model runs/my_domain --data test.jsonl --out after.json --compare before.json
   ```
7. **Decide.** Keep the new model if the scores you care about rise, the interval is above zero, and pages do not loop more often. If it loops more, [average](#7-averaging) or run [DPO](#8-preference-training-dpo).
8. **Read the worst pages.** The evaluation lists them. They tell you what to label next.

## 3. Training data rules

One page per line. Image paths are relative to the file.

```json
{"image": "pages/0001.png", "md": "# Title\n\nText ..."}
```

**What goes in**

| Rule | Why |
|---|---|
| **Write the label exactly as AtOCR would.** See the [output format](../README.md#output-format) | Another style teaches a new format instead of better reading |
| **Label everything that is printed**, also units, notes, headers and page numbers | What a label leaves out, the model learns to leave out. Our generated charts drew a unit line that was missing from the labels, and the model then wrote only about one unit line in ten |
| **Give every chart its data table** | In one of our runs, more than half of about 70 charts in the labels had text but no table. The model stopped writing chart tables |
| **Do not drop hard tables. Fix their labels** | Replacing readings with missing tables by complete ones cut the loss on English tables in our tests from 9.7 to 1.4 points |
| **Transcribe, do not correct.** Keep typos, do not translate or summarise | The model should read, not edit |
| **No repeated filler** | Repeated lines in labels teach looping |
| **Use the images you will have later**: same scanner, resolution and photo quality | Clean PDF renderings do not teach phone photos |
| **Add ordinary pages, about a third of the data** | They keep the rest of the model in place. In our run, 44% of the data was earlier training data |

You do not have our earlier training data. For ordinary pages, take documents of other kinds, read them with the starting model, and keep only answers that stopped normally and look right when you check a sample.

**How many pages**

| Pages | What to expect |
|---|---|
| 300 | Too few in our test: one pass over 300 Korean pages gave no measurable gain |
| 13,667 samples | Korean tables +9.9 points, general benchmarks within about one point |

We did not measure the sizes in between. A sensible first try is one to a few thousand pages of the failing kind. Add more while the test score still rises.

**Where labels come from**

- **Documents with a digital source** (HTML, Word, your own templates) are best: you can generate the page and its label together.
- **Larger models** can write drafts. Check them against the text layer of the PDF where there is one, and read a sample yourself. Check the terms of the model provider too: some do not allow training on their answers.
- **Corrected AtOCR answers** are the fastest way to a label in the right format.

Only train on documents you are allowed to use. A model can repeat what it has seen, so remove personal data that must not come out again.

**What the check finds**

```bash
python -m atocr.check train.jsonl --test test.jsonl
```

Errors: tags that are not closed, tables whose rows do not line up, repeated text, unknown figure types, Markdown tables, missing images, pages that are also in the test set. Warnings: charts without data, checkbox symbols, code fences, image links, very long labels, duplicates. It cannot see whether a label is true. For that, look at 20 random pages next to their labels.

## 4. Test data rules

1. **Make it first and never train on it.** Not for one epoch, not "only the hard pages".
2. **Split by document, not by page.** Pages of one report share tables and phrases. If page 3 is in training and page 4 in the test, the score is too good. The same goes for forms of one template: hold out whole templates if you want to know how new ones will do.
3. **At least 100 pages, better 300.** With 60 pages in our trial, the 95% interval was about ±4 points, too wide to see a small gain.
4. **Take pages as they come,** not only hard or only clean ones. Keep the shares of tables, forms and scans close to real use.
5. **Labels must be better than the model.** Check every test page by hand. A label drafted by one model favours that model.
6. **Keep a second set of general pages,** 100 or so, from other domains. It shows what you lost.
7. **Use a separate development set for choices** such as the learning rate or the number of epochs. If you pick the best of ten runs on the test set, its score is no longer honest.
8. **Read each page once,** without retries, as in real use.
9. **Leave public benchmarks out of training.** Otherwise their scores mean nothing.

## 5. Supervised fine-tuning (SFT)

```bash
python -m atocr.finetune --model atocr-model --data train.jsonl general.jsonl --out runs/my_domain
```

| Setting | Default | Advice |
|---|---|---|
| `--lr` | 1e-6, LoRA 1e-4 | Raise it only if the loss hardly moves. High rates forget quickly |
| `--epochs` | 1 | More data beats more epochs. More epochs on few pages teach the pages by heart |
| `--batch` | 32 | Pages per step. Memory does not depend on it |
| `--lora 64` | off | Needs half the memory. We tested that it runs, not that it matches full training |
| `--max-len` | 12288 | Longer pages are skipped and counted at the end |

The vision encoder is frozen. The result is a complete model folder for `atocr`, vLLM and Transformers. To give a page kind more weight, put its file in `--data` twice.

## 6. Evaluation

```bash
python -m atocr.evaluate --model runs/my_domain --data test.jsonl --out after.json --compare before.json
```

```text
text    89.60  (57 pages)  change -0.88, 95% interval -4.55 to +2.87
table   82.45  (38 pages)  change -1.30, 95% interval -5.60 to +1.32
looped 1 of 60 pages, before 0
Look at these first: ...
```

This is the real output of our 300-page trial: no clear change, so not a model to keep.

| Line | Meaning |
|---|---|
| `text` | 100 minus the edit distance in percent. Tags, tables, page headers and descriptions are left out |
| `table` | F1 over pairs of neighbouring cells, so a right value in the wrong place counts as wrong |
| `change`, `interval` | Mean difference on the same pages. If the interval includes zero, the change may be chance |
| `looped` | Pages that repeat themselves or hit the limit. **This number must not rise** |

The result file holds every answer with its scores. Text order counts, so a page read in another order scores low even if every word is right. The scores are ours and simpler than those of public benchmarks. Do not compare the two.

## 7. Averaging

```bash
python -m atocr.blend atocr-model runs/my_domain runs/my_blend --share 0.5
```

The average of the starting model and the trained one. It takes a minute and no training. In one of our runs SFT raised looping pages from 1 to 14 of 960, and the 50:50 average was back at 1 while it kept about half of the gain on Korean tables. Try it before anything more complicated.

## 8. Preference training (DPO)

Shows the model pairs of a good answer and its own bad one. We use it to remove loops.

```bash
python -m atocr.pairs --model runs/my_domain --data train.jsonl --out pairs.jsonl
python -m atocr.dpo --model runs/my_domain --pairs pairs.jsonl --out runs/my_domain_dpo
```

`atocr.pairs` reads the training pages and keeps the failures. For a loop, only the repetition is penalised, not the good text before it. `--below 60` also pairs pages with a low score. Anchors, pages that went well, are added so that the rest of the model stays where it is.

| Setting | Default | Note |
|---|---|---|
| Pairs | | A few hundred are enough. Our rounds had 398, 888 and 424 rows |
| `--epochs` | 2 | |
| `--beta` | 0.1 | Strength of the preference |
| `--alpha` | 1.0 | Weight of the ordinary loss on the good answer. Do not set it to 0: the model drifts |

- Mine pairs from training pages, never from test pages.
- Check the good answers. Our second round had anchors whose charts lacked tables, and the model began to leave tables out.
- Loops left? Run both commands again with the new model. We needed three rounds.

## 9. Reinforcement learning (GRPO)

The model writes several answers per page. Better ones are made more likely, worse ones less likely.

```bash
python -m atocr.grpo --model runs/my_domain --data train.jsonl --out runs/my_domain_rl --rounds 30
```

The built-in reward is the text and table score against the label, 0 for loops and cut answers, and less for answers that leave text out. Your own rule goes into a file:

```python
# my_rewards.py
import re

def invoice_total(answer, label):
    want = re.search(r"Total\D*([\d,.]+)", label)
    return float(bool(want) and want.group(1) in answer)
```

```bash
python -m atocr.grpo ... --reward my_rewards:invoice_total --label-weight 0.1
```

- **The model will find every gap in your reward.** An early version of ours learned to stop early, because short answers broke no rule. Hence the penalty for missing text. Read answers from every tenth round.
- **Use `--label-weight` with a narrow reward.** A rule about one field says nothing about the rest of the page.
- **Watch `answers used`.** If all answers to a page get the same reward, the page teaches nothing. Pick pages that the model sometimes gets right.
- **What to expect.** On our text teacher, GRPO removed looping completely, but the gain in reading accuracy was within chance. On formulas it added almost nothing over SFT. It is the last step, not the first.

## 10. Distillation

The model writes its own answers, and teachers show it better word probabilities. Each part of an answer goes to the teacher for its content type.

```bash
python -m atocr.distill --model atocr-model --data train.jsonl --out runs/distilled \
    --teacher default=teachers/general --teacher table=teachers/table --teacher chart=teachers/chart
```

| Type | Part of the answer |
|---|---|
| `table`, `chart`, `formula`, `checkbox` | As the name says. A table inside a chart belongs to the chart |
| `diagram` | Figures of type `flow_chart` |
| `picture` | All other figures |
| `page` | Page header, footer and number |
| `default` | Everything else. Always needed |

- **A teacher must share the tokenizer and image settings of AtOCR** and answer the same prompt in the same format. In practice: fine-tune a larger Qwen3.5 vision model with `atocr.finetune` first. Models of other families do not work here. Use their answers as labels for SFT instead, if their terms allow it.
- **A teacher must be clearly better** on its type. Check with `atocr.evaluate`.
- **Use the starting model as the `default` teacher** if you only want to improve one type. It holds everything else in place.
- `--label-weight 0.1` mixes in the ordinary loss on your labels.
- Teachers are not included in this repository.

## 11. When something goes wrong

| Problem | Likely cause | What to do |
|---|---|---|
| Better on your pages, worse on others | Too few ordinary pages, or too many epochs | Add ordinary pages, average with the starting model |
| Pages loop more often | Normal after SFT | Average, or DPO |
| Charts lose their data tables | Labels without tables | Run `atocr.check`, fix the labels |
| Tables turn into plain text | Same page kind labelled in two ways | Decide on one way and fix the rest |
| No change at all | Too few pages, or the model could already do it | Look at the worst pages, add that kind |
| Great test score, poor in use | Test pages share documents or templates with training | Split again by document |
| Out of memory | Long pages, or another job on the GPU | Lower `--max-len`, use `--lora 64`, lower `--gpu-memory` |

## 12. Memory and time

Measured on one A100 80 GB with real Korean pages.

| Step | Our trial | Peak GPU memory | Time |
|---|---|---:|---|
| SFT, all language-model weights | 300 pages | 19 GB | 133 s of training |
| SFT, LoRA rank 64 | 300 pages | 9 GB | 146 s of training |
| DPO | 24 pairs, 39 anchors, 2 epochs | 22 GB | 3 min |
| GRPO | 16 pages with 4 answers per round | 40 GB | under 3 min per round once warm |
| Distillation, starting model as the only teacher | 32 pages | 34 GB | 36 s of training |
| Distillation, 4B table teacher added | 32 pages per round | 40 GB | 43 s of training per round |

- Very long pages need more. `--max-len` sets the limit.
- `atocr.evaluate` and `atocr.pairs` start vLLM and take 80% of the GPU by default. GRPO and distillation take 40% of it for sampling. Lower both with `--gpu-memory`.
- Starting vLLM takes one to several minutes, and GRPO and distillation do it once per round. More pages per round waste less time.
- These trials show that the code runs and what it costs. They were too small to show a gain: the DPO trial, for example, had only 8 loops to learn from, and 7 were left.

