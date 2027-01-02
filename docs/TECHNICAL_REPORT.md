# AtOCR technical report

*December 2026. [Back to the README](../README.md)*

**In short**

- AtOCR is a 0.85B vision-language model that turns a document image into Markdown. It is fine-tuned from OvisOCR3.
- **The main difference from OvisOCR3: AtOCR reads more kinds of content, and needs only one prompt for all of them.** OvisOCR3 uses a different prompt for each task, so a pipeline has to know what is in the image before it can ask.
- Over eleven OCR and RAG benchmarks it averages 79.3, second of twelve open models. OvisOCR3, with its better mode chosen on two benchmarks, is first with 81.0. Chandra OCR 2, with 5.3B parameters, is third with 78.9.
- **It is strongest in RAG:** first of five open models on the mean of two RAG tests, and first of 11 in both public OHR-Bench tables.
- One adaptation run of under two hours on one GPU raised Korean tables by 9.9 points on held-out pages.
- With our own serving engine, [AtOCRServe](https://github.com/atdev-company/AtOCRServe), the model runs 3.6 times as fast as on vLLM on the same A100.
- It is not the best at everything. Handwriting, old scans and small text in pictures are weak, and it is 2.8 points below OvisOCR3 on OmniDocBench v1.6.

## 1. Goal

OCR in production, and in RAG in particular, has to be fast, cheap and accurate, has to handle whatever a document contains, and has to be easy to adapt to a new domain. A model tuned to win one benchmark does not give you that. We aimed for a small model that is good across many benchmarks, covers as many content types as possible, and is therefore a good starting point for fine-tuning.

## 2. What is different from OvisOCR3

OvisOCR3 ([model card](https://huggingface.co/ATH-MaaS/OvisOCR3), Apache-2.0) is a strong 0.8B model. Its abilities are chosen through task-specific prompts, and it ships 18 prompt files.

| You want | OvisOCR3 | AtOCR |
|---|---|---|
| A page as Markdown | `document_markdown`: charts and pictures become image links | The one prompt |
| Picture descriptions | `figure_captioning`: JSON with an English caption, Mermaid for flowcharts | The one prompt, description in the page |
| Data of a chart | `chart_parsing`: JSON for one chart image | The one prompt, data table in the page |
| A formula image | `formula_recognition` | The one prompt |
| Layout with boxes | `document_layout`, `document_structured` | Not supported |

Our contribution is to remove the choice of a prompt, and the sorting of images that comes before it, and to turn a model with many modes into one general reader that is easy to adapt:

1. **One prompt instead of one per task.** Pages, charts, photos, formulas and mixed pages all go in with the same instruction and come out as one Markdown document. Nothing has to be classified first.
2. **New content in the same pass.** Chart data, tables inside tables, and tags for checkboxes, signatures, logos and codes are written in place, where they stand on the page.
3. **More even across content types.** We raised the weak types the most and used OvisOCR3 itself as the teacher for body text, to keep what it already did well.
4. **A training kit for your domain.** [SFT, DPO, GRPO, distillation and weight averaging](https://github.com/atdev-company/AtOCR#the-training-kit) in one repository. With one prompt and one output format, training data is just pairs of image and Markdown, with no set per task.

### 2.1 Why one prompt matters

With one prompt per task, a pipeline for unknown documents needs these steps: find out what the image is, choose the prompt, for mixed pages cut out charts and pictures and send them again, and finally merge Markdown and JSON. Each step costs time, and each can go wrong. A wrong guess in the first step gives the wrong output for the whole image.

AtOCR takes any image with the same instruction and returns one Markdown document. That holds for a full page, a single chart, a photo, a form, and a page that mixes all of them.

- **Less code.** No classifier, no routing table, no merging of formats.
- **Fewer calls.** A page with three charts is one request, not four.
- **Simpler fine-tuning.** Training data is a list of image and Markdown pairs in one format.
- **Simpler serving.** The prompt is constant, so there is one path to test and to optimize.

Scores for images with one kind of content and for mixed images, same model and same prompt, on our in-house test of 1,853 images:

| | Text | Tables | Charts | Photos | Infographics | Stamps, maps and others | Checkboxes |
|---|---:|---:|---:|---:|---:|---:|---:|
| One kind of content (1,061 images) | 89.9 | 96.9 | 96.8 | 52.3 | 78.1 | 71.4 | 83.3 |
| Mixed content (792 images) | 91.8 | 92.8 | 81.0 | 32.8 | 56.8 | 78.5 | 86.5 |

Text, tables and checkboxes hold up on mixed pages. Charts, photos and infographics lose points. Part of that is the test itself, since more of the mixed pages are real documents. There were only 24 single-table and 6 single-checkbox images, so those two cells are rough.

### 2.2 What OvisOCR3 does that AtOCR does not

Key information extraction into a JSON template, word and region boxes, question answering, translation, and joining a table across pages. If you need those, use OvisOCR3.

### 2.3 Korean documents

Korean forms, notices and reports are full of things that are hard for OCR: tables inside tables, heavily merged cells, and rows of checkboxes. We checked what fine-tuning changed for Korean alone.

| Korean | OvisOCR3 | **AtOCR** | |
|---|---:|---:|---|
| Tables inside tables (44) | 59 | **98** | Clearly better |
| Checkboxes (67) | 56 | **93** | Clearly better |
| Charts to data (157) | 0, needs its chart prompt | **91** | Clearly better |
| Questions answered from the text, KoOHR-lite | 83.8 | **86.1** | Better |
| Printed text, NVIDIA OCR-Synthetic (public) | 85.0 | **86.9** | Better |
| Text (341) | 90 | **92** | Level, within the error range |
| Tables with merged cells (147) | 94 | 94 | Level |
| KDoc-OCRBench-V2, without headers and footers (public) | **76.5** | 76.1 | Level |
| MDPBench, Korean (public) | **95.5** | 94.4 | Slightly behind |
| KoOCR-Bench v1.2 (public) | **77.5** | 68.4 | Behind OvisOCR3 in its better mode |

So the gain for Korean is in structure: AtOCR keeps a table inside a cell as a table and says which box is ticked. Plain Korean text and merged cells were already strong in OvisOCR3, and AtOCR keeps them at about the same level.

<sub>Numbers in brackets are pages of our own test, most of them synthetic (40 of the 44 nested-table pages), against the best of the OvisOCR3 setups we tried. On the 39 real Korean pages with merged cells OvisOCR3 is ahead, 87 against 81. On another 300 real Korean pages AtOCR is ahead on tables (77 against 71) and text (90 against 86), but some of those reference answers started from AtOCR drafts, which may favor it.</sub>

## 3. Content types and output format

### 3.1 Supported content

| Content | Output | Notes |
|---|---|---|
| Headings, paragraphs, lists | Markdown | Natural reading order, no translation, no summary |
| Code | Plain text | No code fences |
| Tables | `<table>` with `<tr>`, `<td>` | |
| Merged cells | `rowspan`, `colspan` | Several header levels and row groups |
| Tables inside tables | `<table>` inside `<td>` | More than one level |
| Table title | `<caption>` | Marked with `data-position="below"` if printed under the table |
| Table notes | `<footnote>` after the table | Sources, units, remarks |
| Formulas | `$…$`, `$$…$$` | Printed number as `\tag{n}` |
| Charts | `<figure data-type="chart">` | Printed text, data table, description |
| Diagrams, flowcharts, org charts | `<figure data-type="flow_chart">` | All labels, one per line. No arrows |
| Photos and illustrations | `natural_image` | Text in the picture and a description |
| Infographics, maps, screenshots | `infographic`, `map`, `screenshot_from_computer` | Text in the picture and a description |
| Stamps, signatures, logos | `stamp`, `signature`, `logo` | |
| QR codes and barcodes | `qr_code`, `bar_code` | Finds them and reads printed text. Does not decode them |
| Checkboxes | `<checkbox_selected>`, `<checkbox_unselected>` | With the printed label |
| Page header, footer, number | `<page_header>`, `<page_footer>`, `<page_number>` | Easy to drop before indexing |

A figure can hold these parts. All of them are optional, `picture_text` can appear more than once, and `figcaption` comes last when the title is printed below the figure:

```html
<figure data-type="chart">
<figcaption>title printed on the page</figcaption>
<picture_text>text printed inside the picture</picture_text>
<table>chart data</table>
<picture_description>what the picture shows, written by the model</picture_description>
</figure>
```

`picture_description` is the model's own reading. Everything else is transcribed. Keep the two apart when you quote numbers. The [README](../README.md#output-format) has an example for each type.

### 3.2 Complex tables

Real tables have several header rows, groups that span many rows, and sometimes a whole table inside a cell. Flattening them breaks the link between a number and its header, which is what a RAG answer depends on.

Table score on the same pages of our in-house test (0 to 100, structure and text):

| | Tables with merged cells (190) | 8 or more merged cells (92) | Tables inside tables (63) |
|---|---:|---:|---:|
| **AtOCR (0.85B)** | 94.3 | **94.8** | **98.6** |
| MinerU2.5-Pro (1.2B) | **94.8** | 94.3 | 53.7 |
| OvisOCR3 (0.85B) | 94.6 | 94.1 | 56.4 |
| PaddleOCR-VL-1.6 (0.96B) | 93.9 | 92.7 | 54.8 |
| Chandra OCR 2 (5.3B) | 92.8 | 92.4 | 53.7 |
| PepperOCR-VL (4.5B) | 90.7 | 88.8 | 49.3 |
| Unlimited-OCR (3.3B) | 90.3 | 89.4 | 49.4 |
| BizOnAI-OCR (8.8B) | 88.5 | 88.4 | 49.6 |
| Wasabi-30B (30B) | 88.0 | 86.2 | 70.4 |
| LightOnOCR-3 (0.85B) | 87.6 | 84.9 | 53.6 |
| dots.mocr (3.0B) | 87.2 | 88.0 | 54.9 |
| Qwen3-VL-8B | 80.6 | 79.9 | 55.2 |
| olmOCR-2-7B (8.3B) | 78.2 | 72.8 | 48.1 |
| Xiaomi-OCR-0 (0.87B) | 75.1 | 73.0 | 48.0 |

On merged cells AtOCR is level with the best. Tables inside tables are where it stands apart. 62 of those 63 pages are synthetic, so real documents may be harder.

### 3.3 Examples

All outputs below are what the released model wrote, on synthetic test pages. Only line breaks and indents were added.

**Three levels of tables, with checkboxes.** The first criterion holds a table, and its "优秀" row holds another one.

<img src="assets/example_nested.png" width="760" alt="Chinese form with two checkboxes and a scoring table with two inner tables, one of which contains a third table">

```html
## （一）它可由戊硼烷(11

境内共有药房2家、养老院1家：<checkbox_selected>有</checkbox_selected> <checkbox_unselected>无</checkbox_unselected>

<table border=1><caption>表30 评分标准表</caption>
<tr><td>评审指标</td><td>分值</td><td>评分标准</td></tr>
<tr><td>区域协同</td><td>20</td><td>
  <table border=1>
  <tr><td>等级</td><td>标准</td><td>得分</td></tr>
  <tr><td>优秀</td><td>
    <table border=1><tr><td>等级</td><td>标准</td></tr><tr><td>A</td><td>3项以上</td></tr><tr><td>B</td><td>1~2项</td></tr></table>
  </td><td>20</td></tr>
  <tr><td>良好</td><td>目标明确、成果可量化</td><td>14</td></tr>
  <tr><td>一般</td><td>部分内容需完善</td><td>8</td></tr>
  </table></td></tr>
<tr><td>项目方案合理性</td><td>25</td><td>材料审查</td></tr>
<tr><td>实施能力</td><td>20</td><td>
  <table border=1>
  <tr><td>等级</td><td>标准</td><td>得分</td></tr>
  <tr><td>优秀</td><td>佐证材料不足</td><td>20</td></tr>
  <tr><td>良好</td><td>部分内容需完善</td><td>14</td></tr>
  <tr><td>一般</td><td>部分内容需完善</td><td>8</td></tr>
  </table></td></tr>
<tr><td>合计</td><td>65</td><td></td></tr></table>
```

**Nested tables, a merged cell and a chart on one page.** Same prompt.

<img src="assets/example_mixed.png" width="620" alt="Korean page with a table that contains two inner tables, and a ring chart with five shares">

```html
## 1. 점성술의 쇠퇴

<table border=1>
<tr><td>구분</td><td>든든플랜</td><td>프리미엄플랜</td></tr>
<tr><td>가입연령</td><td>만 20~60세</td><td>만 30~70세</td></tr>
<tr><td>월 보험료(원)</td>
  <td><table border=1><tr><td>연령</td><td>남자</td><td>여자</td></tr><tr><td>20세</td><td>29,230</td><td>34,370</td></tr><tr><td>30세</td><td>69,200</td><td>3,330</td></tr><tr><td>60세</td><td>74,390</td><td>54,850</td></tr></table></td>
  <td><table border=1><tr><td>연령</td><td>남자</td><td>여자</td></tr><tr><td>20세</td><td>41,320</td><td>68,250</td></tr><tr><td>30세</td><td>80,030</td><td>59,590</td></tr><tr><td>60세</td><td>75,660</td><td>30,910</td></tr></table></td></tr>
<tr><td>비고</td><td colspan="2">해약환급금 미지급형</td></tr>
</table>

<figure data-type="chart">
<picture_text>〈비중〉</picture_text>
<table border=1><tr><td>구분</td><td>비율</td></tr><tr><td>제조업</td><td>9.0%</td></tr><tr><td>서비스업</td><td>20.6%</td></tr><tr><td>건설업</td><td>37.7%</td></tr><tr><td>농림어업</td><td>26.9%</td></tr><tr><td>기타</td><td>5.8%</td></tr></table>
<picture_text>자료: 국민건강보험공단, 「건강보험통계연보」</picture_text>
<picture_description>비중을 나타낸 원그래프다. 건설업이 37.7%로 가장 높고 제조업(9.0%), 기타(5.8%)가 뒤를 이었다.</picture_description>
</figure>
```

The numbers are all right. The description is not quite: after construction come farming (26.9%) and services (20.6%), not manufacturing. That is why descriptions have their own tag.

## 4. Model and training

| | |
|---|---|
| Architecture | Qwen3.5 vision-language model (`Qwen3_5ForConditionalGeneration`) |
| Parameters | 853M: about 752M language model, 100M vision encoder |
| Weights | 1.7 GB, bf16 |
| Base | OvisOCR3 |
| Input | One page image, up to 2,880 × 2,880 pixels |
| Context | 32,768 tokens in our setup, up to 16,384 of them output |
| Decoding | Greedy, one pass |

Training started from the OvisOCR3 weights and had four stages. The vision encoder was frozen in the first two and trained at a tenth of the learning rate in the third.

| Stage | What it does | Data | Learning rate |
|---|---|---|---:|
| 1. Distillation | Learn each content type from a specialist | 4 rounds of 2,560 pages | 2e-6 |
| 2. Supervised training | Learn the final prompt and output format | about 35,000 labelled samples | 1e-6 |
| 3. Loop repair | Stop endless repetition | 398, 888 and 424 answer pairs | 1e-6 |
| 4. Averaging | Settle between two repair rounds | none | |

1. **Distillation from several teachers.** We first trained larger models as specialists: 4B models for charts, picture descriptions, formulas, tables and page text, and a smaller one for everything else. OvisOCR3 itself was the teacher for body text, so that the student would not lose what it already did well. In each round the student wrote its own answers. Each part of an answer was then scored by the teacher for that content type, and the student moved toward the teacher's word probabilities (reverse KL on the student's own text, plus a small share of ordinary training on the correct label). This is on-policy distillation, as described for OvisOCR3. The formula, table and text teachers had also been trained with reinforcement learning (GRPO), with the measured accuracy of the answer as the reward. The student itself was not trained with GRPO.
2. **Supervised training.** One pass over about 35,000 samples taught the final prompt and tags. The labels are exact ones from synthetic pages and labels from public datasets, brought into one format. Some of the teachers were trained on pages labelled by larger models. No page was labelled by hand for this project.
3. **Loop repair.** Small OCR models tend to repeat a line until they hit the length limit. We collected pages where our own model looped and trained it to prefer the correct answer over its own loop (DPO), with examples of good output to protect everything else. After the first round, looping pages fell from 6.2% to 0.5% on 1,200 internal pages. 471 of those pages had been part of stage 2, so read this as a before-and-after comparison, not as a test on unseen pages. That first round was averaged with its starting point, and two more rounds followed.
4. **Averaging.** The released weights are the mean of the second and third repair rounds.

The training loops are our own code on PyTorch, Transformers and vLLM. The repository contains a compact version of every stage with the same losses: `atocr.distill`, `atocr.finetune`, `atocr.pairs` with `atocr.dpo`, `atocr.grpo` and `atocr.blend`. The [fine-tuning manual](FINE_TUNING.md) explains how to use them. The teacher models and the training data are not included.

Benchmarks were never used for training. Training pages were checked against the benchmark pages and matches were removed.

## 5. Evaluation

Unless noted, AtOCR reads each page once, with greedy decoding and no retry.

### 5.1 Ten-benchmark mean

This table uses the ten benchmarks for which we ran all of these models, with the official totals. The chart, also shown in the README, adds MDPBench and leaves out the header and footer item; its numbers are in the second table of this section. Each counts the same. Scales from 0 to 1 are multiplied by 100.

![Mean score against model size](assets/hero.png)

| Model | Size | **Mean** | OmniDoc v1.6 | OmniDoc v1.5 | olmOCR | CC-OCR | CORD | KDoc | KoOCR v1.2 | NVIDIA KO, F1 | KO-OCRAG | KoOHR-lite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Claude Haiku 5.5 (API) | not public | **84.8** | 91.3 | 91.4 | 83.8 | 86.8 | 93.4 | 82.6 | 71.7 | 89.9 | 69.0 | 88.1 |
| Chandra OCR 2 | 5.3B | **79.4** | 92.4 | 92.2 | 85.5 | 74.7 | 79.5 | 80.3 | 76.5 | 87.3 | 44.4 | 81.5 |
| MinerU2.5-Pro | 1.2B | **78.8** | 95.3 | 95.0 | 82.7 | 76.5 | 89.2 | 76.0 | 77.2 | 83.2 | 30.6 | 82.5 |
| BizOnAI-OCR | 8.8B | **78.7** | 87.1 | 87.6 | 82.9 | 73.9 | 88.0 | 78.0 | 73.9 | 89.4 | 42.3 | 84.2 |
| OvisOCR3 | 0.85B | **78.6** | 96.7 | 96.5 | 82.3 | 81.6 | 91.7 | 58.8 | 77.5 | 85.0 | 32.6 | 83.8 |
| **AtOCR** | 0.85B | **78.6** | **93.9** | **94.1** | **79.4** | **80.6** | **91.9** | **77.9** | **68.4** | **86.9** | **26.5** | **86.1** |
| dots.mocr | 3.0B | **78.5** | 93.2 | 93.4 | 84.5 | 75.9 | 89.3 | 78.4 | 75.9 | 87.5 | 23.7 | 83.5 |
| olmOCR-2-7B | 8.3B | **76.7** | 86.2 | 86.0 | 81.9 | 74.9 | 95.1 | 74.3 | 60.8 | 91.2 | 34.6 | 82.2 |
| Wasabi-30B | 30B | **75.2** | 91.6 | 91.8 | 74.9 | 76.2 | 89.7 | 58.5 | 63.9 | 85.7 | 32.0 | 88.1 |
| PepperOCR-VL | 4.5B | **74.7** | 89.4 | 90.0 | 76.0 | 69.6 | 89.5 | 72.2 | 61.9 | 88.2 | 29.8 | 80.5 |
| LightOnOCR-3 | 0.85B | **74.2** | 89.8 | 89.5 | 83.4 | 73.8 | 89.5 | 72.4 | 74.5 | 74.4 | 20.6 | 74.3 |
| Unlimited-OCR | 3.3B | **74.0** | 93.9 | 94.1 | 79.3 | 72.0 | 80.3 | 69.4 | 74.3 | 70.3 | 28.3 | 78.2 |
| Xiaomi-OCR-0 | 0.87B | **62.4** | 91.2 | 90.2 | 82.4 | 79.8 | 94.7 | 31.1 | 53.6 | 55.5 | 16.4 | 29.4 |

What to know when reading it:

- **PepperOCR-VL and Wasabi-30B** were read once with their official prompts, without the extra steps their authors use for MDPBench. Wasabi-30B writes out page headers and footers, which costs it points on KDoc and olmOCR-Bench. Nine tables that PepperOCR-VL wrote in LaTeX were converted to HTML for OmniDocBench.
- **One prompt for AtOCR, a choice for OvisOCR3.** OvisOCR3 gets its better mode on olmOCR-Bench and KoOCR-Bench. In its default Markdown mode everywhere it averages 76.8.
- **KDoc.** AtOCR is scored after removing the parts it tags as page header or footer. Without that it gets 60.6 instead of 77.9, and its mean falls to 76.8. OvisOCR3 was scored in its default mode, which has no such tags.
- **KO-OCRAG** has only 9 or 10 public pages. Without it, AtOCR averages 84.4, dots.mocr 84.6, MinerU2.5-Pro 84.2 and Chandra OCR 2 83.3.
- **KoOHR-lite** is our own test. The other nine are public.
- Differences under one point between models are too small to rank them.

![Twelve open models on ten benchmarks](assets/benchmarks.png)

**With MDPBench and without the header and footer item.** KDoc-OCRBench-V2 and olmOCR-Bench each have one item that rewards leaving out page headers and footers, which measures an output habit more than reading. This table leaves it out for every model and adds the public MDPBench scores. AtOCR, LightOnOCR-3 and BizOnAI-OCR are our own runs there, on the same 2,720 public pages with the official scorer, because no public score was found for the last two. BizOnAI-OCR reads a page again when it repeats itself, here at most two times instead of its official six. About 11% of the pages of each of these two models ended at the output length limit and were scored as they are. Xiaomi-OCR-0 is from the OvisOCR3 model card, and a dash means that there is no score.

| Model | **Mean of 11** | MDPBench | OmniDoc v1.6 | OmniDoc v1.5 | olmOCR | CC-OCR | CORD | KDoc | KoOCR v1.2 | NVIDIA KO, F1 | KO-OCRAG | KoOHR-lite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OvisOCR3 | **81.0** | 88.8 | 96.7 | 96.5 | 80.7 | 81.6 | 91.7 | 76.5 | 77.5 | 85.0 | 32.6 | 83.8 |
| **AtOCR** | **79.3** | **88.4** | **93.9** | **94.1** | **79.6** | **80.6** | **91.9** | **76.1** | **68.4** | **86.9** | **26.5** | **86.1** |
| Chandra OCR 2 | **78.9** | 79.7 | 92.4 | 92.2 | 84.6 | 74.7 | 79.5 | 75.1 | 76.5 | 87.3 | 44.4 | 81.5 |
| Wasabi-30B | **78.7** | 89.1 | 91.6 | 91.8 | 83.2 | 76.2 | 89.7 | 74.2 | 63.9 | 85.7 | 32.0 | 88.1 |
| dots.mocr | **78.1** | 80.5 | 93.2 | 93.4 | 83.5 | 75.9 | 89.3 | 72.7 | 75.9 | 87.5 | 23.7 | 83.5 |
| BizOnAI-OCR | **77.8** | 76.0 | 87.1 | 87.6 | 81.4 | 73.9 | 88.0 | 72.4 | 73.9 | 89.4 | 42.3 | 84.2 |
| MinerU2.5-Pro | **77.3** | 71.0 | 95.3 | 95.0 | 80.9 | 76.5 | 89.2 | 69.2 | 77.2 | 83.2 | 30.6 | 82.5 |
| olmOCR-2-7B | **75.4** | 70.4 | 86.2 | 86.0 | 79.9 | 74.9 | 95.1 | 67.5 | 60.8 | 91.2 | 34.6 | 82.2 |
| PepperOCR-VL | **75.1** | 82.3 | 89.4 | 90.0 | 79.3 | 69.6 | 89.5 | 65.3 | 61.9 | 88.2 | 29.8 | 80.5 |
| LightOnOCR-3 | **74.0** | 79.1 | 89.8 | 89.5 | 82.6 | 73.8 | 89.5 | 65.8 | 74.5 | 74.4 | 20.6 | 74.3 |
| Unlimited-OCR | **71.2** | 54.1 | 93.9 | 94.1 | 77.4 | 72.0 | 80.3 | 60.4 | 74.3 | 70.3 | 28.3 | 78.2 |
| Xiaomi-OCR-0 | **61.2** | 73.0 | 91.2 | 90.2 | 80.4 | 79.8 | 94.7 | 8.6 | 53.6 | 55.5 | 16.4 | 29.4 |
| Claude Haiku 5.5 (API) | – | – | 91.3 | 91.4 | 83.0 | 86.8 | 93.4 | 78.3 | 71.7 | 89.9 | 69.0 | 88.1 |

### 5.2 Content types

790 pages of our in-house test, the same pages for every model. This test uses our output format and part of our page generators, so AtOCR has a home advantage. For the other models we converted their output to our format and took the best of the setups we tried. Diagrams, infographics and stamps are left out because their score depends on our own type names.

![Scores by content type](assets/content.png)

The split into real and synthetic pages shows how large the home advantage is:

| Model | Text, real (153) | Text, synthetic (332) | Tables, real (72) | Tables, synthetic (175) | Charts, real (36) | Charts, synthetic (201) | Photos, real (103) | Photos, synthetic (76) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **AtOCR** | **78.4** | **96.9** | **84.0** | **98.2** | **46.9** | **96.4** | **37.7** | **61.6** |
| Wasabi-30B | 67.7 | 86.7 | 87.5 | 90.0 | 68.3 | 92.0 | 52.7 | 83.8 |
| Chandra OCR 2 | 81.7 | 93.3 | 85.1 | 93.5 | 64.7 | 91.0 | 35.0 | 54.1 |
| Qwen3-VL-8B | 64.6 | 70.5 | 77.1 | 83.8 | 35.1 | 81.0 | 25.7 | 49.8 |
| BizOnAI-OCR | 81.9 | 92.7 | 80.6 | 90.3 | 4.0 | 8.2 | 35.9 | 56.9 |
| PepperOCR-VL | 77.1 | 85.4 | 84.6 | 92.9 | 16.0 | 45.9 | 13.1 | 37.5 |
| OvisOCR3 | 82.6 | 93.4 | 85.9 | 97.0 | 0.0 | 0.0 | 34.4 | 53.7 |
| dots.mocr | 78.0 | 83.9 | 82.3 | 89.6 | 1.3 | 53.9 | 2.8 | 2.9 |
| LightOnOCR-3 | 67.5 | 81.7 | 85.6 | 90.2 | 0.0 | 0.0 | 0.0 | 0.0 |
| PaddleOCR-VL-1.6 | 81.0 | 88.3 | 83.7 | 96.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| olmOCR-2-7B | 72.6 | 76.6 | 78.8 | 81.5 | 0.0 | 17.4 | 2.5 | 12.6 |
| MinerU2.5-Pro | 80.0 | 89.6 | 87.1 | 95.4 | 0.0 | 0.0 | 0.0 | 0.0 |
| Unlimited-OCR | 80.2 | 81.5 | 80.6 | 91.6 | 0.0 | 0.0 | 0.0 | 0.0 |
| Xiaomi-OCR-0 | 65.4 | 59.1 | 69.2 | 75.9 | 0.0 | 0.0 | 0.0 | 0.0 |

On real pages Wasabi-30B and Chandra OCR 2 are clearly better at charts, and Wasabi-30B also at photo descriptions, by 15 points. Six models are ahead of AtOCR on text, by up to 4 points, and six on tables, by up to 4. PepperOCR-VL and Wasabi-30B were read with their own prompt and with ours, and both scored higher with ours. What AtOCR adds is coverage: it is the smallest model here that handles all of these types. The checkbox column has 6 real pages and the nested-table column only one, so they are not shown.

In a public test, the chart questions of OHR-Bench, AtOCR reaches 55.0 and OvisOCR3 22.3 in its default mode.

### 5.3 All rankings

The rank comes from the public ranking where there is one, and from our own runs where there is not.

| Benchmark | AtOCR | Rank | Ranked against | Best in that ranking |
|---|---:|---:|---|---|
| **Document OCR** | | | | |
| OmniDocBench v1.6 | 93.87 | **19** / 46 | public ranking | Uzhi-OCR Luma 3.1 97.52 |
| OmniDocBench v1.5 | 94.08 | **3** / 42 | public ranking | PaddleOCR-VL-1.5 94.50 |
| MDPBench | 88.4 | **4** / 45 | public ranking | PaddleOCR-VL-1.8 90.8 |
| olmOCR-Bench | 79.4 | **8** / 18 | public ranking | Infinity-Parser2-Pro (self-reported) 87.6 |
| CC-OCR (3 document tracks) | 80.58 | **1** / 10 | public ranking | AtOCR 80.58 |
| CORD receipts (CC-OCR) | 91.94 | **5** / 17 | public ranking | Gemini-1.5-Pro 94.77 |
| InduOCRBench, OCR | 73.73 | **7** / 16 | public ranking | PaddleOCR-VL-1.5 79.01 |
| **Korean OCR** | | | | |
| KDoc-OCRBench-V2 (Korean) | 77.93 | **2** / 6 | public ranking | BizOnAI-OCR 82.30 |
| KoOCR-Bench v1.2 (Korean) | 0.684 | **7** / 11 | public ranking | mistral-ocr 0.773 |
| KoOCR-Bench v2.0c (Korean) | 0.859 | **10** / 21 | public ranking | Claude Opus 5.5 (claude-opus-5-5, API) 0.924 |
| NVIDIA OCR-Synthetic (Korean) | 0.362 ↓ | **3** / 6 | public ranking | Nemotron OCR v2 (multilingual) 0.047 |
| KO-OCRAG (Korean) | 26.50 | **12** / 18 | public ranking | Gemini-2.5-pro 65.31 |
| **RAG on OCR output** | | | | |
| OHR-Bench, retrieval (RAG) | 62.3 | **1** / 11 | public ranking | AtOCR 62.3 |
| OHR-Bench, answers (RAG) | 35.9 | **1** / 11 | public ranking | AtOCR 35.9 |
| KoOHR-lite (Korean RAG, ours) | 86.14 | **4** / 17 | our own runs | Claude Sonnet 5.5 (API) 90.10 |
| Allganize RAG (Korean) | 82.58 | **2** / 3 | our own runs | OvisOCR3 82.75 |
| InduOCRBench, RAG | 69.5 | **2** / 2 | our own runs | OvisOCR3 71.5 |

Three of the high ranks need care. The CC-OCR table only has older general models. The OmniDocBench v1.5 table is no longer updated. For OHR-Bench our tables were converted to a search-friendly form, and the official rows were not. The full tables are in the [appendix](#appendix-all-benchmark-tables).

### 5.4 RAG

RAG needs more than correct letters. The search has to find the right passage, and the language model has to understand it. AtOCR keeps the structure of a page: merged and nested tables stay tables, charts become data, and headers and footers are tagged so that they can be dropped.

Two RAG tests were run on several models with the same search setup: OHR-Bench retrieval (8,498 questions, English and Chinese) and KoOHR-lite (303 questions, Korean). They ask how much of the evidence, or how often the answer, is in the top two search results.

![Mean of two RAG tests. Claude Sonnet 5.5 76.3, Claude Haiku 5.5 75.4, AtOCR 74.2, BizOnAI-OCR 72.8, Chandra OCR 2 72.1, OvisOCR3 71.9, dots.mocr 71.5.](assets/rag.png)

| Model | Size | OHR-Bench retrieval | KoOHR-lite | Mean |
|---|---:|---:|---:|---:|
| Claude Sonnet 5.5 (API) | not public | 62.5 | 90.1 | 76.3 |
| Claude Haiku 5.5 (API) | not public | 62.6 | 88.1 | 75.4 |
| **AtOCR** | 0.85B | **62.3** | **86.1** | **74.2** |
| BizOnAI-OCR | 8.8B | 61.4 | 84.2 | 72.8 |
| Chandra OCR 2 | 5.3B | 62.7 | 81.5 | 72.1 |
| OvisOCR3 | 0.85B | 59.9 | 83.8 | 71.9 |
| dots.mocr | 3.0B | 59.6 | 83.5 | 71.5 |

AtOCR is first among the five open models, by 1.4 points over the next one. PepperOCR-VL and Wasabi-30B were not run on OHR-Bench, so they are not in this comparison. On KoOHR-lite alone, Wasabi-30B, with 30B parameters, is ahead of AtOCR (88.1 and 86.1), and PepperOCR-VL gets 80.5. On all five RAG tests we have:

| RAG test | AtOCR | OvisOCR3 | Where AtOCR stands |
|---|---:|---:|---|
| OHR-Bench, retrieval | **62.3** | 59.9 | 1st of 11 in the public ranking |
| OHR-Bench, answers | **35.9** | 34.3 | 1st of 11 in the public ranking |
| KoOHR-lite (Korean, ours) | **86.1** | 83.8 | 2nd of 15 open models, behind Wasabi-30B (88.1) |
| Allganize RAG (Korean) | 82.6 | **82.8** | Level, within the error range |
| InduOCRBench, RAG | 69.5 | **71.5** | Behind |
| **Mean of the five** | **67.3** | 66.5 | |

What to know when reading it:

- Only AtOCR and OvisOCR3 were run on all five tests. On OHR-Bench retrieval alone, Chandra OCR 2 gets 62.7 in our setup, which is level with AtOCR. The official OHR-Bench rows did not get our table conversion, which favours AtOCR there. OvisOCR3 was run with its page prompt; with a separate pass for every chart it reaches 62.0 on OHR-Bench retrieval.
- KoOHR-lite is our own small test, and we used it to follow progress during development. That can favour AtOCR.
- The five tests use different scales, so their mean is only a rough summary.
- KO-OCRAG is not in the list. In spite of its name it scores transcription and captions, not search or answers. AtOCR is 12th of 18 there.
- InduOCRBench RAG is the one test where AtOCR is clearly behind OvisOCR3, by 2.0 points.

### 5.5 Languages

Tested in 17 languages, with the same prompt and no language setting. Scores are from MDPBench, a public benchmark of digital and photographed pages, where AtOCR is 4th of 45 with 88.4 overall (91.8 on digital pages, 87.3 on photos).

| Language | Score | Language | Score | Language | Score |
|---|---:|---|---:|---|---:|
| **Korean** | **94.4** | Arabic | 93.7 | Italian | 93.5 |
| Chinese (simplified) | 91.3 | Portuguese | 91.3 | Dutch | 91.2 |
| Indonesian | 91.1 | German | 90.5 | English | 88.9 |
| Hindi | 88.6 | Vietnamese | 88.2 | Russian | 87.2 |
| Thai | 87.2 | Spanish | 82.4 | Chinese (traditional) | 82.1 |
| French | 80.4 | Japanese | 80.1 | | |

Scores compare models on the same pages. They do not rank languages against each other, because every language has its own pages. Other languages may work but were not tested. Charts, nested tables and picture descriptions were tested in Korean, English and Chinese only.

## 6. Adapting it to a domain

We tested adaptation with real Korean, Chinese and English documents.

![Held-out scores before and after](assets/finetune.png)

| Held-out pages | Before | After | Change | 95% interval |
|---|---:|---:|---:|---|
| Korean tables (166 tables) | 76.86 | 86.78 | **+9.92** | +3.24 to +17.43 |
| Chinese tables (58) | 87.35 | 90.88 | +3.53 | −0.01 to +7.93 |
| English tables (66) | 69.95 | 68.60 | −1.36 | −4.04 to +1.87 |
| Korean text (300 pages) | 89.82 | 90.60 | +0.78 | −0.97 to +2.61 |
| Chinese text (150 pages) | 94.16 | 94.62 | +0.46 | −1.44 to +2.06 |
| English text (100 pages) | 92.11 | 92.39 | +0.27 | −0.95 to +1.40 |

The reference answers were written by a larger model that corrected drafts, some of them from AtOCR, so the absolute scores may lean its way. The change between the two rows is what counts.

| Did the rest suffer? | Before | After |
|---|---:|---:|
| OmniDocBench v1.6 | 93.87 | 94.53 |
| olmOCR-Bench | 79.39 | 80.38 |
| CC-OCR | 80.58 | 80.97 |
| MDPBench | 88.40 | 88.20 |
| OHR-Bench retrieval | 62.34 | 62.09 |
| KDoc-OCRBench-V2 | 77.93 | 77.13 |

**Cost.** 13,667 samples, 428 steps, 1 h 32 min on one A100 80 GB, then 16 min of loop repair. The language model was trained and the vision encoder kept frozen, with a learning rate of 1e-6. Making the labels is not included.

**What we learned**

- Mix real pages of your domain with earlier training data. Without it, other content types get worse.
- Check chart labels. When a label has the chart text but no data table, the model stops writing data tables.
- Measure looping after every run. Fine-tuning can bring it back, and a short DPO run removes it.

This run is an experiment. The released weights are the "before" column.

## 7. Speed and serving

### 7.1 Against other small models

All 1,403 pages of olmOCR-Bench, 1,800 pixels on the long side, 512 requests in flight, at most 4,096 output tokens per page, one A100 80 GB used by this test alone. The clock runs from the first request to the last answer.

![Pages per second on one A100](assets/serving.png)

| Model on one A100 80 GB | Size | Pages per second | Seconds for 1,403 pages | GPU cost per 1,000 pages |
|---|---:|---:|---:|---:|
| **AtOCR, our engine** | 0.85B | **18.2** | **77** | **$0.023** |
| Xiaomi-OCR-0 | 0.87B | 5.4 | 260 | $0.077 |
| OvisOCR3 | 0.85B | 5.3 | 262 | $0.078 |
| AtOCR, vLLM | 0.85B | 5.0 | 281 | $0.083 |
| LightOnOCR-3 | 0.85B | 4.5 | 310 | $0.092 |

On the same serving software, small models are all about equally fast. The serving engine makes the difference: **3.6 times the speed for the same AtOCR weights.** The accuracy stays the same: 79.35 on olmOCR-Bench with our engine, 79.28 on vLLM in this test.

Conditions: vLLM 0.31.0 with one process and 256 sequences, otherwise default settings. Each model used its official prompt and image size. AtOCR was timed twice in each setup (77.2 and 76.9 s, 275.5 and 285.7 s) and the others once. Other jobs were using part of the CPU. Costs assume $1.50 per GPU hour and a fully busy GPU, and leave out the rest of the server.

MinerU2.5-Pro (1.2B) is not in the table. With its official two-step client and repeat filter on vLLM 0.27.1 it read 1.0 page per second, but the filter, not the GPU, set that pace. We did not tune it, so the number says little about the model.

### 7.2 Our serving engine

The engine is written from scratch for this one model architecture on the A100. It is not a vLLM plugin.

- **One process and one queue** for reading images and writing text, so the GPU hardly waits.
- **GPU kernels for this model:** vision attention, both attention types of the language model, and the choice of the next token.
- **Eight tokens at a time.** A small draft model guesses, the main model checks, and only confirmed tokens are kept. On average a step moves a page 5.6 tokens ahead.
- **Repeated text is checked in bulk**, so pages that loop do not hold up the rest.

vLLM can be tuned further. With an earlier checkpoint of the same architecture we searched 15 vLLM configurations. The fastest used two processes on one GPU and needed 203.1 s:

| Earlier checkpoint, same 1,403 pages | Seconds | Speedup | olmOCR-Bench |
|---|---:|---:|---:|
| vLLM 0.31, fastest of 15 setups | 203.1 | 1× | 78.62 |
| Our engine, original weights | 79.5 | 2.56× | 78.74 |
| Our engine, INT8 | 70.7 | **2.87×** | 78.69 |

So expect about 2.6 times against a carefully tuned vLLM and 3.6 times against a default one. The INT8 build in this table belongs to the earlier checkpoint. For the current weights there is a [new INT8 file](https://huggingface.co/atdev-company/AtOCR/blob/main/int8/atocr-int8.safetensors): in fast mode it takes 61.7 s for the 1,403 pages, against 69.3 s with the original weights, and scores 79.25 against 79.26.

For high-resolution scans the engine has a fast mode that cuts margins, shrinks oversized text and rereads pages that loop. With the current weights, 512 requests at 300 dpi go from 131.0 to 50.7 s, another 2.6 times, and the 1,403 pages from 77.1 to 69.3 s. The scores stay level (79.34 and 79.26).

Limits of the engine: A100 80 GB only, this model only, one image and one text per request, about 47 GB of GPU memory, no access control. The attention cache is stored in 8 bits. The code is public: [AtOCRServe](https://github.com/atdev-company/AtOCRServe).

## 8. Limits

- **Handwriting.** 0.786 on that part of KoOCR-Bench v2.0c. The best models are above 0.92.
- **Old scans.** 38.6 on that part of olmOCR-Bench.
- **Small text in pictures**, such as maps, engineering drawings and page thumbnails.
- **Real charts.** 46.9 against 96.4 on synthetic ones. Values that are not printed have to be estimated from the picture.
- **Inner tables without a margin.** On one sample page the inner table was read as split cells when it sat 6 px from the cell borders. With 12 px, all 9 readings of five versions of the page kept it nested.
- **Photo descriptions** are the weakest content type.
- **Diagrams** come out as labels without the connections.
- **Loops** are rare but not gone. Watch for answers that stop with `finish_reason` `length`.
- **One page at a time.** Tables across pages are not joined, and there are no bounding boxes.

## Appendix: all benchmark tables

Every table lists the public ranking with AtOCR placed in it. Where we also ran other models ourselves, those rows are in the fold-out below it. As of 2026-12-30.

### OmniDocBench v1.6

1,651 English and Chinese pages. Overall score from text, formulas and tables. Below our base OvisOCR3 (96.66, own run): the price of adding Korean, charts and figures.

**Public ranking: AtOCR is 19 of 46.**

| # | Model | Size | Overall | Text edit dist. ↓ | Formula CDM | Table TEDS | Reading order ↓ |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Uzhi-OCR Luma 3.1 | 0.85B | 97.52 | 0.023 | 98.81 | 96.07 | 0.107 |
| 2 | Lingee-OCR | 1.3B | 97.49 | 0.025 | 98.30 | 96.69 | 0.119 |
| 3 | PaddleOCR-VL-1.8 | 0.9B | 97.43 | 0.026 | 98.25 | 96.63 | 0.113 |
| 4 | Ki-OCR | 1.3B | 97.27 | 0.024 | 97.59 | 96.64 | 0.120 |
| 5 | Sangfor-OCR | 1.2B | 97.12 | 0.029 | 98.59 | 95.65 | 0.117 |
| 6 | Youtu-Parsing-Omni | 5B | 97.11 | 0.026 | 96.84 | 97.13 | 0.110 |
| 7 | OXR-1.0 | 1.3B | 97.03 | 0.024 | 96.93 | 96.61 | 0.122 |
| 8 | TeleOCR | 1.2B | 96.91 | 0.027 | 96.59 | 96.82 | 0.118 |
| 9 | OvisOCR3 | 0.8B | 96.69 | 0.026 | 97.66 | 94.99 | 0.113 |
| 10 | OvisOCR2 | 0.8B | 96.47 | 0.026 | 97.49 | 94.58 | 0.112 |
| 11 | MiniCPM-OCR 1.0 | 1.3B | 96.44 | 0.032 | 98.08 | 94.40 | 0.127 |
| 12 | PaddleOCR-VL-1.6 | 0.9B | 96.34 | 0.033 | 97.53 | 94.76 | 0.128 |
| 13 | MinerU2.5-Pro | 1.2B | 95.75 | 0.036 | 97.45 | 93.42 | 0.120 |
| 14 | GLM-OCR | 0.9B | 95.22 | 0.044 | 97.18 | 92.83 | 0.133 |
| 15 | PaddleOCR-VL-1.5 | 0.9B | 94.93 | 0.038 | 96.89 | 91.67 | 0.130 |
| 16 | PaddleOCR-VL | 0.9B | 94.18 | 0.040 | 95.91 | 90.65 | 0.135 |
| 17 | Unlimited-OCR | 3B | 94.00 | 0.039 | 95.72 | 90.21 | 0.128 |
| 18 | Qianfan-OCR | 4B | 93.90 | 0.040 | 95.08 | 90.53 | 0.130 |
| **19** | **AtOCR** | **0.85B** | **93.87** | **0.038** | **95.95** | **89.43** | **0.130** |
| 20 | Youtu-Parsing | 2.5B | 93.74 | 0.044 | 93.63 | 92.02 | 0.116 |
| 21 | Ovis2.6-30B-A3B | 30B | 93.70 | 0.035 | 95.17 | 89.44 | 0.135 |
| 22 | Logics-Parsing-v2 | 4B | 93.33 | 0.041 | 95.65 | 88.42 | 0.137 |
| 23 | ABot-OCR | 2B | 93.30 | 0.037 | 94.86 | 88.69 | 0.137 |
| 24 | FireRed-OCR | 2B | 93.26 | 0.037 | 95.44 | 88.04 | 0.131 |
| 25 | MinerU-2.5 | 1.2B | 93.04 | 0.045 | 95.77 | 87.88 | 0.130 |
| 26 | Gemini 3 Pro | – | 92.91 | 0.064 | 95.99 | 89.15 | 0.165 |
| 27 | Gemini 3 Flash | – | 92.62 | 0.066 | 95.16 | 89.29 | 0.172 |
| 28 | MonkeyOCR V2 | – | 91.80 | 0.064 | 93.50 | 88.26 | 0.134 |
| 29 | dots.ocr | 3B | 90.77 | 0.048 | 89.95 | 87.18 | 0.138 |
| 30 | OpenDoc-0.1B | 0.1B | 90.67 | 0.049 | 93.02 | 83.88 | 0.140 |
| 31 | DeepSeek-OCR 2 | 3B | 90.25 | 0.050 | 91.84 | 83.89 | 0.144 |
| 32 | HunyuanOCR | 1B | 89.95 | 0.088 | 87.68 | 91.01 | 0.171 |
| 33 | Qwen3-VL-235B | 235B | 89.78 | 0.063 | 92.55 | 83.07 | 0.166 |
| 34 | Dolphin-v2 | 3B | 89.50 | 0.069 | 91.01 | 84.40 | 0.150 |
| 35 | OCRVerse | 4B | 88.60 | 0.063 | 89.61 | 82.44 | 0.163 |
| 36 | MonkeyOCR-pro-3B | 3B | 88.57 | 0.074 | 88.74 | 84.35 | 0.189 |
| 37 | GPT-5.2 | – | 86.59 | 0.114 | 88.21 | 82.95 | 0.193 |
| 38 | Dolphin-1.5 | 0.3B | 86.52 | 0.094 | 87.49 | 81.43 | 0.167 |
| 39 | MinerU-Pipeline | – | 86.47 | 0.055 | 83.07 | 81.88 | 0.153 |
| 40 | olmOCR | 7B | 85.74 | 0.139 | 88.10 | 83.00 | 0.216 |
| 41 | Mistral OCR | – | 85.66 | 0.097 | 89.91 | 76.78 | 0.171 |
| 42 | Kimi K2.5 | 1T | 84.53 | 0.107 | 83.50 | 80.76 | 0.211 |
| 43 | InternVL3.5-241B | 241B | 83.76 | 0.130 | 89.95 | 74.35 | 0.215 |
| 44 | Nanonets-OCR-s | 3B | 83.61 | 0.108 | 81.46 | 80.18 | 0.213 |
| 45 | POINTS-Reader | 3B | 83.37 | 0.096 | 85.72 | 73.98 | 0.198 |
| 46 | Marker | – | 78.44 | 0.157 | 85.24 | 65.77 | 0.243 |

Source of the public scores: [OmniDocBench v1.6](https://github.com/opendatalab/OmniDocBench).

<details>
<summary>Same benchmark, only models we ran ourselves: AtOCR is 5 of 15</summary>

| # | Model | Size | Overall | Text edit dist. ↓ | Formula CDM | Table TEDS | Reading order ↓ |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | OvisOCR3 | 0.85B | 96.66 | 0.027 | 97.66 | 95.03 | 0.114 |
| 2 | OvisOCR2 | 0.85B | 96.55 | – | – | – | – |
| 3 | MinerU2.5-Pro | 1.2B | 95.32 | 0.039 | 96.42 | 93.42 | 0.128 |
| 4 | Unlimited-OCR | 3.3B | 93.92 | 0.046 | 96.47 | 89.89 | 0.133 |
| **5** | **AtOCR** | **0.85B** | **93.87** | **0.038** | **95.95** | **89.43** | **0.130** |
| 6 | dots.mocr | 3.0B | 93.24 | 0.041 | 93.23 | 90.55 | 0.128 |
| 7 | Claude Sonnet 5.5 (API) | – | 92.81 | 0.060 | 93.26 | 91.15 | 0.146 |
| 8 | Chandra OCR 2 | 5.3B | 92.35 | 0.062 | 95.33 | 87.92 | 0.151 |
| 9 | Wasabi-30B | 30B | 91.59 | 0.049 | 91.56 | 88.07 | 0.141 |
| 10 | Claude Haiku 5.5 (API) | – | 91.25 | 0.080 | 91.48 | 90.27 | 0.164 |
| 11 | Xiaomi-OCR-0 | 0.87B | 91.21 | 0.057 | 95.15 | 84.22 | 0.163 |
| 12 | LightOnOCR-3 | 0.85B | 89.80 | 0.085 | 91.12 | 86.74 | 0.168 |
| 13 | PepperOCR-VL | 4.5B | 89.43 | 0.039 | 93.79 | 78.37 | 0.137 |
| 14 | BizOnAI-OCR | 8.8B | 87.13 | 0.112 | 90.33 | 82.27 | 0.206 |
| 15 | olmOCR-2-7B | 8.3B | 86.19 | 0.105 | 90.16 | 78.96 | 0.213 |

</details>

### OmniDocBench v1.5

1,355 pages. Scored differently from v1.6, so the two versions do not compare. The official table has not been updated since 2026-03-31, so recent models are missing. Our formula score comes from the v1.6 scorer, which tends to be higher.

**Public ranking: AtOCR is 3 of 42.**

| # | Model | Size | Overall | Text edit dist. ↓ | Formula CDM | Table TEDS | Reading order ↓ |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | PaddleOCR-VL-1.5 | 0.9B | 94.50 | 0.035 | 94.21 | 92.76 | 0.042 |
| 2 | GLM-OCR | 0.9B | 94.35 | 0.045 | 93.65 | 93.89 | 0.047 |
| **3** | **AtOCR** | **0.85B** | **94.08** | **0.038** | **96.54** | **89.46** | **0.039** |
| 4 | Youtu-Parsing | 2.5B | 93.37 | 0.042 | 91.22 | 93.10 | 0.026 |
| 5 | PaddleOCR-VL | 0.9B | 92.86 | 0.035 | 91.22 | 90.89 | 0.043 |
| 6 | Logics-Parsing-v2 | 4B | 92.56 | 0.043 | 91.41 | 90.54 | 0.044 |
| 7 | Ovis2.6-30B-A3B | 30B | 92.36 | 0.037 | 90.32 | 90.46 | 0.046 |
| 8 | FireRed-OCR | 2B | 92.07 | 0.035 | 90.98 | 88.72 | 0.041 |
| 9 | MinerU2.5 | 1.2B | 90.93 | 0.045 | 88.86 | 88.44 | 0.044 |
| 10 | HunyuanOCR | 1B | 90.57 | 0.085 | 86.01 | 94.19 | 0.082 |
| 10 | OpenDoc | 0.1B | 90.57 | 0.043 | 87.70 | 88.30 | 0.050 |
| 12 | Gemini-3 Flash | – | 90.37 | 0.065 | 89.56 | 88.01 | 0.071 |
| 13 | FD-RL | 4B | 90.20 | 0.053 | 88.52 | 87.43 | 0.063 |
| 14 | Gemini-3 Pro | – | 90.17 | 0.062 | 88.79 | 87.83 | 0.074 |
| 15 | Kimi K2.5 | 1T | 89.33 | 0.065 | 86.92 | 87.57 | 0.084 |
| 16 | DeepSeek-OCR-2 | 3B | 89.17 | 0.049 | 86.85 | 85.60 | 0.060 |
| 17 | Qwen3-VL-235B | 235B | 89.15 | 0.069 | 88.14 | 86.21 | 0.068 |
| 18 | MonkeyOCR-pro-3B | 3B | 88.85 | 0.075 | 87.25 | 86.78 | 0.128 |
| 19 | Dolphin-v2 | 3B | 88.71 | 0.073 | 87.26 | 86.20 | 0.064 |
| 20 | OCRVerse | 4B | 88.55 | 0.058 | 86.91 | 84.55 | 0.071 |
| 21 | dots.ocr | 3B | 88.41 | 0.048 | 83.22 | 86.78 | 0.053 |
| 22 | Gemini-2.5 Pro | – | 88.03 | 0.075 | 85.82 | 85.71 | 0.097 |
| 23 | MonkeyOCR-3B | 3B | 87.13 | 0.075 | 87.45 | 81.39 | 0.129 |
| 24 | Qwen2.5-VL | 72B | 87.02 | 0.094 | 88.27 | 82.15 | 0.102 |
| 25 | Deepseek-OCR | 3B | 87.01 | 0.073 | 83.37 | 84.97 | 0.086 |
| 26 | MonkeyOCR-pro-1.2B | 1.2B | 86.96 | 0.084 | 85.02 | 84.24 | 0.130 |
| 27 | PP-StructureV3 | – | 86.73 | 0.073 | 85.79 | 81.68 | 0.073 |
| 28 | GPT5.2 | – | 85.75 | 0.124 | 86.93 | 82.76 | 0.106 |
| 29 | Nanonets-OCR-s | 3B | 85.59 | 0.093 | 85.90 | 80.14 | 0.108 |
| 30 | MinerU2-VLM | 0.9B | 85.56 | 0.078 | 80.95 | 83.54 | 0.086 |
| 31 | Dolphin-1.5 | 0.3B | 85.07 | 0.095 | 81.10 | 83.63 | 0.082 |
| 32 | InternVL3.5 | 241B | 82.67 | 0.142 | 87.23 | 75.00 | 0.125 |
| 33 | olmOCR | 7B | 81.79 | 0.096 | 86.04 | 68.92 | 0.121 |
| 34 | POINTS-Reader | 3B | 80.98 | 0.134 | 79.20 | 77.13 | 0.145 |
| 35 | InternVL3 | 78B | 80.33 | 0.131 | 83.42 | 70.64 | 0.113 |
| 36 | Mathpix | – | 80.11 | 0.168 | 84.75 | 72.43 | 0.165 |
| 37 | Mistral OCR | – | 78.83 | 0.164 | 82.84 | 70.03 | 0.144 |
| 38 | Mineru2-pipeline | – | 75.51 | 0.209 | 76.55 | 70.90 | 0.225 |
| 39 | GPT-4o | – | 75.02 | 0.217 | 79.70 | 67.07 | 0.148 |
| 40 | OCRFlux | 3B | 74.82 | 0.193 | 68.03 | 75.75 | 0.202 |
| 41 | Dolphin | 0.3B | 74.67 | 0.125 | 67.85 | 68.70 | 0.124 |
| 42 | Marker-1.8.2 | – | 71.30 | 0.206 | 76.66 | 57.88 | 0.250 |

Source of the public scores: [OmniDocBench v1.5](https://github.com/opendatalab/OmniDocBench/tree/v1_5).

<details>
<summary>Same benchmark, only models we ran ourselves: AtOCR is 4 of 14</summary>

| # | Model | Size | Overall | Text edit dist. ↓ | Formula CDM | Table TEDS | Reading order ↓ |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | OvisOCR2 | 0.85B | 96.52 | 0.027 | 97.80 | 94.42 | – |
| 2 | OvisOCR3 | 0.85B | 96.46 | 0.028 | 97.62 | 94.58 | – |
| 3 | MinerU2.5-Pro | 1.2B | 95.05 | 0.039 | 95.63 | 93.45 | 0.043 |
| **4** | **AtOCR** | **0.85B** | **94.08** | **0.038** | **96.54** | **89.46** | **0.039** |
| 5 | Unlimited-OCR | 3.3B | 94.05 | 0.046 | 96.11 | 90.67 | 0.051 |
| 6 | dots.mocr | 3.0B | 93.44 | 0.036 | 93.53 | 90.40 | 0.036 |
| 7 | Chandra OCR 2 | 5.3B | 92.17 | 0.065 | 95.05 | 87.99 | 0.067 |
| 8 | Wasabi-30B | 30B | 91.80 | 0.052 | 92.95 | 87.61 | 0.051 |
| 9 | Claude Haiku 5.5 (API) | – | 91.45 | 0.079 | 92.35 | 89.85 | 0.080 |
| 10 | Xiaomi-OCR-0 | 0.87B | 90.25 | 0.061 | 94.36 | 82.47 | 0.080 |
| 11 | PepperOCR-VL | 4.5B | 90.00 | 0.039 | 95.28 | 78.68 | 0.045 |
| 12 | LightOnOCR-3 | 0.85B | 89.49 | 0.093 | 90.83 | 86.99 | 0.087 |
| 13 | BizOnAI-OCR | 8.8B | 87.55 | 0.119 | 92.67 | 81.91 | 0.128 |
| 14 | olmOCR-2-7B | 8.3B | 86.05 | 0.108 | 90.91 | 78.03 | 0.110 |

</details>

### MDPBench

2,720 pages in 17 languages, digital files and photos. AtOCR ran on the public pages only. Its formula score uses the OmniDocBench v1.6 method.

**Public ranking: AtOCR is 4 of 45.**

| # | Model | Overall | Digital | Photo | Latin | Non-Latin | Korean | Private set |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | PaddleOCR-VL-1.8 | 90.8 | 93.3 | 90.1 | 91.0 | 90.7 | 94.2 | 91.8 |
| 2 | Wasabi-30B | 89.1 | 91.6 | 88.2 | 91.0 | 86.8 | 95.0 | 91.7 |
| 3 | OvisOCR3 | 88.8 | 93.1 | 87.4 | 89.5 | 87.9 | 93.8 | 90.6 |
| **4** | **AtOCR** | **88.4** | **91.8** | **87.3** | **88.6** | **88.1** | **94.4** | **–** |
| 5 | gemini-3-pro-preview | 86.4 | 90.4 | 85.1 | 88.4 | 84.1 | 85.5 | 89.8 |
| 6 | U2-OCR | 86.0 | 91.6 | 84.1 | 88.0 | 83.7 | 89.7 | 87.5 |
| 7 | Darwin-180B-RSI | 83.7 | 89.4 | 81.8 | 86.2 | 80.8 | 88.1 | 87.4 |
| 8 | Kimi-K3 | 83.6 | 90.8 | 81.2 | 86.2 | 80.7 | 89.9 | 85.6 |
| 8 | Qwen3.5-397B-A17B | 83.6 | 89.5 | 81.6 | 86.5 | 80.3 | 85.3 | 85.6 |
| 10 | MonkeyOCRv2-B-Parsing | 83.3 | 88.1 | 81.7 | 84.2 | 82.1 | 87.6 | 84.7 |
| 11 | MonkeyOCRv2-S-Parsing | 82.5 | 87.9 | 80.7 | 83.2 | 81.7 | 88.7 | 84.0 |
| 12 | PepperOCR-VL | 82.3 | 87.3 | 80.7 | 85.3 | 78.9 | 92.6 | 85.7 |
| 13 | realocr | 80.9 | 89.5 | 78.0 | 83.6 | 77.8 | 79.9 | 83.1 |
| 14 | Qwen3.8-Flash-Next | 80.5 | 86.9 | 78.4 | 83.4 | 77.3 | 83.2 | 82.9 |
| 14 | dots.mocr | 80.5 | 90.5 | 77.2 | 81.7 | 79.2 | 78.7 | 82.8 |
| 16 | PaddleOCR-VL-1.6 | 80.3 | 88.8 | 77.5 | 82.6 | 77.7 | 89.2 | 83.0 |
| 17 | chandra-ocr-2 | 79.7 | 87.8 | 77.1 | 82.7 | 76.4 | 80.3 | 82.4 |
| 18 | PaddleOCR-VL-1.5 | 78.3 | 87.4 | 75.2 | 81.2 | 74.9 | 86.0 | 80.7 |
| 19 | Mistral-OCR-4.0 | 78.2 | 87.5 | 75.2 | 80.0 | 76.1 | 81.3 | 83.1 |
| 20 | kimi-k2.5 | 77.5 | 85.0 | 75.0 | 81.6 | 72.9 | 70.9 | 81.2 |
| 21 | HunyuanOCR-1.5 | 76.8 | 86.2 | 73.6 | 79.7 | 73.5 | 75.7 | 81.2 |
| 22 | dots.ocr | 76.5 | 88.8 | 72.3 | 79.1 | 73.5 | 68.5 | 79.7 |
| 23 | doubao-seed-2-0-pro-260215 | 74.2 | 78.9 | 72.8 | 75.7 | 72.5 | 74.7 | 79.5 |
| 24 | claude-sonnet-4-6 | 73.1 | 85.0 | 69.3 | 79.2 | 66.2 | 64.3 | 77.6 |
| 25 | MinerU-2.5-Pro-1.2B | 71.0 | 86.2 | 66.1 | 74.6 | 67.0 | 77.6 | 74.3 |
| 26 | olmOCR2 | 70.4 | 79.9 | 67.2 | 76.7 | 63.3 | 70.6 | 76.1 |
| 27 | PaddleOCR-VL | 69.6 | 87.6 | 63.6 | 72.1 | 66.7 | 77.8 | 70.9 |
| 28 | gpt-5.2-2025-12-11 | 68.6 | 85.6 | 63.0 | 75.2 | 61.1 | 65.4 | 74.0 |
| 29 | Qwen3-VL-8B-Instruct | 68.3 | 78.4 | 65.0 | 73.6 | 62.5 | 61.9 | 70.8 |
| 29 | HunyuanOCR | 68.3 | 80.2 | 64.3 | 72.4 | 63.7 | 68.9 | 68.6 |
| 31 | FalconOCR-1.5 | 67.9 | 81.8 | 63.2 | 79.5 | 54.7 | 39.4 | 72.9 |
| 32 | GLM-OCR | 67.3 | 77.9 | 63.7 | 78.7 | 54.3 | 61.2 | 68.8 |
| 33 | Qwen3.5-Instruct-9B | 65.7 | 74.8 | 62.7 | 72.5 | 58.2 | 60.3 | 68.9 |
| 34 | MonkeyOCRv1.5 | 65.0 | 84.3 | 58.6 | 67.4 | 62.4 | 78.9 | 69.0 |
| 35 | Nanonets-OCR2-3B | 64.2 | 79.2 | 59.3 | 71.4 | 56.2 | 54.7 | 67.6 |
| 36 | LightOnOCR-2-1B | 63.9 | 80.2 | 58.5 | 73.7 | 52.8 | 41.9 | 68.1 |
| 37 | Nanonets-OCR-s | 63.7 | 78.8 | 58.7 | 71.3 | 55.0 | 51.2 | 66.6 |
| 38 | FalconOCR | 56.3 | 72.4 | 51.1 | 69.3 | 41.6 | 29.6 | 58.5 |
| 39 | Unlimited-OCR | 54.1 | 78.6 | 46.1 | 57.8 | 49.7 | 57.8 | 58.9 |
| 40 | MonkeyOCR-pro-3B | 52.2 | 68.0 | 47.0 | 65.1 | 37.6 | 60.5 | 53.6 |
| 41 | DeepSeek-OCR | 51.8 | 80.7 | 42.2 | 54.5 | 48.9 | 28.2 | 54.5 |
| 42 | MinerU-2.5-VLM | 46.3 | 61.9 | 40.8 | 63.0 | 27.4 | 14.7 | 48.7 |
| 43 | PP-StructureV3 | 45.4 | 56.2 | 41.7 | 59.8 | 28.9 | 15.4 | 49.6 |
| 44 | InternVL3_5-8B | 42.7 | 59.7 | 37.0 | 53.4 | 30.6 | 30.3 | 45.3 |
| 45 | MinerU-2.5-pipeline | 33.5 | 57.6 | 25.4 | 46.5 | 18.7 | 6.8 | 36.2 |

Source of the public scores: [MDPBench](https://huggingface.co/spaces/Delores-Lin/MDPBench-leaderboard).

<details>
<summary>Same benchmark, only models we ran ourselves: AtOCR is 2 of 5</summary>

| # | Model | Size | Overall | Digital | Photo | Latin | Non-Latin | Korean |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | OvisOCR3 | 0.85B | 88.9 | 92.8 | 87.6 | 89.3 | 88.4 | 95.5 |
| **2** | **AtOCR** | **0.85B** | **88.4** | **91.8** | **87.3** | **88.6** | **88.1** | **94.4** |
| 3 | LightOnOCR-3 | 0.85B | 79.1 | 84.6 | 77.3 | 83.3 | 74.3 | 79.0 |
| 4 | BizOnAI-OCR | 8.8B | 76.0 | 86.1 | 72.9 | 80.0 | 71.5 | 83.9 |
| 5 | OvisOCR2 | 0.85B | 70.4 | 83.4 | 66.1 | 80.3 | 59.1 | 76.4 |

</details>

### olmOCR-Bench

1,403 English PDF pages, about 7,000 pass/fail tests. AtOCR loses most on headers and footers and on old scans.

**Public ranking: AtOCR is 8 of 18.**

| # | Model | Size | Overall | arXiv math | Old scans math | Tables | Old scans | Headers/footers | Multi-column | Tiny text |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Infinity-Parser2-Pro (self-reported) | – | 87.6 | – | – | – | – | – | – | – |
| 2 | Infinity-Parser2-Flash (self-reported) | 2.2B | 86.0 | – | – | – | – | – | – | – |
| 3 | LightOnOCR-2 (self-reported) | 1B | 83.2 | – | – | – | – | – | – | – |
| 4 | Chandra OCR 0.1.0 | – | 83.1 | 82.2 | 80.3 | 88.0 | 50.4 | 90.8 | 81.2 | 92.3 |
| 5 | Infinity-Parser 7B | – | 82.5 | 84.4 | 83.8 | 85.0 | 47.9 | 88.7 | 84.2 | 86.4 |
| 6 | olmOCR v0.4.0 | – | 82.4 | 83.0 | 82.3 | 84.9 | 47.7 | 96.1 | 83.7 | 81.9 |
| 7 | PaddleOCR-VL | – | 80.0 | 85.7 | 71.0 | 84.1 | 37.8 | 97.0 | 79.9 | 85.7 |
| **8** | **AtOCR** | **0.85B** | **79.4** | **85.5** | **75.3** | **85.3** | **38.6** | **77.8** | **82.8** | **91.0** |
| 9 | olmOCR v0.2.0 | – | 78.5 | 78.8 | 77.5 | 71.9 | 45.4 | 94.2 | 78.6 | 81.4 |
| 9 | olmOCR v0.3.0 | – | 78.5 | 78.6 | 79.9 | 72.9 | 43.9 | 95.1 | 77.3 | 81.2 |
| 11 | Marker 1.10.1 | – | 76.1 | 83.8 | 66.8 | 72.9 | 33.5 | 86.6 | 80.0 | 85.7 |
| 12 | olmOCR v0.1.68 | – | 75.8 | 76.3 | 76.0 | 70.2 | 43.2 | 94.1 | 77.5 | 71.9 |
| 13 | DeepSeek-OCR | – | 75.7 | 77.2 | 73.6 | 80.2 | 33.3 | 96.1 | 66.4 | 79.4 |
| 14 | MinerU 2.5.4 | – | 75.2 | 76.6 | 54.6 | 84.9 | 33.7 | 96.6 | 78.2 | 83.5 |
| 15 | olmOCR v0.1.60 | – | 72.8 | 71.4 | 73.1 | 65.6 | 40.5 | 93.2 | 76.6 | 64.9 |
| 16 | Mistral OCR API | – | 72.0 | 77.2 | 67.5 | 60.6 | 29.3 | 93.6 | 71.3 | 77.1 |
| 17 | Nanonets-OCR2-3B | – | 69.5 | 75.4 | 46.1 | 86.8 | 40.9 | 32.1 | 81.9 | 93.0 |
| 18 | olmOCR (first release) | – | 68.2 | 63.3 | 67.5 | 62.3 | 38.6 | 93.4 | 67.6 | 54.8 |

Source of the public scores: [olmOCR-Bench](https://github.com/allenai/olmocr/tree/main/olmocr/bench).

<details>
<summary>Same benchmark, only models we ran ourselves: AtOCR is 11 of 16</summary>

| # | Model | Size | Overall | arXiv math | Old scans math | Tables | Old scans | Headers/footers | Multi-column | Tiny text |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Chandra OCR 2 | 5.3B | 85.5 | 86.8 | 86.9 | 93.0 | 51.5 | 91.5 | 81.5 | 93.7 |
| 2 | Claude Sonnet 5.5 (API) | – | 84.7 | 88.3 | 88.4 | 90.4 | 50.2 | 88.3 | 81.7 | 91.9 |
| 3 | dots.mocr | 3.0B | 84.5 | 86.7 | 81.7 | 89.6 | 48.5 | 91.6 | 84.3 | 94.6 |
| 4 | Claude Haiku 5.5 (API) | – | 83.8 | 87.1 | 83.4 | 88.8 | 49.6 | 89.6 | 80.3 | 93.2 |
| 5 | LightOnOCR-3 | 0.85B | 83.4 | 88.8 | 78.4 | 89.0 | 47.7 | 89.2 | 82.6 | 92.5 |
| 6 | BizOnAI-OCR | 8.8B | 82.9 | 83.5 | 75.3 | 89.9 | 49.6 | 93.0 | 79.6 | 92.8 |
| 7 | MinerU2.5-Pro | 1.2B | 82.7 | 87.3 | 82.1 | 85.9 | 36.9 | 95.4 | 81.6 | 94.1 |
| 8 | Xiaomi-OCR-0 | 0.87B | 82.4 | 87.2 | 78.2 | 83.0 | 45.4 | 96.3 | 80.4 | 89.6 |
| 9 | OvisOCR3 (structured mode, converted) | 0.85B | 82.3 | 89.1 | 73.8 | 87.5 | 39.7 | 93.0 | 84.3 | 91.6 |
| 10 | olmOCR-2-7B | 8.3B | 81.9 | 84.5 | 79.0 | 82.3 | 47.0 | 95.9 | 83.9 | 83.3 |
| **11** | **AtOCR** | **0.85B** | **79.4** | **85.5** | **75.3** | **85.3** | **38.6** | **77.8** | **82.8** | **91.0** |
| 12 | Unlimited-OCR | 3.3B | 79.3 | 85.6 | 72.5 | 81.4 | 35.0 | 92.6 | 80.4 | 87.8 |
| 13 | PepperOCR-VL | 4.5B | 76.0 | 86.4 | 80.6 | 70.0 | 43.7 | 52.8 | 82.2 | 92.8 |
| 14 | Wasabi-30B | 30B | 74.9 | 86.5 | 84.1 | 89.7 | 44.9 | 16.8 | 84.6 | 93.4 |
| 15 | OvisOCR3 (default mode) | 0.85B | 72.6 | 89.4 | 73.4 | 88.3 | 34.8 | 18.4 | 85.2 | 92.3 |
| 16 | OvisOCR2 | 0.85B | 72.5 | 88.8 | 78.4 | 87.2 | 34.0 | 18.4 | 82.6 | 92.3 |

</details>

### CC-OCR (3 document tracks)

Mean of document text, document parsing and table parsing. The public rows are general models from 2024 and 2025, so first place here says little. The Korean column is not part of the mean.

**Public ranking: AtOCR is 1 of 10.**

| # | Model | Mean of 3 | Korean | Document text | Document parsing | Table parsing |
|---:|---|---:|---:|---:|---:|---:|
| **1** | **AtOCR** | **80.58** | **79.64** | **90.73** | **68.38** | **82.64** |
| 2 | InternVL3-78B | 76.87 | 60.03 | 87.70 | 69.44 | 73.46 |
| 3 | Qwen2.5-VL-72B | 76.40 | 85.36 | 92.21 | 60.49 | 76.49 |
| 4 | Gemini-1.5-Pro | 75.07 | 80.01 | 90.09 | 67.18 | 67.93 |
| 5 | Qwen2-VL-72B | 68.02 | 69.13 | 85.15 | 64.86 | 54.05 |
| 6 | GPT-4o | 65.87 | 74.20 | 81.49 | 55.89 | 60.23 |
| 7 | Llama-4-maverick | 62.95 | 68.40 | 82.18 | 47.24 | 59.43 |
| 8 | Claude-3.5-Sonnet | 61.27 | 58.72 | 84.50 | 41.41 | 57.90 |
| 9 | GOT | 53.44 | 27.53 | 70.98 | 65.30 | 24.04 |
| 10 | InternVL2-76B | 52.60 | 31.58 | 80.54 | 31.48 | 45.79 |

Source of the public scores: [CC-OCR](https://arxiv.org/abs/2412.02210).

<details>
<summary>Same benchmark, only models we ran ourselves: AtOCR is 4 of 15</summary>

| # | Model | Size | Mean of 3 | Korean | Document text | Document parsing | Table parsing |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Claude Sonnet 5.5 (API) | – | 88.44 | 86.59 | 91.90 | 83.29 | 90.13 |
| 2 | Claude Haiku 5.5 (API) | – | 86.80 | 85.69 | 90.80 | 80.19 | 89.40 |
| 3 | OvisOCR3 | 0.85B | 81.62 | 80.27 | 90.40 | 68.21 | 86.24 |
| **4** | **AtOCR** | **0.85B** | **80.58** | **79.64** | **90.73** | **68.38** | **82.64** |
| 5 | Xiaomi-OCR-0 | 0.87B | 79.81 | 47.76 | 87.90 | 67.53 | 84.00 |
| 6 | OvisOCR2 | 0.85B | 79.43 | 69.50 | 88.40 | 67.90 | 82.00 |
| 7 | MinerU2.5-Pro | 1.2B | 76.51 | 61.86 | 82.80 | 68.56 | 78.18 |
| 8 | Wasabi-30B | 30B | 76.16 | 81.44 | 87.17 | 66.44 | 74.87 |
| 9 | dots.mocr | 3.0B | 75.94 | 51.02 | 87.74 | 67.08 | 73.00 |
| 10 | olmOCR-2-7B | 8.3B | 74.95 | 77.39 | 89.88 | 68.13 | 66.83 |
| 11 | Chandra OCR 2 | 5.3B | 74.70 | 47.22 | 86.23 | 64.76 | 73.11 |
| 12 | BizOnAI-OCR | 8.8B | 73.86 | 56.55 | 87.28 | 64.92 | 69.39 |
| 13 | LightOnOCR-3 | 0.85B | 73.82 | 65.78 | 84.07 | 65.90 | 71.48 |
| 14 | Unlimited-OCR | 3.3B | 72.03 | 39.05 | 80.08 | 68.34 | 67.66 |
| 15 | PepperOCR-VL | 4.5B | 69.59 | 81.79 | 89.84 | 64.17 | 54.77 |

</details>

### CORD receipts (CC-OCR)

100 receipt photos, CC-OCR F1. With 100 images, a gap of about one point is not a real difference.

**Public ranking: AtOCR is 5 of 17.**

| # | Model | F1 |
|---:|---|---:|
| 1 | Gemini-1.5-Pro | 94.77 |
| 2 | Qwen2.5-VL-72B | 93.53 |
| 3 | Claude-3.5-Sonnet | 92.32 |
| 4 | Llama-4-maverick | 92.19 |
| **5** | **AtOCR** | **91.94** |
| 6 | GoogleOCR-API | 90.60 |
| 7 | KOSMOS-2.5 | 90.56 |
| 8 | InternVL3-78B | 89.43 |
| 9 | Qwen2-VL-72B | 88.91 |
| 10 | GPT-4o | 86.46 |
| 11 | InternVL2-76B | 82.14 |
| 12 | PaddleOCR | 81.10 |
| 13 | TextMonkey | 79.76 |
| 14 | Florence | 79.35 |
| 15 | Phi-4-MM | 77.65 |
| 16 | Cambrian-34B | 68.03 |
| 17 | GOT | 66.98 |

Source of the public scores: [CORD receipts](https://arxiv.org/abs/2412.02210).

<details>
<summary>Same benchmark, only models we ran ourselves: AtOCR is 5 of 15</summary>

| # | Model | Size | F1 |
|---:|---|---:|---:|
| 1 | olmOCR-2-7B | 8.3B | 95.07 |
| 2 | Xiaomi-OCR-0 | 0.87B | 94.74 |
| 3 | Claude Haiku 5.5 (API) | – | 93.38 |
| 4 | Claude Sonnet 5.5 (API) | – | 92.49 |
| **5** | **AtOCR** | **0.85B** | **91.94** |
| 6 | OvisOCR3 | 0.85B | 91.66 |
| 7 | Wasabi-30B | 30B | 89.71 |
| 8 | PepperOCR-VL | 4.5B | 89.50 |
| 9 | LightOnOCR-3 | 0.85B | 89.47 |
| 10 | dots.mocr | 3.0B | 89.29 |
| 11 | MinerU2.5-Pro | 1.2B | 89.16 |
| 12 | OvisOCR2 | 0.85B | 88.06 |
| 13 | BizOnAI-OCR | 8.8B | 87.99 |
| 14 | Unlimited-OCR | 3.3B | 80.27 |
| 15 | Chandra OCR 2 | 5.3B | 79.51 |

</details>

### KDoc-OCRBench-V2 (Korean)

849 pages of Korean public documents, 56,000 tests on text and table cells. AtOCR is scored after removing the parts it tags as page header or footer. The raw output scores 60.64.

**Public ranking: AtOCR is 2 of 6.**

| # | Model | Overall | Baseline | Headers/footers | Text | Tables |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BizOnAI-OCR | 82.30 | 98.60 | 94.70 | 77.90 | 58.10 |
| **2** | **AtOCR** | **77.93** | **95.17** | **83.33** | **83.69** | **49.52** |
| 3 | PaddleOCR-VL | 77.70 | 100.00 | 95.60 | 66.20 | 48.90 |
| 4 | DeepSeek OCR | 76.70 | 99.90 | 95.80 | 64.50 | 46.60 |
| 5 | olmOCR v0.2.0 | 76.30 | 99.90 | 95.20 | 65.00 | 44.90 |
| 6 | GLM OCR | 61.70 | 99.20 | 97.40 | 20.00 | 30.00 |

Source of the public scores: [KDoc-OCRBench-V2](https://huggingface.co/datasets/ONTHEIT/KDoc-OCRBench-V2).

<details>
<summary>Same benchmark, only models we ran ourselves: AtOCR is 5 of 14</summary>

| # | Model | Size | Overall | Baseline | Headers/footers | Text | Tables |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Claude Haiku 5.5 (API) | – | 82.58 | 95.41 | 95.33 | 82.93 | 56.68 |
| 2 | Chandra OCR 2 | 5.3B | 80.30 | 95.17 | 95.96 | 80.03 | 50.06 |
| 3 | dots.mocr | 3.0B | 78.44 | 85.87 | 95.71 | 81.62 | 50.55 |
| 4 | BizOnAI-OCR | 8.8B | 78.03 | 96.23 | 94.82 | 77.60 | 43.47 |
| **5** | **AtOCR** | **0.85B** | **77.93** | **95.17** | **83.33** | **83.69** | **49.52** |
| 6 | MinerU2.5-Pro | 1.2B | 75.99 | 90.69 | 96.46 | 73.16 | 43.63 |
| 7 | olmOCR-2-7B | 8.3B | 74.35 | 95.29 | 94.95 | 68.36 | 38.82 |
| 8 | LightOnOCR-3 | 0.85B | 72.40 | 94.58 | 92.17 | 60.70 | 42.16 |
| 9 | PepperOCR-VL | 4.5B | 72.17 | 90.69 | 92.80 | 76.45 | 28.75 |
| 10 | Unlimited-OCR | 3.3B | 69.42 | 83.98 | 96.59 | 62.51 | 34.61 |
| 11 | OvisOCR3 (headers and footers kept) | 0.85B | 58.83 | 92.93 | 5.81 | 85.61 | 50.96 |
| 12 | Wasabi-30B | 30B | 58.46 | 92.34 | 11.11 | 83.12 | 47.29 |
| 13 | OvisOCR2 | 0.85B | 32.69 | 15.31 | 39.27 | 43.50 | 32.67 |
| 14 | Xiaomi-OCR-0 | 0.87B | 31.11 | 4.00 | 98.61 | 6.79 | 15.02 |

</details>

### KoOCR-Bench v1.2 (Korean)

604 pages: gazettes, statistics, reports, exam papers. Scale 0 to 1. AtOCR prints no text boxes, so the box part (weight 0.08) is 0.

**Public ranking: AtOCR is 7 of 11.**

| # | Model | Total | Gazette tables | Statistics | KDI text | Tables | User documents | Boxes | Exam |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | mistral-ocr | 0.773 | 0.920 | 0.767 | 0.904 | 0.637 | 0.520 | 0.917 | 0.734 |
| 2 | schift-ocr | 0.755 | 0.903 | 0.727 | 0.902 | 0.657 | 0.453 | 0.944 | 0.688 |
| 3 | mineru-4 (advanced) | 0.752 | 0.897 | 0.704 | 0.937 | 0.640 | 0.413 | 0.941 | 0.722 |
| 4 | paddleocr-vl-1.6 | 0.748 | 0.882 | 0.740 | 0.864 | 0.623 | 0.480 | 0.858 | 0.722 |
| 5 | unlimited-ocr (base) | 0.745 | 0.853 | 0.741 | 0.901 | 0.625 | 0.470 | 0.963 | 0.702 |
| 6 | gemini-3.1-flash-lite | 0.736 | 0.891 | 0.756 | 0.897 | 0.585 | 0.528 | 0.852 | 0.448 |
| **7** | **AtOCR** | **0.684** | **0.917** | **0.750** | **0.904** | **0.623** | **0.487** | **0.000** | **0.706** |
| 8 | clova-ocr | 0.660 | 0.834 | 0.721 | 0.905 | 0.643 | 0.359 | 1.000 | 0.154 |
| 9 | deepseek-ocr | 0.612 | 0.657 | 0.651 | 0.827 | 0.553 | 0.472 | 0.466 | 0.582 |
| 10 | gemini-3.5-flash-lite | 0.591 | 0.594 | 0.559 | 0.787 | 0.501 | 0.376 | 0.841 | 0.340 |
| 11 | google-vision | 0.415 | 0.670 | 0.000 | 0.906 | 0.000 | 0.406 | 0.765 | 0.520 |

Source of the public scores: [KoOCR-Bench v1.2](https://huggingface.co/datasets/schift-io/KoOCR-Bench).

<details>
<summary>Same benchmark, only models we ran ourselves: AtOCR is 11 of 16</summary>

| # | Model | Size | Total | Gazette tables | Statistics | KDI text | Tables | User documents | Boxes | Exam |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Claude Sonnet 5.5 (API) | – | 0.789 | 0.936 | 0.774 | 0.905 | 0.645 | 0.551 | 0.982 | 0.724 |
| 2 | OvisOCR3 (structured mode, converted) | 0.85B | 0.775 | 0.932 | 0.746 | 0.903 | 0.619 | 0.520 | 1.000 | 0.716 |
| 3 | MinerU2.5-Pro | 1.2B | 0.772 | 0.914 | 0.768 | 0.903 | 0.640 | 0.490 | 0.962 | 0.727 |
| 4 | Chandra OCR 2 | 5.3B | 0.765 | 0.929 | 0.751 | 0.899 | 0.621 | 0.512 | 0.852 | 0.744 |
| 5 | dots.mocr | 3.0B | 0.759 | 0.921 | 0.736 | 0.901 | 0.585 | 0.510 | 0.947 | 0.733 |
| 6 | LightOnOCR-3 | 0.85B | 0.745 | 0.896 | 0.744 | 0.899 | 0.580 | 0.499 | 0.905 | 0.719 |
| 7 | Unlimited-OCR | 3.3B | 0.743 | 0.840 | 0.729 | 0.901 | 0.625 | 0.478 | 0.964 | 0.706 |
| 8 | BizOnAI-OCR | 8.8B | 0.739 | 0.903 | 0.704 | 0.901 | 0.554 | 0.508 | 0.885 | 0.696 |
| 9 | Claude Haiku 5.5 (API) | – | 0.717 | 0.902 | 0.740 | 0.906 | 0.563 | 0.580 | 0.678 | 0.669 |
| 10 | OvisOCR3 | 0.85B | 0.690 | 0.932 | 0.764 | 0.903 | 0.615 | 0.519 | 0.000 | 0.736 |
| **11** | **AtOCR** | **0.85B** | **0.684** | **0.917** | **0.750** | **0.904** | **0.623** | **0.487** | **0.000** | **0.706** |
| 12 | OvisOCR2 | 0.85B | 0.664 | 0.903 | 0.754 | 0.859 | 0.633 | 0.454 | 0.000 | 0.671 |
| 13 | Wasabi-30B | 30B | 0.639 | 0.906 | 0.736 | 0.902 | 0.619 | 0.497 | 0.000 | 0.701 |
| 14 | PepperOCR-VL | 4.5B | 0.619 | 0.796 | 0.579 | 0.929 | 0.518 | 0.485 | 0.000 | 0.787 |
| 15 | olmOCR-2-7B | 8.3B | 0.608 | 0.830 | 0.680 | 0.944 | 0.517 | 0.497 | 0.000 | 0.680 |
| 16 | Xiaomi-OCR-0 | 0.87B | 0.536 | 0.744 | 0.680 | 0.666 | 0.543 | 0.309 | 0.000 | 0.537 |

</details>

### KoOCR-Bench v2.0c (Korean)

Korean documents, handwriting, filings, drug labels, patents. Scale 0 to 1. Official rows use 1,070 pages including private ones, AtOCR the 877 public pages. AtOCR is weak on handwriting.

**Public ranking: AtOCR is 10 of 21.**

| # | Model | Total | Tables | Text | Handwriting | Reading order | Table shape | Table text |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Claude Opus 5.5 (claude-opus-5-5, API) | 0.924 | 0.920 | 0.901 | 0.948 | 0.941 | 0.900 | 0.902 |
| 2 | Schift OCR 2 (API) | 0.919 | 0.920 | 0.906 | 0.927 | 0.932 | 0.910 | 0.908 |
| 3 | OpenAI Codex (gpt-6-sol, API) | 0.918 | 0.913 | 0.897 | 0.945 | 0.934 | 0.895 | 0.889 |
| 3 | Google Gemini 4 Hydrogen (gemini-4-hydrogen, thinking low) | 0.918 | 0.911 | 0.893 | 0.954 | 0.933 | 0.893 | 0.893 |
| 5 | Upstage Document Parse (standard) | 0.868 | 0.856 | 0.838 | 0.901 | 0.918 | 0.859 | 0.827 |
| 6 | Upstage Document Parse (enhanced) | 0.865 | 0.905 | 0.761 | 0.836 | 0.928 | 0.894 | 0.891 |
| 7 | PaddleOCR-VL-1.8 | 0.864 | 0.881 | 0.817 | 0.811 | 0.978 | 0.872 | 0.853 |
| 8 | Schift OCR 1 beta | 0.862 | 0.862 | 0.869 | 0.823 | 0.928 | 0.873 | 0.842 |
| 9 | chandra-ocr-2 | 0.860 | 0.886 | 0.804 | 0.816 | 0.933 | 0.870 | 0.850 |
| **10** | **AtOCR** | **0.859** | **0.871** | **0.865** | **0.786** | **0.930** | **0.858** | **0.826** |
| 11 | NAVER CLOVA OCR (General + table extraction, API) | 0.853 | 0.874 | 0.736 | 0.943 | 0.800 | 0.884 | 0.875 |
| 12 | Qwen3.8-27B-FP8 | 0.852 | 0.883 | 0.862 | 0.724 | 0.931 | 0.868 | 0.850 |
| 13 | PaddleOCR-VL-1.6 | 0.851 | 0.879 | 0.814 | 0.755 | 0.976 | 0.872 | 0.864 |
| 14 | OCRia-1 | 0.841 | 0.889 | 0.801 | 0.718 | 0.929 | 0.874 | 0.853 |
| 15 | KDL-Frontier-Parser-nano-v2 (official 2-stage pipeline) | 0.819 | 0.896 | 0.812 | 0.580 | 0.921 | 0.885 | 0.873 |
| 16 | PepperOCR-VL | 0.810 | 0.751 | 0.849 | 0.836 | 0.976 | 0.726 | 0.673 |
| 17 | LightOnOCR-3-0.8B | 0.776 | 0.848 | 0.861 | 0.435 | 0.928 | 0.845 | 0.795 |
| 18 | MinerU 2.5 (local pipeline) | 0.758 | 0.804 | 0.810 | 0.478 | 0.984 | 0.759 | 0.750 |
| 19 | InternVL3_5-38B | 0.753 | 0.753 | 0.688 | 0.738 | 0.910 | 0.797 | 0.704 |
| 20 | Mistral-Small-3.2-24B-Instruct-2506 | 0.696 | 0.756 | 0.676 | 0.435 | 0.962 | 0.772 | 0.678 |
| 21 | gemma-4-26B-A4B-it | 0.689 | 0.686 | 0.612 | 0.656 | 0.919 | 0.753 | 0.612 |

Source of the public scores: [KoOCR-Bench v2.0c](https://huggingface.co/datasets/schift-io/KoOCR-Bench-v2).

<details>
<summary>Same benchmark, only models we ran ourselves: AtOCR is 2 of 2</summary>

| # | Model | Size | Total | Tables | Text | Handwriting | Reading order | Table shape | Table text |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | OvisOCR3 | 0.85B | 0.871 | 0.889 | 0.870 | 0.795 | 0.929 | 0.872 | 0.849 |
| **2** | **AtOCR** | **0.85B** | **0.859** | **0.871** | **0.865** | **0.786** | **0.930** | **0.858** | **0.826** |

</details>

### NVIDIA OCR-Synthetic (Korean)

1,000 synthetic Korean images, ranked by edit distance. The public rows do not say which images or text rules they used: Nemotron OCR v2 reports 0.047 and scores 0.261 in our run.

**Public ranking: AtOCR is 3 of 6.**

| # | Model | Edit distance ↓ | Character F1 | Pages with stray Hanja ↓ |
|---:|---|---:|---:|---:|
| 1 | Nemotron OCR v2 (multilingual) | 0.047 | – | – |
| 2 | PaddleOCR (Korean model) | 0.133 | – | – |
| **3** | **AtOCR** | **0.362** | **86.9** | **22** |
| 4 | OpenOCR (server) | 0.837 | – | – |
| 5 | Nemotron OCR v1 | 0.923 | – | – |
| 6 | PaddleOCR (base) | 0.943 | – | – |

Source of the public scores: [NVIDIA OCR-Synthetic](https://huggingface.co/nvidia/nemotron-ocr-v2).

<details>
<summary>Same benchmark, only models we ran ourselves: AtOCR is 7 of 15</summary>

| # | Model | Size | Edit distance ↓ | Character F1 | Pages with stray Hanja ↓ |
|---:|---|---:|---:|---:|---:|
| 1 | Nemotron OCR v2 | 84M | 0.261 | 95.2 | 1 |
| 2 | olmOCR-2-7B | 8.3B | 0.297 | 91.2 | 2 |
| 3 | Claude Haiku 5.5 (API) | – | 0.330 | 89.9 | 3 |
| 4 | BizOnAI-OCR | 8.8B | 0.338 | 89.4 | 7 |
| 5 | dots.mocr | 3.0B | 0.352 | 87.5 | 260 |
| 6 | PepperOCR-VL | 4.5B | 0.358 | 88.2 | 19 |
| **7** | **AtOCR** | **0.85B** | **0.362** | **86.9** | **22** |
| 8 | Chandra OCR 2 | 5.3B | 0.369 | 87.3 | 3 |
| 9 | OvisOCR3 | 0.85B | 0.375 | 85.0 | 12 |
| 10 | MinerU2.5-Pro | 1.2B | 0.381 | 83.2 | 212 |
| 11 | Wasabi-30B | 30B | 0.383 | 85.7 | 26 |
| 12 | LightOnOCR-3 | 0.85B | 0.470 | 74.4 | 9 |
| 13 | Unlimited-OCR | 3.3B | 0.475 | 70.3 | 170 |
| 14 | OvisOCR2 | 0.85B | 0.524 | 68.4 | 581 |
| 15 | Xiaomi-OCR-0 | 0.87B | 0.622 | 55.5 | 820 |

</details>

### KO-OCRAG (Korean)

Text and picture descriptions of Korean documents, half of the score each. For reference only. AtOCR was scored on the 10 public pages, official rows also use private documents. AtOCR does not use the caption format this test expects, so that half is 0.

**Public ranking: AtOCR is 12 of 18.**

| # | Model | Overall | 1−WER | 1−CER | Caption SBERT | Caption ROUGE-1 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Gemini-2.5-pro | 65.31 | 76.42 | 85.13 | 74.66 | 25.03 |
| 2 | Gemini-3-pro | 64.17 | 74.31 | 83.29 | 75.23 | 23.78 |
| 3 | Gemini-2.5-flash | 62.30 | 68.71 | 77.97 | 77.86 | 24.67 |
| 4 | Qwen3-VL-8B-Instruct | 56.26 | 69.38 | 78.93 | 58.84 | 17.88 |
| 5 | Qwen3-VL-4B-Instruct | 50.21 | 65.72 | 76.26 | 51.14 | 7.72 |
| 6 | Ovis2.5-9B | 41.23 | 57.32 | 66.41 | 36.15 | 5.03 |
| 7 | VARCO-VISION-2.0-14B-HF | 35.44 | 54.18 | 66.19 | 18.71 | 2.71 |
| 8 | Qwen2.5-VL-32B-Instruct | 33.36 | 48.29 | 45.27 | 44.80 | 9.10 |
| 9 | Qwen2.5-VL-7B-Instruct | 30.63 | 54.53 | 59.74 | 6.20 | 2.05 |
| 10 | Ovis2.5-2B | 28.19 | 48.56 | 57.08 | 5.80 | 1.33 |
| 11 | Ovis2-16B | 26.69 | 32.80 | 49.13 | 19.48 | 5.36 |
| **12** | **AtOCR** | **26.50** | **48.28** | **57.72** | **0.00** | **0.00** |
| 13 | Gukbap-Ovis2-16B | 26.35 | 29.90 | 47.36 | 24.59 | 3.55 |
| 14 | Ovis2-34B | 22.75 | 15.90 | 34.28 | 34.28 | 6.52 |
| 15 | VARCO-VISION-14B-HF | 14.66 | 20.21 | 34.59 | 3.13 | 0.71 |
| 16 | Gemma-3-27b-it | 3.63 | 4.11 | 10.43 | 0.00 | 0.00 |
| 17 | Gemma-3-12b-it | 0.50 | 0.17 | 1.82 | 0.00 | 0.00 |
| 18 | Bllossom-AICA-5B | 0.14 | 0.11 | 0.46 | 0.00 | 0.00 |

Source of the public scores: [KO-OCRAG](https://github.com/Marker-Inc-Korea/KO-VLM-Benchmark).

<details>
<summary>Same benchmark, only models we ran ourselves: AtOCR is 10 of 13</summary>

| # | Model | Size | Overall | 1−WER | 1−CER | Caption SBERT | Caption ROUGE-1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Claude Haiku 5.5 (API) | – | 68.98 | 58.27 | 71.98 | 90.60 | 55.08 |
| 2 | Chandra OCR 2 | 5.3B | 44.42 | 41.57 | 53.81 | 56.46 | 25.83 |
| 3 | BizOnAI-OCR | 8.8B | 42.26 | 46.27 | 58.10 | 43.84 | 20.83 |
| 4 | olmOCR-2-7B | 8.3B | 34.64 | 58.43 | 69.77 | 10.36 | 0.00 |
| 5 | OvisOCR3 | 0.85B | 32.58 | 59.69 | 70.63 | 0.00 | 0.00 |
| 6 | Wasabi-30B | 30B | 31.96 | 57.99 | 69.87 | 0.00 | 0.00 |
| 7 | MinerU2.5-Pro | 1.2B | 30.60 | 54.10 | 68.28 | 0.00 | 0.00 |
| 8 | PepperOCR-VL | 4.5B | 29.82 | 48.99 | 55.15 | 15.13 | 0.00 |
| 9 | Unlimited-OCR | 3.3B | 28.26 | 50.80 | 62.25 | 0.00 | 0.00 |
| **10** | **AtOCR** | **0.85B** | **26.50** | **48.28** | **57.72** | **0.00** | **0.00** |
| 11 | dots.mocr | 3.0B | 23.69 | 43.60 | 51.16 | 0.00 | 0.00 |
| 12 | LightOnOCR-3 | 0.85B | 20.55 | 36.62 | 45.60 | 0.00 | 0.00 |
| 13 | Xiaomi-OCR-0 | 0.87B | 16.40 | 17.75 | 47.85 | 0.00 | 0.00 |

</details>

### InduOCRBench, OCR

570 hard industrial documents: tables across pages, very wide tables, watermarks. AtOCR was scored on 569 documents, because the scorer timed out on one.

**Public ranking: AtOCR is 7 of 16.**

| # | Model | Size | Overall | Text | Formula CDM | Table TEDS | Reading order |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | PaddleOCR-VL-1.5 | 0.9B | 79.01 | 88.33 | 75.30 | 73.41 | 85.30 |
| 2 | PaddleOCR-VL | 0.9B | 78.24 | 88.10 | 74.60 | 72.03 | 85.60 |
| 3 | Logics-Parsing-v2 | 4B | 75.71 | 84.94 | 72.30 | 69.90 | 88.90 |
| 4 | Gemini-2.5 Pro | – | 74.53 | 83.10 | 77.20 | 63.29 | 81.10 |
| 5 | MinerU2.5-Pro | 1.2B | 74.47 | 81.63 | 75.80 | 65.99 | 79.10 |
| 6 | FireRed-OCR | 2B | 74.09 | 87.90 | 72.40 | 61.98 | 85.80 |
| **7** | **AtOCR** | **0.85B** | **73.73** | **84.19** | **72.78** | **64.23** | **85.69** |
| 8 | MinerU2.5 | 1.2B | 72.50 | 81.80 | 75.40 | 60.31 | 84.40 |
| 9 | Qwen3-VL-235B | 235B | 70.91 | 83.30 | 74.80 | 54.63 | 82.10 |
| 10 | GLM-OCR | 0.9B | 68.64 | 63.18 | 72.10 | 70.64 | 77.20 |
| 11 | hunyuan-ocr | 0.9B | 68.08 | 86.10 | 65.60 | 52.53 | 85.70 |
| 12 | Mineru2-pipeline | – | 66.54 | 80.10 | 63.20 | 56.32 | 81.30 |
| 13 | deepseek-ocr | 1.2B | 61.46 | 75.50 | 61.80 | 47.07 | 81.80 |
| 14 | PP-StructureV3 | – | 60.32 | 78.20 | 53.70 | 49.07 | 79.10 |
| 15 | Ovis2.6-30B-A3B | 30B | 59.34 | 60.20 | 65.80 | 52.03 | 64.40 |
| 16 | GPT-4o | – | 52.01 | 60.80 | 58.10 | 37.15 | 70.00 |

Source of the public scores: [InduOCRBench](https://huggingface.co/datasets/qihoo360/InduOCRBench).

<details>
<summary>Same benchmark, only models we ran ourselves: AtOCR is 2 of 2</summary>

| # | Model | Size | Overall | Text | Formula CDM | Table TEDS | Reading order |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | OvisOCR3 | 0.85B | 74.16 | 81.53 | 71.85 | 69.11 | 86.52 |
| **2** | **AtOCR** | **0.85B** | **73.73** | **84.19** | **72.78** | **64.23** | **85.69** |

</details>

### OHR-Bench, retrieval (RAG)

8,498 questions. How much of the evidence is in the top 2 search results. AtOCR tables were converted to a search-friendly form and the official rows were not, which favours AtOCR.

**Public ranking: AtOCR is 1 of 11.**

| # | Model | Overall | Text | Tables | Formulas | Charts | Reading order |
|---:|---|---:|---:|---:|---:|---:|---:|
|  | Perfect text (ceiling) | 70.4 | 81.6 | 69.8 | 75.2 | 70.3 | 9.8 |
| **1** | **AtOCR** | **62.3** | **75.1** | **65.0** | **58.3** | **55.0** | **6.5** |
| 2 | Azure | 60.6 | 78.0 | 59.4 | 55.2 | 45.2 | 5.8 |
| 3 | Qwen2.5-VL-72B | 59.6 | 75.1 | 60.0 | 60.0 | 38.2 | 5.3 |
| 4 | Nanonets-OCR-s | 58.3 | 71.8 | 59.8 | 57.4 | 43.7 | 4.4 |
| 5 | Marker-1.2.3 | 57.0 | 75.5 | 58.2 | 55.5 | 20.0 | 5.9 |
| 6 | olmOCR-7B-0225-preview | 56.6 | 72.5 | 58.4 | 55.4 | 24.8 | 5.0 |
| 7 | InternVL2.5-78B | 56.2 | 68.6 | 57.9 | 55.6 | 45.1 | 2.7 |
| 8 | MonkeyOCR | 55.9 | 74.6 | 56.5 | 55.5 | 16.5 | 5.7 |
| 9 | MinerU-0.9.3 | 50.5 | 68.1 | 48.6 | 51.3 | 16.5 | 5.9 |
| 10 | GOT | 45.8 | 62.5 | 41.1 | 49.0 | 17.4 | 3.7 |
| 11 | Nougat | 41.2 | 59.5 | 32.8 | 44.3 | 11.3 | 4.4 |

Source of the public scores: [OHR-Bench](https://github.com/opendatalab/OHR-Bench).

<details>
<summary>Same benchmark, only models we ran ourselves: AtOCR is 4 of 8</summary>

| # | Model | Size | Overall | Text | Tables | Formulas | Charts | Reading order |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
|  | Perfect text (ceiling) | – | 70.4 | 81.6 | 69.8 | 75.2 | 70.3 | 9.8 |
| 1 | Chandra OCR 2 | 5.3B | 62.7 | 74.5 | 64.9 | 59.3 | 61.3 | 5.3 |
| 2 | Claude Haiku 5.5 (API) | – | 62.6 | 75.0 | 65.5 | 58.3 | 56.6 | 5.8 |
| 3 | Claude Sonnet 5.5 (API) | – | 62.5 | 75.6 | 64.8 | 58.2 | 55.3 | 5.4 |
| **4** | **AtOCR** | **0.85B** | **62.3** | **75.1** | **65.0** | **58.3** | **55.0** | **6.5** |
| 5 | BizOnAI-OCR | 8.8B | 61.4 | 74.3 | 64.1 | 59.0 | 50.5 | 5.4 |
| 6 | OvisOCR3 | 0.85B | 59.9 | 75.1 | 65.9 | 59.9 | 22.3 | 6.6 |
| 7 | dots.mocr | 3.0B | 59.6 | 75.4 | 65.8 | 59.0 | 19.7 | 6.5 |
| 8 | OvisOCR2 | 0.85B | 59.5 | 74.8 | 64.7 | – | 23.8 | – |

</details>

### OHR-Bench, answers (RAG)

Score of the final answer after search and generation. Same table conversion as above. The perfect-text ceiling is 36.0 in the official table and 37.4 in our setup, so 1.4 points can come from the setup.

**Public ranking: AtOCR is 1 of 11.**

| # | Model | End to end | Generation only | Text | Tables | Formulas | Charts | End to end, Llama 3.1 | Generation, Llama 3.1 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
|  | Perfect text (ceiling), official | 36.0 | 43.8 | 44.9 | 34.6 | 28.0 | 32.9 | – | – |
| **1** | **AtOCR** | **35.9** | **42.7** | **44.5** | **33.1** | **26.4** | **24.8** | **36.2** | **42.4** |
| 2 | Qwen2.5-VL-72B | 31.1 | 37.5 | 40.6 | 31.1 | 26.1 | 19.0 | – | – |
| 3 | MinerU-0.9.3 | 29.9 | 36.6 | 41.4 | 28.5 | 23.0 | 9.3 | – | – |
| 4 | InternVL2.5-78B | 29.6 | 35.8 | 38.2 | 31.0 | 23.3 | 22.9 | – | – |
| 4 | olmOCR-7B-0225-preview | 29.6 | 36.0 | 40.6 | 30.3 | 23.7 | 12.8 | – | – |
| 6 | Marker-1.2.3 | 29.4 | 35.9 | 40.1 | 28.1 | 22.3 | 10.0 | – | – |
| 7 | Azure | 28.9 | 35.0 | 37.5 | 28.1 | 22.6 | 15.1 | – | – |
| 8 | Nanonets-OCR-s | 27.2 | 32.4 | 34.9 | 27.6 | 22.7 | 18.6 | – | – |
| 9 | MonkeyOCR | 26.7 | 32.8 | 35.4 | 27.3 | 20.7 | 6.5 | – | – |
| 10 | GOT | 24.5 | 27.8 | 35.3 | 22.9 | 20.1 | 8.2 | – | – |
| 11 | Nougat | 14.5 | 25.5 | 33.5 | 18.4 | 19.4 | 5.8 | – | – |

Source of the public scores: [OHR-Bench](https://github.com/opendatalab/OHR-Bench).

<details>
<summary>Same benchmark, only models we ran ourselves: AtOCR is 1 of 2</summary>

| # | Model | Size | End to end | Generation only | Text | Tables | Formulas | Charts | End to end, Llama 3.1 | Generation, Llama 3.1 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|  | Perfect text (ceiling), our setup | – | 37.4 | 45.0 | 46.0 | 32.8 | 26.5 | 31.0 | 38.1 | 45.2 |
| **1** | **AtOCR** | **0.85B** | **35.9** | **42.7** | **44.5** | **33.1** | **26.4** | **24.8** | **36.2** | **42.4** |
| 2 | OvisOCR3 | 0.85B | 34.3 | 40.4 | 43.9 | 34.0 | 26.4 | 9.1 | 34.6 | 40.2 |

</details>

### KoOHR-lite (Korean RAG, ours)

303 questions on Korean documents. Share with the answer in the top 2 results. Our own test, so there is no public ranking.

**Our own runs: AtOCR is 4 of 17.**

| # | Model | Size | Answer found | Evidence match | Page found |
|---:|---|---:|---:|---:|---:|
|  | Perfect text (ceiling) | – | 91.80 | 96.20 | – |
| 1 | Claude Sonnet 5.5 (API) | – | 90.10 | 95.71 | 97.36 |
| 2 | Claude Haiku 5.5 (API) | – | 88.12 | 95.10 | 96.70 |
| 2 | Wasabi-30B | 30B | 88.12 | 95.13 | 95.71 |
| **4** | **AtOCR** | **0.85B** | **86.14** | **95.13** | **96.37** |
| 5 | BizOnAI-OCR | 8.8B | 84.16 | 94.80 | 96.37 |
| 6 | OvisOCR3 | 0.85B | 83.83 | 94.62 | 96.04 |
| 7 | dots.mocr | 3.0B | 83.50 | 94.40 | 96.37 |
| 8 | MinerU2.5-Pro | 1.2B | 82.51 | 94.64 | 96.04 |
| 9 | olmOCR-2-7B | 8.3B | 82.18 | 94.07 | 96.04 |
| 10 | Chandra OCR 2 | 5.3B | 81.52 | 94.11 | 96.70 |
| 11 | PaddleOCR-VL-1.6 | 0.96B | 81.20 | 94.60 | – |
| 12 | PepperOCR-VL | 4.5B | 80.53 | 93.90 | 95.05 |
| 13 | Unlimited-OCR | 3.3B | 78.22 | 93.44 | 94.72 |
| 14 | LightOnOCR-3 | 0.85B | 74.26 | 91.22 | 94.39 |
| 15 | Nemotron OCR v2 | 84M | 72.61 | 91.63 | 95.38 |
| 16 | OvisOCR2 | 0.85B | 66.70 | 90.90 | – |
| 17 | Xiaomi-OCR-0 | 0.87B | 29.37 | 69.48 | 78.22 |

All rows are our own runs.

### Allganize RAG (Korean)

Correct answers on Korean finance, public, medical, legal and commerce documents. The public ranking compares RAG products, not OCR models. The gap to OvisOCR3 (−0.17) is inside the error range.

**Our own runs: AtOCR is 2 of 3.**

| # | Model | Size | Correct | Paragraphs | Tables | Text | Images |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | OvisOCR3 | 0.85B | 82.75 | 91.20 | 78.00 | 82.80 | 64.90 |
| **2** | **AtOCR** | **0.85B** | **82.58** | **88.00** | **83.50** | **78.90** | **70.60** |
| 3 | PDF text layer | – | 75.42 | 86.50 | 74.00 | 78.30 | 45.60 |

All rows are our own runs.

### InduOCRBench, RAG

Correct answers on the industrial documents above. No public ranking per OCR model. The gap to OvisOCR3 (−2.0) is outside the error range.

**Our own runs: AtOCR is 2 of 2.**

| # | Model | Size | Correct | Cross-page tables | Wide tables | Long | Styled text | Multi-column | Handwriting | Watermark |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|  | Perfect text (ceiling) | – | 86.4 | 79.1 | 91.7 | 86.3 | 80.0 | 77.1 | 98.1 | 92.2 |
| 1 | OvisOCR3 | 0.85B | 71.5 | 58.7 | 38.3 | 30.3 | 54.0 | 67.9 | 94.6 | 93.7 |
| **2** | **AtOCR** | **0.85B** | **69.5** | **58.7** | **36.5** | **28.9** | **47.6** | **61.8** | **94.0** | **89.1** |

All rows are our own runs.
