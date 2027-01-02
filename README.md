<h1 align="center">AtOCR</h1>

<p align="center"><b>OCR for real products, built for RAG. Open model and training kit.</b><br>
Small model, all-round player: 17 languages, any document image, one prompt, clean Markdown.</p>

<p align="center"><a href="docs/TECHNICAL_REPORT.md">Technical report</a> · <a href="#what-we-added-to-ovisocr3">What we added</a> · <a href="#built-for-rag">RAG</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#languages">17 languages</a> · <a href="#quick-start">Quick start</a> · <a href="#output-format">Output format</a> · <a href="docs/FINE_TUNING.md">Fine-tuning manual</a> · <a href="https://github.com/atdev-company/AtOCRServe">Serving engine</a> · <a href="https://huggingface.co/atdev-company/AtOCR">Weights on Hugging Face</a></p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.png">
  <img src="docs/assets/hero.png" width="100%" alt="Accuracy against model size for twelve open OCR models. AtOCR has 0.85B parameters, is second with 79.3 on average over eleven benchmarks and reads all 16 content types. OvisOCR3, also 0.85B, is first with 81.0. Chandra OCR 2 with 5.3B is third with 78.9.">
</picture>

<sub>Higher is lighter, further right is more accurate. Differences under one point are too small to rank. Color and bubble size: how many of [16 content types](#what-each-model-reads) a model scores 40 or more on, mostly in [our own test](docs/TECHNICAL_REPORT.md#52-content-types), which favors our output format. All numbers are from our own runs except the public OHR-Bench ranking and the MDPBench scores of most other models. The MDPBench rank places our own run in the public ranking. The nested-table test is our own and mostly synthetic. Our engine is [AtOCRServe](https://github.com/atdev-company/AtOCRServe). [How the mean is built](#average-over-all-benchmarks).</sub>

<table>
<tr>
<td width="25%" valign="top"><b>1. Top open model in our RAG tests</b><br><br><b>1st</b> of 5 open models on the mean of two RAG tests, and 1st of 11 in both public OHR-Bench tables</td>
<td width="25%" valign="top"><b>2. 17 languages, no setting</b><br><br>Korean <b>94.4</b>, Arabic 93.7, Italian 93.5. <b>4th of 45</b> on the multilingual MDPBench</td>
<td width="25%" valign="top"><b>3. Reads what others drop</b><br><br>Tables inside tables <b>99</b>, next best model 70. Charts become data, checkboxes and stamps get tags</td>
<td width="25%" valign="top"><b>4. One prompt for any image</b><br><br>Page, chart, photo or all of them at once. <b>No step</b> to detect the content first</td>
</tr>
<tr>
<td width="25%" valign="top"><b>5. 2nd over 11 benchmarks</b><br><br><b>79.3</b> on average, <b>2nd of 12</b> open models that have all 11 scores. Ahead of Chandra OCR 2 (5.3B) and Wasabi-30B (30B)</td>
<td width="25%" valign="top"><b>6. Light, fast, cheap</b><br><br>0.85B, 1.7 GB, one GPU. <b>18 pages per second</b> on <a href="https://github.com/atdev-company/AtOCRServe">our engine</a>, about $0.02 per 1,000 pages</td>
<td width="25%" valign="top"><b>7. Comes with its <a href="docs/FINE_TUNING.md">training kit</a></b><br><br><b>SFT, DPO, GRPO, distillation</b> and evaluation included. One run of <b>under 2 hours</b> raised Korean tables by 9.9 points. <a href="docs/FINE_TUNING.md">Read the manual</a></td>
<td width="25%" valign="top"><b>8. Free for business</b><br><br><b>Apache 2.0</b> for the code, the weights and the serving engine</td>
</tr>
</table>

## Small, but an all-rounder

Small does not mean single-purpose. AtOCR covers all of this with 0.85B parameters, one set of weights and one prompt.

| | What one model covers |
|---|---|
| **Languages** | [17 tested](#languages), from Korean, English and Chinese to Arabic, Hindi and Thai |
| **Images** | Digital pages (91.8 on MDPBench), photographed pages (87.3), scans, single charts and figures |
| **Content** | Text, merged and nested tables, formulas, charts, diagrams, checkboxes, stamps, signatures |
| **Use** | Plain transcription, search and RAG, or a base for your own domain |

### What each model reads

| Content | **AtOCR** | Chandra OCR 2 | Wasabi-30B | BizOnAI-OCR | OvisOCR3 | LightOnOCR-3 | dots.mocr | PepperOCR-VL | olmOCR-2-7B | MinerU2.5-Pro | Unlimited-OCR | Xiaomi-OCR-0 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Text | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Tables | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Merged cells | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Tables inside tables | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Table titles | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Table notes | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | – | – |
| Formulas | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Charts | ✓ | ✓ | ✓ | – | – | – | ✓ | ✓ | – | – | – | – |
| Flow and organization charts | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | – | – |
| Infographics | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | – | ✓ |
| Maps | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | – | – |
| Photo descriptions | ✓ | ✓ | ✓ | ✓ | ✓ | – | – | – | – | – | – | – |
| Checkboxes | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | – | ✓ | – |
| Stamps and signatures | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | – | – | – | – | – | – |
| Logos | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | – | – | – | – | – | – |
| QR codes and barcodes | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | – | – | – | – | – |
| **Types read, of 16** | **16** | **16** | **16** | 15 | 15 | 14 | 13 | 12 | 11 | 10 | 7 | 7 |
| Size | 0.85B | 5.3B | 30B | 8.8B | 0.85B | 0.85B | 3B | 4.5B | 8.3B | 1.2B | 3.3B | 0.87B |

<sub>✓: 40 points or more out of 100, the same rule for every model. Mostly our own test pages, many of them synthetic, in our output format, which favors AtOCR ([details](docs/TECHNICAL_REPORT.md#52-content-types)). Formulas: OmniDocBench v1.6. Each other model ran in its best setup, OvisOCR3 also in its figure mode. A ✓ says that a model reads the type, not that it reads it best: Chandra OCR 2 and Wasabi-30B are ahead on maps and on charts from real documents, and Wasabi-30B also on photo descriptions. Wasabi-30B reads logos only just above the line (41). Stamps, logos and codes count when the output says that they are there. Few pages have maps (36), stamps or signatures (33) and codes (14).</sub>

## Languages

Tested in 17 languages, with the same prompt and no language setting. Scores are from MDPBench, a public benchmark of digital and photographed pages, where AtOCR is 4th of 45 with 88.4 overall (91.8 on digital pages, 87.3 on photos). In Korean it is 2nd of 45 with 94.4, behind Wasabi-30B with 95.0. The ranks place our own run in the public ranking.

| Language | Score | Language | Score | Language | Score |
|---|---:|---|---:|---|---:|
| **Korean** | **94.4** | Arabic | 93.7 | Italian | 93.5 |
| Chinese (simplified) | 91.3 | Portuguese | 91.3 | Dutch | 91.2 |
| Indonesian | 91.1 | German | 90.5 | English | 88.9 |
| Hindi | 88.6 | Vietnamese | 88.2 | Russian | 87.2 |
| Thai | 87.2 | Spanish | 82.4 | Chinese (traditional) | 82.1 |
| French | 80.4 | Japanese | 80.1 | | |

Scores compare models on the same pages. They do not rank languages against each other, because every language has its own pages. Other languages may work but were not tested. Charts, nested tables and picture descriptions were tested in Korean, English and Chinese only.

### Train it on your own documents and it can beat a paid API

Paid APIs are made to read every kind of document. On your own forms and terms, a small model trained on exactly those documents can be more accurate. AtOCR, a small model trained for documents, already scores higher in Korean than the paid APIs in the public MDPBench ranking:

| Korean, MDPBench | AtOCR (0.85B) | Gemini 3 Pro | GPT-5.2 | Claude Sonnet 4.6 |
|---|---:|---:|---:|---:|
| Score | **94.4** | 85.5 | 65.4 | 64.3 |

<sub>API scores are from the public ranking, AtOCR is our own run. Newer API models that are not in the ranking were not compared, and over the ten benchmarks that we ran on both, Claude Haiku 5.5 is ahead of AtOCR (84.3 and 78.4). We have not yet measured a model trained on company data against an API. The gain depends on your documents and on how much data you have, so compare on your own files first.</sub>

Training and serving both run on your own GPU, so no document leaves your network and there is no fee per page.

## Why we built it

OCR that works in a real product, and in RAG above all, has to be fast, cheap and accurate, handle every kind of content, and adapt easily to a new domain. High marks on a single leaderboard are not enough.

So we built a model that is small enough to run cheaply, reads whatever a document contains, does well across many benchmarks, and is a good starting point for your own domain.

## What we added to OvisOCR3

AtOCR is fine-tuned from [OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3), a strong open model of the same size, and much of its basic reading skill comes from there. OvisOCR3 picks each ability through its own prompt. If you do not know what is in an image, something has to sort it first, and a wrong guess gives the wrong kind of output, however well the model reads.

Our contribution is to remove that step and turn a model with many modes into one general reader that is easy to adapt:

1. **One prompt instead of one per task.** Pages, charts, photos, formulas and mixed pages all go in with the same instruction and come out as one Markdown document. Nothing has to be classified first.
2. **New content in the same pass.** Chart data, tables inside tables, and tags for checkboxes, signatures, logos and codes are written in place, where they stand on the page.
3. **More even across content types.** We raised the weak types the most and used OvisOCR3 itself as the teacher for body text, to keep what it already did well.
4. **A training kit for your domain.** [SFT, DPO, GRPO, distillation and weight averaging](#the-training-kit) in one repository. With one prompt and one output format, training data is just pairs of image and Markdown, with no set per task.

| | OvisOCR3 | **AtOCR** |
|---|---:|---:|
| Tables inside tables | 56 | **99** |
| Checkboxes | 61 | **95** |
| Charts to data | 0, needs its chart prompt | **89** |
| Photo descriptions | 43 | **48** |
| Text | 90 | **91** |
| Tables | 94 | 94 |
| Chart questions in OHR-Bench (public) | 22.3 | **55.0** |
| Mean of five RAG tests | 66.5 | **67.3** |
| MDPBench, 17 languages (public) | **88.8** | 88.4 |
| OmniDocBench v1.6 (public) | **96.7** | 93.9 |
| Mean of 11 benchmarks | **81.0** | 79.3 |

<sub>The first six rows are our own test with one prompt for the whole page, three quarters synthetic and in our output format, which favors AtOCR. On its real pages alone OvisOCR3 is ahead on text (83 against 78) and tables (86 against 84). In the mean of 11, OvisOCR3 got its better mode on two benchmarks.</sub>

**What it cost.** Plain page parsing got a little weaker, as the last rows show, and field extraction, word boxes, translation and joining tables across pages are gone. If you need those, or only parse clean pages, OvisOCR3 is the better choice.

### Korean documents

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

## One prompt for everything

Send a full page, a single chart, a photo, or a page that mixes all of them. The prompt stays the same and the answer is always one Markdown document. The model works out by itself what is in the image.

OvisOCR3 is driven by [task-specific prompts](https://huggingface.co/ATH-MaaS/OvisOCR3). To get everything out of a mixed page, you first have to know what is on it.

```mermaid
flowchart LR
  subgraph A["AtOCR"]
    direction LR
    A1[Any image] --> A2[One prompt] --> A3[One Markdown document]
  end
  subgraph B["OvisOCR3, everything on a mixed page"]
    direction LR
    B1[Image] --> B2{What is in it?}
    B2 -->|page| B3[Markdown prompt]
    B2 -->|figures| B4[Caption prompt]
    B2 -->|chart| B5[Chart prompt]
    B3 --> B6[Merge Markdown and JSON]
    B4 --> B6
    B5 --> B6
  end
```

| | OvisOCR3 | **AtOCR** |
|---|---|---|
| Prompts for page, figure captions and chart data | 3 different ones | **1** |
| Step that detects the content type first | Needed to pick the prompt | **Not needed** |
| Output | Markdown or JSON, depending on the prompt | **Always Markdown** |
| Chart inside a page | Image link, or a caption in caption mode | **Data table and description, in place** |
| Checkboxes, stamps, QR codes, signatures | No tags of their own, except stamps in structured mode | **Own tags** |

## What it reads

| Content | What you get |
|---|---|
| Headings, text, lists | Markdown in reading order |
| **Merged cells** | HTML table with `rowspan` and `colspan` |
| **Tables inside tables** | Nested `<table>` in the cell, more than one level deep |
| Table titles and notes | `<caption>`, `<footnote>` |
| Formulas | LaTeX, with `\tag{n}` for printed numbers |
| **Charts** | Data table, printed text and a description |
| Diagrams, flowcharts, org charts | Every label, in reading order |
| Checkboxes | Selected or unselected, with the label |
| Photos, infographics, maps, screenshots | Text in the picture and a description |
| Stamps, signatures, logos, QR codes, barcodes | Typed figure with any text inside |
| Page header, footer, page number | Own tags, easy to drop before indexing |

Exact tags for every type, with examples: [Output format](#output-format).

**Real output.** A table inside a table inside a table, with checkboxes above it:

<img src="docs/assets/example_nested.png" width="720" alt="Chinese form with two checkboxes and a scoring table that holds two inner tables, one of which holds a third table">

```html
境内共有药房2家、养老院1家：<checkbox_selected>有</checkbox_selected> <checkbox_unselected>无</checkbox_unselected>

<table border=1><caption>表30 评分标准表</caption>
<tr><td>评审指标</td><td>分值</td><td>评分标准</td></tr>
<tr><td>区域协同</td><td>20</td><td>
  <table border=1><tr><td>等级</td><td>标准</td><td>得分</td></tr>
  <tr><td>优秀</td><td>
    <table border=1><tr><td>等级</td><td>标准</td></tr><tr><td>A</td><td>3项以上</td></tr><tr><td>B</td><td>1~2项</td></tr></table>
  </td><td>20</td></tr> …
```

<sub>Line breaks and indents added, end cut. The page is synthetic. [More examples](docs/TECHNICAL_REPORT.md#33-examples).</sub>

![Scores by content type for AtOCR and thirteen other models on the same 790 pages. AtOCR scores 91 on text, 94 on tables, 99 on nested tables, 95 on checkboxes, 89 on charts and 48 on photo captions.](docs/assets/content.png)

This is our own test in our own output format, so AtOCR has a home advantage. Each other model got the best of the setups we tried, with one prompt for the whole page. OvisOCR3's separate chart prompt was not used, and that is why its chart column is empty. On the 213 real pages alone the picture is closer: Wasabi-30B and Chandra OCR 2 lead on charts (68 and 65 against our 47), Wasabi-30B also on photo descriptions (53 against 38), and several models read text and tables slightly better. PepperOCR-VL and Wasabi-30B do much better here with our prompt than with their own, so the chart shows our prompt for both. [Real and synthetic pages, side by side](docs/TECHNICAL_REPORT.md#52-content-types).

## Built for RAG

RAG needs more than correct letters. The search has to find the right passage, and the language model has to understand it. AtOCR keeps the structure of a page: merged and nested tables stay tables, charts become data, and headers and footers are tagged so that they can be dropped.

![Mean of two RAG tests. Claude Sonnet 5.5 76.3, Claude Haiku 5.5 75.4, AtOCR 74.2, BizOnAI-OCR 72.8, Chandra OCR 2 72.1, OvisOCR3 71.9, dots.mocr 71.5.](docs/assets/rag.png)

**Among the five open models we ran on both tests, AtOCR is first**, ahead of models with 3 to 9 billion parameters. Of the models we ran on both, only the paid Claude APIs score higher. PepperOCR-VL and Wasabi-30B were not run on OHR-Bench, so they are not in this comparison. On KoOHR-lite alone, Wasabi-30B, with 30B parameters, is ahead of AtOCR (88.1 and 86.1), and PepperOCR-VL gets 80.5. On questions about charts in OHR-Bench it gets 55.0, against 22.3 for OvisOCR3 with one prompt per page.

| RAG test | AtOCR | OvisOCR3 | Where AtOCR stands |
|---|---:|---:|---|
| OHR-Bench, retrieval | **62.3** | 59.9 | 1st of 11 in the public ranking |
| OHR-Bench, answers | **35.9** | 34.3 | 1st of 11 in the public ranking |
| KoOHR-lite (Korean, ours) | **86.1** | 83.8 | 2nd of 15 open models, behind Wasabi-30B (88.1) |
| Allganize RAG (Korean) | 82.6 | **82.8** | Level, within the error range |
| InduOCRBench, RAG | 69.5 | **71.5** | Behind |
| **Mean of the five** | **67.3** | 66.5 | |

<sub>Only AtOCR and OvisOCR3 were run on all five tests. On OHR-Bench retrieval alone, Chandra OCR 2 gets 62.7 in our setup, which is level with AtOCR. The official OHR-Bench rows did not get our table conversion, which favours AtOCR there. OvisOCR3 was run with its page prompt; with a separate pass for every chart it reaches 62.0 on OHR-Bench retrieval. [Details](docs/TECHNICAL_REPORT.md#54-rag).</sub>

## Benchmarks

A model that wins one benchmark and fails the next is no use in production. So we report 17 rankings, good and bad. The rank comes from the public ranking where there is one, and from our own runs where there is not.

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

AtOCR reads every page once, with no retry. On the public tables it is in the top five on 8 of 14. Read three of those with care: the CC-OCR table only has older general models, the OmniDocBench v1.5 table is no longer updated, and our OHR-Bench tables were converted for search while the official ones were not.

### Average over all benchmarks

Thirteen models on eleven benchmarks, each benchmark counted the same. AtOCR is second of the twelve open models, and OvisOCR3, the model it was built from, is first.

| # | Model | Size | **Mean of 11** | MDPBench | Mean of 10, without MDPBench | Mean of 10, as scored |
|---:|---|---:|---:|---:|---:|---:|
| 1 | OvisOCR3 | 0.85B | **81.0** | 88.8 | 80.2 | 78.6 |
| **2** | **AtOCR** | 0.85B | **79.3** | **88.4** | **78.4** | **78.6** |
| 3 | Chandra OCR 2 | 5.3B | **78.9** | 79.7 | 78.8 | 79.4 |
| 4 | Wasabi-30B | 30B | **78.7** | 89.1 | 77.6 | 75.2 |
| 5 | dots.mocr | 3.0B | **78.1** | 80.5 | 77.9 | 78.5 |
| 6 | BizOnAI-OCR | 8.8B | **77.8** | 76.0 | 78.0 | 78.7 |
| 7 | MinerU2.5-Pro | 1.2B | **77.3** | 71.0 | 78.0 | 78.8 |
| 8 | olmOCR-2-7B | 8.3B | **75.4** | 70.4 | 75.8 | 76.7 |
| 9 | PepperOCR-VL | 4.5B | **75.1** | 82.3 | 74.4 | 74.7 |
| 10 | LightOnOCR-3 | 0.85B | **74.0** | 79.1 | 73.5 | 74.2 |
| 11 | Unlimited-OCR | 3.3B | **71.2** | 54.1 | 72.9 | 74.0 |
| 12 | Xiaomi-OCR-0 | 0.87B | **61.2** | 73.0 | 60.0 | 62.4 |
| – | Claude Haiku 5.5 (API) | not public | – | – | 84.3 | 84.8 |

<sub>**How it is counted.** KDoc-OCRBench-V2 and olmOCR-Bench each have one item that rewards leaving out page headers and footers. It measures an output habit more than reading, so the first two means leave it out for every model. "As scored" keeps it. The chart at the top shows the mean of 11. **MDPBench** scores are from the [public ranking](https://huggingface.co/spaces/Delores-Lin/MDPBench-leaderboard), where some entries, such as PepperOCR-VL and Wasabi-30B, add steps like page rotation or a second read. AtOCR, LightOnOCR-3 and BizOnAI-OCR are our own runs on the same public pages, because no public score was found for the last two. BizOnAI-OCR reads a page again when it repeats itself, here at most two times instead of its official six, which may cost it a little. Xiaomi-OCR-0 is from the [OvisOCR3 model card](https://huggingface.co/ATH-MaaS/OvisOCR3). A dash means that there is no score. **The other ten** are our own runs. OvisOCR3 got its better mode on two of them. PepperOCR-VL and Wasabi-30B were read once with their official prompts. KoOHR-lite is our own test. Differences under one point are too small to rank.</sub>

<details>
<summary><b>Every score behind the averages</b></summary>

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

<sub>KDoc and olmOCR are shown without the header and footer item, so they differ from the official totals in the tables below.</sub>

</details>

<details>
<summary><b>How even is it?</b> Twelve open models on ten benchmarks</summary>

![AtOCR against eleven other open models, among them PepperOCR-VL and Wasabi-30B, on each of ten benchmarks. It is in the top six on seven of them.](docs/assets/benchmarks.png)

</details>

### Every benchmark in full

<details>
<summary><b>OmniDocBench v1.6</b>: 19 of 46, public ranking</summary>

1,651 English and Chinese pages. Overall score from text, formulas and tables. Below our base OvisOCR3 (96.66, own run): the price of adding Korean, charts and figures.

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

</details>

<details>
<summary><b>OmniDocBench v1.5</b>: 3 of 42, public ranking</summary>

1,355 pages. Scored differently from v1.6, so the two versions do not compare. The official table has not been updated since 2026-03-31, so recent models are missing. Our formula score comes from the v1.6 scorer, which tends to be higher.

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

</details>

<details>
<summary><b>MDPBench</b>: 4 of 45, public ranking</summary>

2,720 pages in 17 languages, digital files and photos. AtOCR ran on the public pages only. Its formula score uses the OmniDocBench v1.6 method.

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

</details>

<details>
<summary><b>olmOCR-Bench</b>: 8 of 18, public ranking</summary>

1,403 English PDF pages, about 7,000 pass/fail tests. AtOCR loses most on headers and footers and on old scans.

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

</details>

<details>
<summary><b>CC-OCR (3 document tracks)</b>: 1 of 10, public ranking</summary>

Mean of document text, document parsing and table parsing. The public rows are general models from 2024 and 2025, so first place here says little. The Korean column is not part of the mean.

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

</details>

<details>
<summary><b>CORD receipts (CC-OCR)</b>: 5 of 17, public ranking</summary>

100 receipt photos, CC-OCR F1. With 100 images, a gap of about one point is not a real difference.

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

</details>

<details>
<summary><b>KDoc-OCRBench-V2 (Korean)</b>: 2 of 6, public ranking</summary>

849 pages of Korean public documents, 56,000 tests on text and table cells. AtOCR is scored after removing the parts it tags as page header or footer. The raw output scores 60.64.

| # | Model | Overall | Baseline | Headers/footers | Text | Tables |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BizOnAI-OCR | 82.30 | 98.60 | 94.70 | 77.90 | 58.10 |
| **2** | **AtOCR** | **77.93** | **95.17** | **83.33** | **83.69** | **49.52** |
| 3 | PaddleOCR-VL | 77.70 | 100.00 | 95.60 | 66.20 | 48.90 |
| 4 | DeepSeek OCR | 76.70 | 99.90 | 95.80 | 64.50 | 46.60 |
| 5 | olmOCR v0.2.0 | 76.30 | 99.90 | 95.20 | 65.00 | 44.90 |
| 6 | GLM OCR | 61.70 | 99.20 | 97.40 | 20.00 | 30.00 |

Source of the public scores: [KDoc-OCRBench-V2](https://huggingface.co/datasets/ONTHEIT/KDoc-OCRBench-V2).

</details>

<details>
<summary><b>KoOCR-Bench v1.2 (Korean)</b>: 7 of 11, public ranking</summary>

604 pages: gazettes, statistics, reports, exam papers. Scale 0 to 1. AtOCR prints no text boxes, so the box part (weight 0.08) is 0.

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

</details>

<details>
<summary><b>KoOCR-Bench v2.0c (Korean)</b>: 10 of 21, public ranking</summary>

Korean documents, handwriting, filings, drug labels, patents. Scale 0 to 1. Official rows use 1,070 pages including private ones, AtOCR the 877 public pages. AtOCR is weak on handwriting.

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

</details>

<details>
<summary><b>NVIDIA OCR-Synthetic (Korean)</b>: 3 of 6, public ranking</summary>

1,000 synthetic Korean images, ranked by edit distance. The public rows do not say which images or text rules they used: Nemotron OCR v2 reports 0.047 and scores 0.261 in our run.

| # | Model | Edit distance ↓ | Character F1 | Pages with stray Hanja ↓ |
|---:|---|---:|---:|---:|
| 1 | Nemotron OCR v2 (multilingual) | 0.047 | – | – |
| 2 | PaddleOCR (Korean model) | 0.133 | – | – |
| **3** | **AtOCR** | **0.362** | **86.9** | **22** |
| 4 | OpenOCR (server) | 0.837 | – | – |
| 5 | Nemotron OCR v1 | 0.923 | – | – |
| 6 | PaddleOCR (base) | 0.943 | – | – |

Source of the public scores: [NVIDIA OCR-Synthetic](https://huggingface.co/nvidia/nemotron-ocr-v2).

</details>

<details>
<summary><b>KO-OCRAG (Korean)</b>: 12 of 18, public ranking</summary>

Text and picture descriptions of Korean documents, half of the score each. For reference only. AtOCR was scored on the 10 public pages, official rows also use private documents. AtOCR does not use the caption format this test expects, so that half is 0.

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

</details>

<details>
<summary><b>InduOCRBench, OCR</b>: 7 of 16, public ranking</summary>

570 hard industrial documents: tables across pages, very wide tables, watermarks. AtOCR was scored on 569 documents, because the scorer timed out on one.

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

</details>

<details>
<summary><b>OHR-Bench, retrieval (RAG)</b>: 1 of 11, public ranking</summary>

8,498 questions. How much of the evidence is in the top 2 search results. AtOCR tables were converted to a search-friendly form and the official rows were not, which favours AtOCR.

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

</details>

<details>
<summary><b>OHR-Bench, answers (RAG)</b>: 1 of 11, public ranking</summary>

Score of the final answer after search and generation. Same table conversion as above. The perfect-text ceiling is 36.0 in the official table and 37.4 in our setup, so 1.4 points can come from the setup.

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

</details>

<details>
<summary><b>KoOHR-lite (Korean RAG, ours)</b>: 4 of 17, our own runs</summary>

303 questions on Korean documents. Share with the answer in the top 2 results. Our own test, so there is no public ranking.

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

</details>

<details>
<summary><b>Allganize RAG (Korean)</b>: 2 of 3, our own runs</summary>

Correct answers on Korean finance, public, medical, legal and commerce documents. The public ranking compares RAG products, not OCR models. The gap to OvisOCR3 (−0.17) is inside the error range.

| # | Model | Size | Correct | Paragraphs | Tables | Text | Images |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | OvisOCR3 | 0.85B | 82.75 | 91.20 | 78.00 | 82.80 | 64.90 |
| **2** | **AtOCR** | **0.85B** | **82.58** | **88.00** | **83.50** | **78.90** | **70.60** |
| 3 | PDF text layer | – | 75.42 | 86.50 | 74.00 | 78.30 | 45.60 |

All rows are our own runs.

</details>

<details>
<summary><b>InduOCRBench, RAG</b>: 2 of 2, our own runs</summary>

Correct answers on the industrial documents above. No public ranking per OCR model. The gap to OvisOCR3 (−2.0) is outside the error range.

| # | Model | Size | Correct | Cross-page tables | Wide tables | Long | Styled text | Multi-column | Handwriting | Watermark |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|  | Perfect text (ceiling) | – | 86.4 | 79.1 | 91.7 | 86.3 | 80.0 | 77.1 | 98.1 | 92.2 |
| 1 | OvisOCR3 | 0.85B | 71.5 | 58.7 | 38.3 | 30.3 | 54.0 | 67.9 | 94.6 | 93.7 |
| **2** | **AtOCR** | **0.85B** | **69.5** | **58.7** | **36.5** | **28.9** | **47.6** | **61.8** | **94.0** | **89.1** |

All rows are our own runs.

</details>

Rankings that include only models we ran ourselves are in the [technical report](docs/TECHNICAL_REPORT.md#appendix-all-benchmark-tables).

## Fine-tune it for your domain

A small model that already knows every content type is a good starting point. Your data only has to teach what is special about your documents.

![Held-out scores before and after one fine-tuning run. Korean tables rise from 76.9 to 86.8, Chinese tables from 87.4 to 90.9. Text rises by 0.3 to 0.8 points, English tables fall by 1.4.](docs/assets/finetune.png)

| One adaptation run | |
|---|---|
| Data | 13,667 samples, real pages mixed with earlier training data |
| Hardware | One A100 80 GB |
| Time | 1 h 32 min of fine-tuning and 16 min of loop repair (DPO) |
| General benchmarks after it | OmniDocBench v1.6 +0.7, olmOCR-Bench +1.0, MDPBench −0.2, KDoc −0.8 |

The gains on Korean tables (95% interval +3.2 to +17.4) are clear. The changes in text and English tables are within chance. These are the numbers of an experiment, not of the released model.

### The training kit

Not only the weights are open. The repository has the tools to change the model, all for one GPU:

| Goal | Method | Command |
|---|---|---|
| Teach it your documents | Supervised fine-tuning (SFT), full or LoRA | `atocr.finetune` |
| Stop repetition and other failures | Preference training (DPO) on the model's own mistakes | `atocr.pairs`, `atocr.dpo` |
| Optimise a score or a rule of your own | Reinforcement learning (GRPO) | `atocr.grpo` |
| Learn from larger models | On-policy distillation, one teacher per content type | `atocr.distill` |
| Keep the gain, lose the side effects | Weight averaging | `atocr.blend` |
| Check data, measure results | Data check, scores with confidence intervals | `atocr.check`, `atocr.evaluate` |

The kit is a compact version of our own training code. Teacher models and training data are not included.

## Fine-tuning manual

The short version. **[Read the full manual](docs/FINE_TUNING.md)** for every method, setting and rule.

1. **Collect** pages of your own kind, one per line in `train.jsonl`: `{"image": "page.png", "md": "# Title ..."}`
2. **Set aside** a test set in `test.jsonl`, checked by hand.
3. **Check, measure, train, measure again:**

```bash
pip install -e ".[vllm,train]"
python -m atocr.check train.jsonl --test test.jsonl
python -m atocr.evaluate --model atocr-model --data test.jsonl --out before.json
python -m atocr.finetune --model atocr-model --data train.jsonl --out runs/my_domain
python -m atocr.evaluate --model runs/my_domain --data test.jsonl --out after.json --compare before.json
```

4. **Keep the new model** only if the gain is clear (interval above zero) and it does not loop more often. The result is a complete model folder, ready to use.

| Rule | In short |
|---|---|
| [Training labels](docs/FINE_TUNING.md#3-training-data-rules) | Label everything that is printed, in the [output format](#output-format) of AtOCR |
| [Mix](docs/FINE_TUNING.md#3-training-data-rules) | About a third ordinary pages, so that the model does not forget the rest |
| [Amount](docs/FINE_TUNING.md#3-training-data-rules) | Start with one to a few thousand pages. 300 gave no measurable gain in our trial |
| [Test data](docs/FINE_TUNING.md#4-test-data-rules) | 100 pages or more, split by document, never used for training |

**More in the manual:** [which method to use](docs/FINE_TUNING.md#1-which-method-do-you-need) · [SFT](docs/FINE_TUNING.md#5-supervised-fine-tuning-sft) · [evaluation](docs/FINE_TUNING.md#6-evaluation) · [DPO](docs/FINE_TUNING.md#8-preference-training-dpo) · [GRPO](docs/FINE_TUNING.md#9-reinforcement-learning-grpo) · [distillation](docs/FINE_TUNING.md#10-distillation) · [problems and fixes](docs/FINE_TUNING.md#11-when-something-goes-wrong) · [memory and time](docs/FINE_TUNING.md#12-memory-and-time)

## Quick start

Tested from an empty environment with Python 3.12, vLLM 0.27.1 and Transformers 5.19.0 on an NVIDIA GPU. The install pins both versions, because newer Transformers releases can stop this vLLM version from starting. The weights are on [Hugging Face](https://huggingface.co/atdev-company/AtOCR).

```bash
git clone https://github.com/atdev-company/AtOCR && cd AtOCR
pip install -e ".[vllm]"
hf download atdev-company/AtOCR --local-dir atocr-model
atocr my_documents/ output/ --model atocr-model
```

Images and PDFs both work. You get one `.md` file per page. The model reserves 80% of the GPU memory. On a shared GPU, lower that with `--gpu-memory 0.5`, or `Parser("atocr-model", gpu_memory=0.5)` in Python.

```python
from PIL import Image
from atocr import Parser

if __name__ == "__main__":
    parser = Parser("atocr-model")
    text, finish_reason = parser.parse([Image.open("page.png")])[0]
    print(text)
```

For search indexes, drop headers, footers and picture descriptions, and flatten nested tables:

```bash
python -m atocr.search output/ search/
```

## Output format

The answer is one Markdown document in reading order, with HTML tags for everything Markdown cannot express. You do not ask for a type: whatever is on the page comes back in its own format.

| On the page | Format in the answer |
|---|---|
| Heading | `#`, `##`, `###` |
| Paragraph, list | Plain text, `- item` or `• item`, `1. item` |
| Code | Plain text, without code fences |
| Formula | `$…$` in a line, `$$…$$` on its own, printed number as `\tag{3}` |
| Table | `<table>` with `<tr>` and `<td>`, merged cells as `rowspan` and `colspan` |
| Table inside a cell | `<table>` inside `<td>` |
| Table title | `<caption>` as first child, `<caption data-position="below">` if printed under the table |
| Note under a table | `<footnote>` after `</table>` |
| Checkbox | `<checkbox_selected>label</checkbox_selected>`, `<checkbox_unselected>label</checkbox_unselected>` |
| Page header, footer, number | `<page_header>`, `<page_footer>`, `<page_number>` |
| Anything drawn or photographed | `<figure data-type="…">`, see below |

### Figures

| `data-type` | Used for | What is usually inside |
|---|---|---|
| `chart` | Bar, line, pie and other charts | Printed text, data table, description |
| `flow_chart` | Flowcharts, diagrams, org charts | Every label on its own line, description. Arrows are not listed |
| `natural_image` | Photos and illustrations | Description, text if there is any |
| `infographic` | Infographics | Text, description |
| `map` | Maps | Place names and labels |
| `screenshot_from_computer` | Screenshots | Text on the screen |
| `stamp`, `signature`, `logo` | Stamps, signatures, logos | Readable text, sometimes a description |
| `qr_code`, `bar_code` | QR codes and barcodes | Printed text or a description. The code is not decoded |
| `other` | Everything else | Text |

Inside a figure:

| Tag | Meaning | Written by |
|---|---|---|
| `<figcaption>` | Title printed on the page. First if printed above the figure, last if below | Transcribed |
| `<picture_text>` | Text printed inside the picture. Can appear more than once | Transcribed |
| `<table>` | The data of a chart, one row per category or point | Read from the chart |
| `<picture_description>` | What the picture shows | **The model's own words** |

### Example: every content type on one page

One page, one prompt, one answer.

<img src="docs/assets/example_all.png" width="640" alt="Sample page with a header, headings, a list, a numbered formula, a table with merged cells and an inner table, a bar chart, a flowchart, checkboxes, a picture, a stamp, a signature, a QR code, a footer and a page number">

What the model wrote, with line breaks added between table rows:

```html
<page_header>Sample Archive Office · Yearly Report 2025</page_header>

# Scanning Report 2025

This sample page puts every kind of content on one sheet. The archive scanned 224 thousand pages this year.

• All paper files are now digital
• Two new scanners were installed

## 1. Error rate

The error rate $E$ compares wrong letters $w$ with all letters $n$:

$$
E = \frac{W}{n} \times 100 \tag{1}
$$

## 2. Results

<table border=1><caption>Table 1. Pages and prices by department</caption>
<tr><td rowspan="2">Department</td><td colspan="2">Pages (thousands)</td><td rowspan="2">Price list</td></tr>
<tr><td>2024</td><td>2025</td></tr>
<tr><td>Legal</td><td>80</td><td>96</td><td><table border=1>
<tr><td>Size</td><td>Price</td></tr>
<tr><td>A4</td><td>$0.10</td></tr>
<tr><td>A3</td><td>$0.18</td></tr></table></td></tr>
<tr><td>Finance</td><td>104</td><td>128</td><td>Same as Legal</td></tr></table>
<footnote>Note: prices are per page, without tax.</footnote>

<figure data-type="chart">
<picture_text>Pages scanned (thousands)</picture_text>
<table border=1>
<tr><td>Category</td><td>Pages scanned (thousands)</td></tr>
<tr><td>Q1</td><td>42</td></tr>
<tr><td>Q2</td><td>58</td></tr>
<tr><td>Q3</td><td>51</td></tr>
<tr><td>Q4</td><td>73</td></tr></table>
<figcaption>Figure 1. Pages per quarter</figcaption>
</figure>

<figure data-type="flow_chart">
<picture_text>Receive
Scan
Check
Archive</picture_text>
<picture_description>4 stages, in which "Check" leads to "Archive".</picture_description>
<figcaption>Figure 2. How a file is processed</figcaption>
</figure>

## 3. Approval

Files stored off-site: <checkbox_selected>Yes</checkbox_selected> <checkbox_unselected>No</checkbox_unselected>

<figure data-type="natural_image">
<picture_description>A top-down view of a red house with a brown roof and a white door, sitting on a green hill. The house is surrounded by two large blue mountains, and the sky is a light blue.</picture_description>
<figcaption>Figure 3. The archive building</figcaption>
</figure>

<figure data-type="stamp">
<picture_text>APPROVED</picture_text>
<picture_description>Stamp</picture_description>
</figure>

<figure data-type="signature">
<picture_description>Signature</picture_description>
</figure>

Signature of the director

<figure data-type="qr_code">
<picture_description>QR code</picture_description>
</figure>

For demonstration only

<page_number>7</page_number>
```

The page is made up, and the answer is shown with its mistakes. The `w` in the fraction became `W`, the footer line "For demonstration only" came back without its `<page_footer>` tag, and the picture is not a top-down view and shows no door.

### Examples by type

The content is made up to show the format. Line breaks between table rows are added for reading.

**Text, formula and page tags**

```html
<page_header>Annual Report 2025</page_header>

## 2. Method

The loss is defined as follows, where $n$ is the number of pages.

$$
L = \frac{1}{n} \sum_{i=1}^{n} l_i \tag{3}
$$

<page_number>12</page_number>
```

**Table with a title, merged cells and a note**

```html
<table border=1><caption>Table 2. Sales by region</caption>
<tr><td rowspan="2">Region</td><td colspan="2">Sales</td></tr>
<tr><td>2024</td><td>2025</td></tr>
<tr><td>Seoul</td><td>120</td><td>135</td></tr></table>
<footnote>Source: company data</footnote>
```

**Table inside a cell**

```html
<table border=1>
<tr><td>Plan</td><td>Monthly price</td></tr>
<tr><td>Basic</td><td>
  <table border=1>
  <tr><td>Age</td><td>Price</td></tr>
  <tr><td>20</td><td>29,230</td></tr></table></td></tr>
</table>
```

**Checkboxes**

```html
Pharmacy nearby: <checkbox_selected>Yes</checkbox_selected> <checkbox_unselected>No</checkbox_unselected>
```

**Chart**

```html
<figure data-type="chart">
<picture_text>Share by industry</picture_text>
<table border=1>
<tr><td>Industry</td><td>Share</td></tr>
<tr><td>Construction</td><td>37.7%</td></tr>
<tr><td>Services</td><td>20.6%</td></tr></table>
<picture_description>Pie chart of shares by industry. Construction is the largest with 37.7%.</picture_description>
<figcaption>Figure 1. Industry mix</figcaption>
</figure>
```

**Flowchart**

```html
<figure data-type="flow_chart">
<picture_text>Request
Review
Approval</picture_text>
<picture_description>Three steps from request to approval.</picture_description>
</figure>
```

**Stamp**

```html
<figure data-type="stamp">
<picture_text>APPROVED</picture_text>
</figure>
```

### Working with the output

- **Every part of a figure is optional.** Some charts come back with their text only, without a data table. Check that a tag is there before you use it.
- **Header cells are mostly `<td>`.** `<th>` is rare, so take the first rows as the header.
- **Inner tables need some space around them.** If an inner table almost touches the borders of its cell, it can come back as extra rows and columns of the outer table.
- **Unknown `data-type`?** Treat it as `other`. In rare cases the model writes a type that is not in the list.
- **Do not quote numbers from `<picture_description>`.** Take them from the table or the text.
- **For search,** `python -m atocr.search output/ search/` drops page tags and descriptions, unwraps figures and flattens nested tables.

Read the data of every chart:

```python
from pathlib import Path
from bs4 import BeautifulSoup  # pip install beautifulsoup4

page = BeautifulSoup(Path("page.md").read_text(encoding="utf-8"), "html.parser")
for figure in page.find_all("figure", {"data-type": "chart"}):
    if figure.table:
        for row in figure.table.find_all("tr"):
            print([cell.get_text(" ", strip=True) for cell in row.find_all(["td", "th"])])
```

## Faster serving

The model runs on plain vLLM, where it is as fast as other models of its size. For more speed, use our own engine.

**[AtOCRServe](https://github.com/atdev-company/AtOCRServe)** (Apache-2.0) is our serving engine: GPU kernels, scheduler and HTTP server written from scratch for this one model on the A100. It runs the same weights as they are, with no conversion. For more speed there are [INT8 weights](https://huggingface.co/atdev-company/AtOCR/blob/main/int8/atocr-int8.safetensors) as well.

| Against | Speedup | olmOCR-Bench, engine and vLLM |
|---|---:|---:|
| vLLM 0.31, default setup | **3.6 times** | 79.35 and 79.28 |
| vLLM 0.31, fastest of 15 setups (earlier checkpoint) | **2.6 times** | 78.74 and 78.62 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/serve-dark.png">
  <img src="docs/assets/serve.png" width="100%" alt="Pages finished over time. AtOCRServe reads 1,403 pages in 61.7 seconds with INT8 and in 69.3 seconds with the original weights, tuned vLLM in 203.1 seconds.">
</picture>

<sub>Further left is faster. 1,403 pages of olmOCR-Bench on one A100 80 GB, both lines of AtOCRServe with the public weights in fast mode (INT8: one run, original weights: mean of two). vLLM ran an earlier checkpoint of the same model at full image size and is the fastest of its 26 full runs over 15 setups. Fast mode also shrinks images, which would help vLLM too, so this chart shows times and not a like-for-like speedup. The table above has that.</sub>

![Pages per second on one A100. AtOCR reads 18.2 pages per second on our engine and 5.0 on vLLM. Other small models on vLLM read about 5.](docs/assets/serving.png)

| Model on one A100 80 GB | Size | Pages per second | Seconds for 1,403 pages | GPU cost per 1,000 pages |
|---|---:|---:|---:|---:|
| **AtOCR, our engine, fast mode with INT8** | 0.85B | **22.7** | **62** | **$0.018** |
| **AtOCR, our engine, fast mode** | 0.85B | **20.2** | **69** | **$0.021** |
| **AtOCR, our engine** | 0.85B | **18.2** | **77** | **$0.023** |
| Xiaomi-OCR-0 | 0.87B | 5.4 | 260 | $0.077 |
| OvisOCR3 | 0.85B | 5.3 | 262 | $0.078 |
| AtOCR, vLLM | 0.85B | 5.0 | 281 | $0.083 |
| LightOnOCR-3 | 0.85B | 4.5 | 310 | $0.092 |

<sub>1,403 pages of olmOCR-Bench, 512 requests in flight. Costs assume $1.50 per GPU hour and a fully busy GPU. [All conditions](docs/TECHNICAL_REPORT.md#7-speed-and-serving).</sub>

```bash
sudo apt install libdeflate0
git clone https://github.com/atdev-company/AtOCRServe && cd AtOCRServe
pip install -r requirements.txt
hf download atdev-company/AtOCR --local-dir models/ocr
bash serve.sh fast                 # or: bash serve.sh original
                                   # fastest: INT8=1 bash serve.sh fast
python read_pages.py page.png      # in a second terminal, once the server is ready
```

It needs Linux, an A100 80 GB, Python 3.12 and the CUDA toolkit. The endpoint speaks the OpenAI chat format on port 8300.

**High-resolution scans.** A fast mode cuts margins, shrinks oversized text and rereads pages that loop. On 300 dpi pages it is another 2.6 times as fast (131.0 and 50.7 s for 512 requests).

**INT8.** The model repository has [INT8 weights](https://huggingface.co/atdev-company/AtOCR/blob/main/int8/atocr-int8.safetensors) (0.4 GB) for this engine. They take the 1,403 pages in fast mode from 69 to 62 seconds, and the scores stay level: olmOCR-Bench 79.26 and 79.25, KoOCR-Bench 0.828 and 0.828. vLLM and Transformers cannot read this file, they use the original weights.

## Where it is weak

- **Handwriting.** 0.786 on the handwriting part of KoOCR-Bench v2.0c, where the best models pass 0.92.
- **Old scans.** 38.6 on that part of olmOCR-Bench.
- **OmniDocBench v1.6.** 2.8 points below OvisOCR3. We gave that up for more content types.
- **Tiny text in pictures**, such as maps, engineering drawings and page thumbnails.
- **Diagrams.** You get the labels, not the arrows between them.
- **Inner tables without a margin.** They can be read as split cells of the outer table.
- **One page at a time.** Tables that run over several pages are not joined.

## License and credits

[Apache License 2.0](LICENSE), for the code and the weights. Commercial use is allowed.

AtOCR is fine-tuned from [OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3) (Apache-2.0), which builds on Qwen3.5-0.8B. [What we added](#what-we-added-to-ovisocr3). Thanks to the authors of every benchmark above.
