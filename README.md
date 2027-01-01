# Ketab OCR – Persian OCR for printed books

[![PyPI](https://img.shields.io/pypi/v/ketab-ocr)](https://pypi.org/project/ketab-ocr/)
[![Downloads](https://static.pepy.tech/badge/ketab-ocr)](https://pepy.tech/project/ketab-ocr)
[![Monthly downloads](https://img.shields.io/pypi/dm/ketab-ocr)](https://pypistats.org/packages/ketab-ocr)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-models-yellow)](https://huggingface.co/iw4p/ketab-ocr)
[![Support me on Ko-fi](https://img.shields.io/badge/Ko--fi-Support%20my%20work-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/nimaakbarzadeh)

**Models and benchmarks:** [huggingface.co/iw4p/ketab-ocr](https://huggingface.co/iw4p/ketab-ocr) · **Package:** [pypi.org/project/ketab-ocr](https://pypi.org/project/ketab-ocr/)

**The most accurate small open-source Persian OCR model, measured against the printed page.** Ketab OCR turns a scanned
Persian book (PDF or page images) into an EPUB, a Word document, Markdown and a searchable PDF. It can also read
single text lines.

- **Small and local:** the reader has 5.6 M parameters and runs on a laptop CPU. All models are ONNX, so a plain
  `pip install` brings no PyTorch or Paddle.
- **Whole books:** it keeps the reading order, headings, footnotes, poetry couplets, tables, pictures with
  captions, code blocks and the table of contents. Running headers, page numbers and scanner stamps are left out.
- **As printed:** the text copies the page, including its spacing, joined words and vowel marks. Strokes that only
  stretch a word (tatweel, ـ) are left out by design, so the word can be found and copied.
- **Note numbers:** a small raised number is told apart from a number on the line, and linked to its footnote.

```bash
pip install ketab-ocr
```

Python 3.10–3.14 (3.15 waits for an `onnxruntime` build).

## Books

```bash
ketab-ocr book.pdf -o out/            # out/book.epub, book.docx, book.md, book.html, searchable.pdf
ketab-ocr book.pdf --pages 1-20       # some pages only
ketab-ocr page1.png page2.png --page  # page images
```

```python
from ketab_ocr.book import convert

result = convert("book.pdf", "out/", title="My book")
print(result.epub, result.docx, result.markdown, result.searchable_pdf)
for page in result.pages:  # every line with its box, role and text
    print(page.name, [(line.role, line.text) for line in page.lines][:3])
```

A born-digital PDF keeps its own text layer; the searchable PDF is written only when some pages are scans.

## Lines

```python
from ketab_ocr import KetabOCR

ocr = KetabOCR.from_hub()  # downloads the reader (v11, default) and the line finder once
print(ocr.read("line.png"))  # a path, a PIL image or a numpy array
print(ocr.read_many(["line1.png", "line2.png"]))
```

The image can be a screenshot, a phone photo or a cut-out from a form: the reader finds the text in it, frames it the
way it was trained, turns light text on a dark background around, and evens out shading and faint print. An image with
several lines one above the other is read line by line (lines joined with `"\n"`; `split=False` reads it as one line),
also when the lines touch: the line finder (`book/lines.onnx`, 4.8 MB) tells them apart.
`crop=False` reads the image exactly as given.

```bash
ketab-ocr line.png
```

The default reader marks raised note numbers. They come as part of the text ("word3"), like any other number;
`mark_raised=True` (`--mark-raised`) writes `word^3`, and `recognize(...)[0].raised` says where they are. In a converted
book they are superscripts, linked to the footnote with that number on the same page: a pop-up note in the EPUB, a
real footnote in Word, `[^1]` in Markdown. A number without a matching note stays a plain superscript.

The models come from this release's Hub tag, so a release always reads with the files it was tested
with; `revision="main"` (`--revision main`) takes the newest. [MODELS.md](MODELS.md) says when a model file may change.

## Accuracy

All scores are character error rates in %; lower is better. They are scored against the printed page, which is our
source of truth (see [why](#why-the-printed-page)). Full tables and how each test was run are on the
[model page](https://huggingface.co/iw4p/ketab-ocr#benchmarks).

**OCR models**

| | Arshasb | IDPL-PFOD | scanned books¹ | OpenITI, checked against the page² | OpenITI, official labels² |
|---|---|---|---|---|---|
| **Ketab OCR** (v11) | **0.08** | **2.73** | **0.57** | **3.01** | 5.84 |
| Ketab OCR (v10) | 0.10 | 3.39 | 0.67 | 4.10 | 5.84 |
| ParisaOCR | 0.48 | 5.47 | – | 5.27 | **4.77** |
| Microscopy | 0.38 | 5.26 | 1.88 | 6.07 | 6.45 |
| Surya 2 | – | – | – | 6.15 | – |
| Tesseract (fas) | 1.36 | 16.22 | – | – | 11.24 |

**Large vision-language models** (billions of parameters, on a GPU)

| | scanned books¹ | whole pages³ | OpenITI, checked against the page² |
|---|---|---|---|
| **Ketab OCR** (v11, 5.6 M, CPU) | **0.57** | **6.9** | **3.01** |
| Qwen3-VL Persian OCR | 1.91 | – | 4.78 |
| PaddleOCR-VL 1.6 | – | 20.7 | – |

¹ 810 lines from scanned books never used in training, scored against the same book's EPUB.
² Checked against the page: 39 classical lines re-typed from the image. Official labels: 2,258 lines, scored against an
edited text that often leaves out printed marks and splits words the page prints joined (31 of the 39 labels differ from
the page).
³ Page error on 39 scanned pages: reading plus reading order, against the book's EPUB text.

**Public boards by others**

| | Persian OCR 193, page mode⁴ | Triple Threat, 500 printed lines⁵ |
|---|---|---|
| **Ketab OCR** (v11) | **15.32** | **1.57** |
| Ketab OCR (v10) | 17.18 | 3.68 |
| Bina Koochik | 17.17 | – |
| Microscopy | 19.59 | 1.90 |

⁴ 193 crops from real pages, the board's own score (it combines character, word and structure errors), run by us with its
public scorer; the other systems' scores are the ones they publish. Both Ketab OCR rows use this release's page code,
which was improved after we had looked at 22 of the crops. Larger systems are ahead on this board: Gemma 4 31B, an open model
of 62 GB, scores 11.62, and Gemini 4 Argon, a cloud service, 5.14. Against the scores on the board, our 15.32 is
the best among small models that run on a laptop; it comes from our own run with the board's scorer and is not yet listed there.
⁵ Our fixed sample of 500 of the board's printed lines, character error rate, all systems run by us; it is not the board's full
test. This model had already read 145 of the 500 lines during training checks. We have not tested whether the gap to
Microscopy is larger than noise.

The new default reader is `v11`, same size and speed as `v10`. It makes fewer errors on Arshasb, IDPL-PFOD, scanned books,
the OpenITI lines checked against the page and the 500 Triple Threat lines, and it keeps more numbers: all digits are right on
892 of 1,022 OpenITI lines with digits, against 814 with `v10`. Against OpenITI's official labels the two are level. On whole
scanned pages the page error is 5.64% (194 pages) against 5.76% with `v10`; on the 39-page sample (6.91% against 6.95%) they
are level within noise. EasyOCR and PaddleOCR v5 were also tested on
OpenITI; both are far behind (12–14% against the official labels, see the model page).

Older readers stay available: `KetabOCR.from_hub("v10")`, or `--version v10` on the command line.

## How it works

```
PDF / images ──► page image ──► text lines ──► reader ──► roles + order ──► book rules ──► EPUB / HTML / PDF
                     │               │                          ▲
                     │               └─► English lines ─────────┤
                     └─► layout regions ─────────────────────────┘
```

| step | model | licence |
|---|---|---|
| text lines | PaddleOCR PP-OCRv5 mobile detector (DBNet) | Apache-2.0 |
| layout regions | RT-DETRv2: our fine-tune of Docling's Heron | Apache-2.0 |
| reader | Ketab OCR reader: CNN + transformer, CTC, 5.6 M parameters | Apache-2.0 |
| English lines | PaddleOCR PP-OCRv5 English recognizer (only tiny or blurry Latin text) | Apache-2.0 |
| couplets | small transformer over a page's lines | Apache-2.0 |
| tables | PaddleOCR SLANet+ table structure (ONNX export from RapidAI's rapid-table) | Apache-2.0 |

- **Reader.** It is trained on rendered lines (more than 100 Persian fonts, scan damage) and on real scanned-book lines whose
  text comes from the same book's EPUB. Two readers must agree with the label before a line is kept, and no training
  text overlaps the test sets.
- **Roles and order.** Each line gets a role: body, heading, footnote, poetry, caption, table, code, running header
  or page number. Rules on geometry and text decide the role, with the layout regions as hints. Reading order is
  by column, right to left, with footnotes last and numbered notes in number order. On 120 hand-labelled pages
  (80 held out) the roles are 91.7% right, the reading order 96.3% and the couplet pairs 98.4% (F1).
- **Tables.** The table model reads the grid from the table's image: cells, rows, columns and merged cells. Each line
  our reader read goes into the cell it overlaps most, so the text inside the cells is ours. On 95 test tables it gets
  86% of the structure right, against 30% when rows and columns are guessed from where the text sits. Merged cells
  are kept in EPUB, HTML and Word; Markdown writes a merged cell's text once.
- **Book rules.** These look across the whole book: running headers that repeat with small misreadings, chapter
  numbers, credits and stamps, and a table of contents built from the headings.
- **Outputs.** EPUB 3 with a navigation table of contents. A Word document (.docx) with right-to-left paragraphs and
  tables, headings for Word's navigation pane, couplets side by side and the pictures. Markdown with the pictures in
  `assets/`. One HTML file. A searchable PDF that keeps the original scanned images (colours and resolution as
  scanned) under an invisible text layer; an old text layer on the scan is taken out.

## Why the printed page

The output copies what the book prints. Some test sets use an edited text instead. In a check of 39 random OpenITI
lines, 31 labels differ from the page: dropped vowel marks, and words split that the page prints joined. Scored
against those labels, a model that copies the page loses points for being right, so we also score against the page
itself.

## Limits

- Printed text only: no handwriting.
- Formulas come out as pictures. Tables printed over a photo or a large watermark can still split cells wrongly.
- Text in pictures is not read, except in pictures made mostly of text lines (charts of labelled boxes): their text
  is written after the picture.
- Some fonts print the zero as a ring nearly as big as the other digits; Ketab OCR sometimes reads that ring as ۵
  (`v3` rarely does).
- On 571 pages from digital PDFs, 1.9.0 is slightly worse than 1.8: page error 14.26% with `v11` against 13.93% with `v10`, the
  reader of 1.8.
- A raised note number that the reader misreads gets no link; stars as note marks, and notes that run on to the next page,
  are not linked.

## Train on your own data

```bash
git clone https://github.com/iw4p/ketab-ocr && cd ketab-ocr
pip install -r train/requirements.txt
python train/finetune.py --data my_lines --out my-model.onnx
```

`my_lines/labels.tsv` lists one image per line: `<file name><TAB><text>`. The script starts from `v11`, keeps the
best epoch and writes `my-model.onnx` for the library.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

## License

Apache-2.0, code and models.
