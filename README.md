# Ketab OCR – Persian OCR

**Models and benchmarks:** [huggingface.co/iw4p/ketab-ocr](https://huggingface.co/iw4p/ketab-ocr) · **Package:** [pypi.org/project/ketab-ocr](https://pypi.org/project/ketab-ocr/)

Fast, accurate OCR for printed Persian text lines. Small (5.6 M parameters), runs on CPU with ONNX Runtime,
about 50 lines per second on a laptop.

**New in 1.1.0:** models `v5` and `v6`, trained on lines from real scanned books; `v6` is the new default.
On scanned books never used in training, `v6` makes 1.7× fewer letter errors than `v3`.

```bash
pip install ketab-ocr
```

```python
from ketab_ocr import KetabOCR

ocr = KetabOCR.from_hub()                 # downloads the model once (v6, default)
print(ocr.read("line.png"))               # a path, a PIL image or a numpy array
print(ocr.read_many(["line1.png", "line2.png"]))
```

Or from the command line:

```bash
ketab-ocr line.png
```

**Input:** an image of one text line, dark text on a light background. Oversized blank margins are cut off
automatically (`crop=False` turns that off). Full pages must be split into lines first; page layout is not
included yet.

## Examples

Each image below is read with the default model (`v6`):

![Example 1](https://raw.githubusercontent.com/iw4p/ketab-ocr/main/assets/example_1.png)

```text
کتاب خواندن بهترین راه برای یادگیری است.
```

![Example 2](https://raw.githubusercontent.com/iw4p/ketab-ocr/main/assets/example_2.png)

```text
این کتاب در سال ۱۴۰۲ با قیمت ۲۵۰٬۰۰۰ تومان چاپ شد.
```

![Example 3](https://raw.githubusercontent.com/iw4p/ketab-ocr/main/assets/example_3.png)

```text
نسخهٔ جدید Python 3.13 را نصب کنید (رایگان است).
```

Mixed Persian and English text, numbers and brackets come out in reading order.

## Models

Models live on Hugging Face: [iw4p/ketab-ocr](https://huggingface.co/iw4p/ketab-ocr). Every version stays
available, so you can pin one. A new version can be used as soon as it is on Hugging Face, without
updating the library:

```python
ocr = KetabOCR.from_hub("v3")             # pin an older version
ocr = KetabOCR("path/to/v6.onnx")         # or a local file
```

| version | note |
|---|---|
| `v6` | default; best on scanned books and on IDPL-PFOD |
| `v5` | first version trained on real scanned book pages; close to `v6` |
| `v3` | best on clean modern print (Arshasb); default in 1.0 |
| `v4` | older; a zero drawn as a small circle can be read as ۵ |

## Train on your own data

Fine-tune a released model on your own line images (a laptop is enough for a few thousand lines):

```bash
git clone https://github.com/iw4p/ketab-ocr && cd ketab-ocr
pip install -r train/requirements.txt
python train/finetune.py --data my_lines --out my-model.onnx
```

`my_lines/labels.tsv` lists one image per line: `<file name><TAB><text>`. The script starts from `v6`
(`--base v3` or a `.safetensors` file from an earlier run also work), keeps the best epoch and writes
`my-model.onnx` for the library plus `my-model.safetensors` to fine-tune further.

```python
ocr = KetabOCR("my-model.onnx")
```

You can share it on Hugging Face as `models/v1.onnx` in your own repo, and others load it with
`KetabOCR.from_hub("v1", repo_id="you/your-repo")`.

## Benchmarks

**Our source of truth is the printed page.** The output copies what the book prints: its spacing, joined words
and vowel marks. Test-set labels do not always do that: in a check of 39 random OpenITI lines, 31 labels differ from
the page (dropped marks, words split that the page prints joined). Details, tables and how each test was run are
on the [model page](https://huggingface.co/iw4p/ketab-ocr#benchmarks).

Scanned books, scored against the same book's EPUB text:

![Scanned books](https://raw.githubusercontent.com/iw4p/ketab-ocr/main/assets/scanned_books.png)

Public test sets (official labels):

![Benchmarks](https://raw.githubusercontent.com/iw4p/ketab-ocr/main/assets/benchmarks.png)

OpenITI lines scored against their label and against the printed page:

![Label vs page](https://raw.githubusercontent.com/iw4p/ketab-ocr/main/assets/openiti_page_check.png)

## Limits

- Printed text only, one line at a time (no handwriting, no page layout yet); two-page scans must be cut into lines first.
- Small raised footnote numbers are often missed; Latin words inside a Persian line are weaker than Persian.
- A long run of the same digit (۰۰۰) can now and then lose one digit.

## Development

```bash
pip install -e ".[test]"
pytest
```

## License

Apache-2.0, code and models.
