# Ketab OCR – Persian OCR

Fast, accurate OCR for printed Persian text lines. Small (5.6 M parameters), runs on CPU with ONNX Runtime,
about 50 lines per second on a laptop.

```bash
pip install ketab-ocr
```

```python
from ketab_ocr import KetabOCR

ocr = KetabOCR.from_hub()                 # downloads the model once (v3, default)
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

Each image below is read with the default model (`v3`):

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
ocr = KetabOCR.from_hub("v4")
ocr = KetabOCR("path/to/v3.onnx")         # or a local file
```

| version | note |
|---|---|
| `v3` | default; best on modern print and numbers |
| `v4` | best on mixed fonts and old books; a zero drawn as a small circle can be read as ۵ |

## Train on your own data

Fine-tune a released model on your own line images (a laptop is enough for a few thousand lines):

```bash
git clone https://github.com/iw4p/ketab-ocr && cd ketab-ocr
pip install -r train/requirements.txt
python train/finetune.py --data my_lines --out my-model.onnx
```

`my_lines/labels.tsv` lists one image per line: `<file name><TAB><text>`. The script starts from `v3`
(`--base v4` or a `.safetensors` file from an earlier run also work), keeps the best epoch and writes
`my-model.onnx` for the library plus `my-model.safetensors` to fine-tune further.

```python
ocr = KetabOCR("my-model.onnx")
```

You can share it on Hugging Face as `models/v1.onnx` in your own repo, and others load it with
`KetabOCR.from_hub("v1", repo_id="you/your-repo")`.

## Benchmarks

Character error rate on public test sets (lower is better). Details and the full table are on the
[model page](https://huggingface.co/iw4p/ketab-ocr#benchmarks).

![Benchmarks](https://raw.githubusercontent.com/iw4p/ketab-ocr/main/assets/benchmarks.png)

## Limits

- Printed text only, one line at a time (no handwriting, no page layout yet).
- A long run of the same digit (۰۰۰) can now and then lose one digit.

## Development

```bash
pip install -e ".[test]"
pytest
```

## License

Apache-2.0, code and models.
