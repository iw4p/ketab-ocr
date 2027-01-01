# Model files and versions

The models live on the Hugging Face Hub, in [iw4p/ketab-ocr](https://huggingface.co/iw4p/ketab-ocr). This page says
which files a release of the package uses, when a file may change, and what a reader file must look like, so that the
package, and apps that load the same files in other languages, always get the bytes they were tested with.

## Which files a release uses

- Every package release has a **Hub tag with the same name** (`v1.7.0`), on the Hub commit the release was tested with.
- `KetabOCR.from_hub()`, `load_models()` and the `ketab-ocr` command download from that tag. Without the tag on the
  Hub (a development version) they use `main`, as before.
- `revision=` (`--revision` on the command line) picks another tag, a branch or a commit: `revision="main"` for the
  newest files, `revision="v1.6.2"` for an older release's.

## When a file may change

- **A file under a release tag never changes.** A fix, even to a label inside a file, is a new commit and, with the next
  release, a new tag. The old tag keeps pointing at the old bytes.
- **A new or retrained model gets a new name** (`models/v11.onnx` next to `models/v10.onnx`), never the name of an existing one.
- `main` holds the newest files and may move at any time.

## Reader contract 1

What `models/<version>.onnx` must look like for code that reads it (`KetabOCR` here):

| | name | type and shape | meaning |
|---|---|---|---|
| input | `image` | float32 `[N, 1, 48, W]`, `W` a multiple of 4 | grey line images, ink 1, paper 0, right-padded with 0 |
| input | `widths` | int64 `[N]` | each image's width before padding |
| output | `logprobs` | float32 `[N, T, C]` | log-probabilities per time step; class 0 is the CTC blank |
| output | `lengths` | int64 `[N]` | valid time steps per image |

ONNX metadata: `alphabet` (JSON list, class `i` is `alphabet[i - 1]`), `line_height` (`48`) and `version` (`v10`).
Text is decoded greedily (best class per step, repeats and blanks dropped) and comes out left to right as printed.
A reader that breaks any of this has a higher contract number, and `config.json` says so.

## Reader contract 2

Contract 1 with one addition, from `v11` on: the alphabet can hold **U+E0F1**, a private character that is **never text**.
The reader writes it directly left of a raised note number. Code that decodes a reader itself must take it out of the
text (`text.replace("\ue0f1", "")`), or use it to know which numbers are raised, as `ketab_ocr/raised.py` does. Package
releases up to 1.8.1 don't know the character: use `v11` with 1.9.0 or newer. `v3` to `v10` never write it, so code for
contract 2 reads them too.

## `config.json`

Besides the default version and the model list, it says the highest contract the readers follow and what every file's
SHA-256 is, so a downloader can check what it got:

```json
{
  "contract": 2,
  "files": {"models/v11.onnx": "6812ad81…", "book/lines.onnx": "…"}
}
```

## Developing a new model

A checkout reads its own version's tag, which holds only released files. To test a model that is on `main` but not in a
release yet (`from_hub("v12")`), pass `revision="main"` (`--revision main`), or first bump the package version: a
version without a Hub tag falls back to `main`, with a warning.

## Releasing

1. Upload the model files to `main`, and test the package with them (`--revision main`, or with the new version
   already set; see above).
2. Tag the Hub commit the release was tested with, under the release's name, **before** the PyPI upload: a release
   published before its tag reads `main` (with only a warning), so its users wouldn't get the tested files.

   ```bash
   hf repos tag create iw4p/ketab-ocr v1.8.0 --revision <commit>
   ```
3. Release the package (`v1.8.0` on GitHub and PyPI).
