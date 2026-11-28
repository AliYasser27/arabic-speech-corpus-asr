# Submission exports

Some course portals only accept `.txt` files. Run:

```bash
python tools/export_code_as_txt.py --out submission/code_txt
```

This creates `submission/code_txt/**.txt` copies of every project `.py` file while preserving the folder structure. The original source files stay untouched.

For the doctor's "all code as .txt" request, upload the contents of `submission/code_txt/` together with the PDFs in `docs/`.
