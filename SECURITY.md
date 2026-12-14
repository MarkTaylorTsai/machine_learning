# Security policy

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's
[private vulnerability reporting](https://github.com/MarkTaylorTsai/machine_learning/security/advisories/new)
with steps to reproduce. You should get a reply within a week.

## Things to know

- `predict.py` can load `tokenizer.pickle`. Unpickling runs code, so only load pickle files you created
  yourself. New training runs write `tokenizer.json`, which is safe to load.
- Keras `.h5` model files can also contain code (for example `Lambda` layers). Only load models you trust.
