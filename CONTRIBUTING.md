# Contributing to differentiable-alignment

differentiable-alignment is a library for sequence alignment on graphics cards with a
gradient, part of the stack of PROTEA (PROtein functional Embedding-based Annotation).
PROTEA is the open science platform of a doctoral thesis on protein function prediction.
Bug reports, questions and pull requests are welcome.

## Before you start

- Ask questions and report bugs in [issues](https://github.com/frapercan/differentiable-alignment/issues).
- Report security problems privately, as [SECURITY.md](SECURITY.md) explains.
- Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md).
- For a change larger than a fix, open an issue first, so that the design is agreed before
  the code is written.

## Branches

`develop` is the development branch and `main` holds released versions. Branch from
`develop`, name the branch by what it does (`feat/...`, `fix/...`, `docs/...`,
`chore/...`) and open the pull request against `develop`. Where `develop` does not exist
yet, branch from `main` and target `main`.

## Pull requests

- Open every pull request as a **draft**, and mark it ready for review only when it is
  complete and its checks pass. The maintainer merges pull requests.
- One purpose per pull request. Its description says why the change is made and how it
  was checked.
- Commit messages and descriptions are written in English and carry no attribution
  lines added by coding assistants (co-author trailers, session links, "generated with"
  footers); the `coauthor-guard` check fails a pull request that carries one.

## Local checks

Run what the continuous integration runs before you push:

```sh
python -m pip install --upgrade pip
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
pip install pytest==9.2.0 parasail==1.3.4
pip install -e .
pytest -q
```

## Writing

- English, with plain punctuation: no em-dashes, no typographic quotes.
- Descriptive names rather than acronyms. One concept keeps one name in code,
  documentation and data; the project's names are recorded in the
  [semantic model](https://github.com/frapercan/protein-function-prediction-semantic-model).

## Kernels

The continuous integration runs the PyTorch programme without a graphics card. The
Triton kernels need a card and Triton, so they are not exercised there: run the tests on
a card when you change them, and say so in the pull request.

## Licence

This repository is released into the public domain under the [Unlicense](LICENSE). By
contributing you agree that your contribution is released under the same licence.
