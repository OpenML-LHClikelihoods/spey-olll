# spey-OLLL

[![arxiv](https://img.shields.io/static/v1?style=plastic&label=arXiv&message=2307.06996&color=brightgreen)](https://arxiv.org/abs/2307.06996)
[![DOI](https://img.shields.io/static/v1?style=plastic&label=DOI&message=10.21468/SciPostPhys.16.1.032&color=blue)](https://scipost.org/10.21468/SciPostPhys.16.1.032)

<img src="https://raw.githubusercontent.com/SpeysideHEP/spey/main/docs/img/spey-plug-in.png" alt="Spey logo" style="float: right; margin-right: 20px" align="right" width=250px/>

`spey-olll` is a plug-in for the [`spey`](https://github.com/SpeysideHEP/spey) statistical
inference package that exposes likelihoods from
[OLLL](https://github.com/OpenML-LHClikelihoods/OLLL) (Open Library of Learned
Likelihoods from LHC experiments) through the standard `spey` interface.

OLLL provides profiled likelihood functions from LHC analyses, modelled with small
neural networks and distributed in the ONNX format. This plug-in wraps an ONNX-exported
OLLL model so that it can be loaded like any other `spey` backend and used to compute
exclusion limits, upper limits on the parameter of interest, and other statistical
quantities without needing to re-run the original, computationally expensive
statistical model.

## Installation

Install directly from the repository:

```bash
pip install -e .
```

The plug-in requires `spey`, `onnx`, and `onnxruntime`. Once installed, it registers
itself with `spey` under the entry point name `"olll"`, so it becomes available via
`spey.get_backend("olll")`.

## Usage

```python
import spey

# Signal yields per analysis region, matching the region names expected by the
# ONNX model.
regions = ["SR1cut_cuts-0", "SR2cut_cuts-0"]
sig_yields = {k: 10.0 for k in regions}

# Path to an ONNX file exported from OLLL (e.g. one of the models shipped in OLLL/).
onnxFile = "atlas-susy-2018-04.onnx"

pdf_wrapper = spey.get_backend("olll")
model = pdf_wrapper(sig_yields, onnxFile)

model.poi_upper_limit()
# 1.1257081038463128
```

Since `OLLLInterface` implements the standard `spey` backend interface, any other
`spey` functionality that relies on the likelihood (e.g. computing exclusion limits,
p-values, or the likelihood as a function of the signal strength) is available on
`model` as well.

## Acknowledgements

This plug-in wraps likelihood models produced by the OLLL project. See the
[OLLL repository](https://github.com/OpenML-LHClikelihoods/OLLL) for details on how
the neural-network likelihoods are trained and exported.
