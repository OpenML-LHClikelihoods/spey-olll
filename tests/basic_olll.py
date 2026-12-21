"""Test likelihood values"""

from hep_olll.nnAdapter import NNAdapter
import spey, os
import numpy as np
from pathlib import Path


def test_likelihoods():
    script_dir = str(Path(__file__).resolve().parent)
    onnxFile = script_dir + "/atlas-susy-2018-04.onnx"
    print(onnxFile, type(onnxFile) in [bytes, str, os.PathLike])

    assert isinstance(str(onnxFile), str), "FAK"
    adapter = NNAdapter(str(onnxFile), session_options={})
    bkg_yields = adapter.onnxMeta["bkg_yields"]
    sig_yields = {k: 0.0 for k in bkg_yields}
    ret = adapter.predict(sig_yields, yields_are_signal_yields=True)

    pdf_wrapper = spey.get_backend("olll")
    model = pdf_wrapper(sig_yields, onnxFile)

    assert np.isclose(model.likelihood(1), ret["nll_obs_1"])
