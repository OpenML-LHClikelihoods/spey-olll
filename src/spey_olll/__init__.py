"""
``spey`` plug-in for OLLL neural-network likelihoods.

This module registers the ``"olll"`` backend with ``spey``, allowing statistical
models trained with OLLL and exported to ONNX to be used through the ``spey``
interface for computing likelihoods, upper limits, and other statistical
quantities.

Example:

.. code-block:: python3

    >>> import spey
    >>> regions = ["SR1cut_cuts-0", "SR2cut_cuts-0"]
    >>> sig_yields = {k: 10.0 for k in regions}
    >>> pdf_wrapper = spey.get_backend("olll")
    >>> model = pdf_wrapper(sig_yields, onnxFile)
    >>> model.poi_upper_limit()
    1.1257081038463128
"""

import logging
from typing import Dict, List, Optional, Tuple
from collections.abc import Callable
import numpy as np
from spey.base import ModelConfig
from spey.base.backend_base import BackendBase
from spey.utils import ExpectationType
from spey.optimizer.core import fit
from ._version import __version__

# import sys

# sys.path.append(
#     "/Users/jackaraz/dev/MadAnalysis/spey-olll/OLLL"
# )  # Change before release, this is just for development purposes
from nnAdapter import NNAdapter

log = logging.getLogger("Spey")

# allow_negative_signal: bool = test_statistics in ["q", "qmu"]


class OLLLInterface(BackendBase):
    """
    ``spey`` backend interface wrapping an OLLL neural-network likelihood.

    This class exposes an ONNX-exported OLLL likelihood model to ``spey``
    through the :class:`~spey.base.backend_base.BackendBase` API, so that it
    can be retrieved with ``spey.get_backend("olll")`` and used like any other
    ``spey`` statistical model.

    Args:
        signal_yields (``Dict[str, float]``): Signal yields per analysis
          region.
        onnx_file (``str``): Path to the ONNX file containing the OLLL
          likelihood model.
        session_options (``Optional[Dict]``, default ``None``): Options
          forwarded to the ``onnxruntime`` inference session.
    """

    name = "olll"  # unique entry-point name
    version = __version__  # backend version string
    author = "Jack Araz"
    spey_requires = ">=0.2.7"  # minimum compatible spey version
    doi = []  # optional list of citable DOIs
    arXiv = []  # optional list of arXiv IDs

    def __init__(
        self,
        signal_yields: dict[str, float],
        onnx_file: str,
        session_options: dict | None = None,
    ):
        """
        Initialise the OLLL backend.

        Args:
            signal_yields (``Dict[str, float]``): Signal yields per analysis
              region. Keys must match the region names used by the ONNX model.
            onnx_file (``str``): Path to the ONNX file containing the OLLL
              likelihood model.
            session_options (``Optional[Dict]``, default ``None``): Options
              forwarded to the ``onnxruntime`` inference session.
        """
        self.signal_yields = signal_yields
        self.adapter = NNAdapter(onnx_file, session_options=session_options or {})
        self.background_yields = self.adapter.onnxMeta["bkg_yields"]

    @property
    def is_alive(self) -> bool:
        """
        Check if the model has non-zero signal yield in any region.

        Returns:
            ``bool``:
            ``True`` if at least one region has a positive signal yield,
            ``False`` otherwise.
        """
        for _, value in self.signal_yields.items():
            if value > 0:
                return True
        return False

    def config(
        self,
        allow_negative_signal: bool = True,
        poi_upper_bound: float = 10.0,
    ) -> ModelConfig:
        r"""
        Return the model configuration used by the optimiser.

        This **abstract** method must be implemented by every backend.  It communicates
        the parameter structure of the model to the ``spey`` optimiser: how many
        parameters there are, which index belongs to the parameter of interest (POI)
        :math:`\mu`, what sensible initial values are, and what bounds to apply.

        Args:
            allow_negative_signal (``bool``, default ``True``): When ``True``, the lower
              bound of the POI is set to
              :attr:`~spey.base.model_config.ModelConfig.minimum_poi`; when ``False``
              the lower bound is forced to ``0.0`` so that :math:`\hat\mu \geq 0`.
            poi_upper_bound (``float``, default ``10.0``): Upper bound applied to the
              POI :math:`\mu` during optimisation.

        Returns:
            ~spey.base.model_config.ModelConfig:
            Configuration object containing the POI index, minimum POI value,
            suggested initialisation parameters, and suggested parameter bounds
            for the optimiser.
        """
        minimum_poi = -np.inf if allow_negative_signal else 0.0
        return ModelConfig(
            poi_index=0,
            minimum_poi=minimum_poi,
            suggested_init=[1],
            suggested_bounds=[(minimum_poi, poi_upper_bound)],
            parameter_names=["mu"],
        )

    def _loglikelihood_builder(
        self,
        expected: ExpectationType = ExpectationType.observed,
        asimov: bool = False,
        negative: bool = True,
    ) -> Callable[[np.ndarray], float]:
        """
        Build the (negative) log-likelihood function for the model.

        Args:
            expected (~spey.ExpectationType): Selects which dataset to use when
              ``data`` is ``None``.

              * :obj:`~spey.ExpectationType.observed`: Use the observed data
                (post-fit, default).
              * :obj:`~spey.ExpectationType.aposteriori`: Use the observed data with
                post-fit nuisance treatment.
              * :obj:`~spey.ExpectationType.apriori`: Use the background-only
                prediction (pre-fit / SM hypothesis).

            asimov (``bool``, default ``False``): If ``True``, evaluate the
              likelihood on the Asimov dataset instead of the observed one.
            negative (``bool``, default ``True``): If ``True``, the returned
              function computes the negative log-likelihood; if ``False``, it
              computes the log-likelihood.

        Returns:
            ``Callable[[np.ndarray], float]``:
            Function that takes an array of POI values and returns the
            (negative) log-likelihood evaluated at those values.
        """
        tag = "A" if asimov else ""
        multip = 1.0 if negative else -1.0

        def negloglikelihood_wrapper(pars: np.ndarray) -> float:
            if expected in [ExpectationType.observed, ExpectationType.aposteriori]:
                llhds = self.adapter.predict(
                    {k: self.signal_yields[k] * pars[0] for k in self.signal_yields},
                    yields_are_signal_yields=True,
                    obs_as_bg=None,
                )
                return multip * llhds[f"nll{tag}_obs_1"]
            else:
                llhds = self.adapter.predict(
                    {k: self.signal_yields[k] * pars[0] for k in self.signal_yields},
                    yields_are_signal_yields=True,
                    obs_as_bg=[],
                )
                return multip * llhds[f"nll{tag}_exp_1"]

        return negloglikelihood_wrapper

    def get_logpdf_func(
        self,
        expected: ExpectationType = ExpectationType.observed,
        **kwargs,
    ) -> Callable[[np.ndarray], float]:
        """
        Return the log-probability density function (logpdf) for the model.

        Args:
            expected (~spey.ExpectationType): Selects which dataset to use when
              ``data`` is ``None``.

              * :obj:`~spey.ExpectationType.observed`: Use the observed data
                (post-fit, default).
              * :obj:`~spey.ExpectationType.aposteriori`: Use the observed data with
                post-fit nuisance treatment.
              * :obj:`~spey.ExpectationType.apriori`: Use the background-only
                prediction (pre-fit / SM hypothesis).

            kwargs: Additional keyword arguments (unused, kept for interface
              compatibility with ``spey``).

        Returns:
            ``Callable[[np.ndarray], float]``:
            Function that takes an array of POI values and returns the
            log-likelihood evaluated at those values.
        """
        return self._loglikelihood_builder(expected=expected, negative=False)

    def asimov_negative_loglikelihood(
        self,
        poi_test: float = 1.0,
        expected: ExpectationType = ExpectationType.observed,
        **kwargs,
    ) -> float:
        """
        Return the negative log-likelihood for the asimov dataset.

        Args:
            poi_test (``float``, default ``1.0``): Value of the parameter of
              interest (POI) :math:`\\mu` at which to evaluate the
              likelihood.
            expected (``ExpectationType``, default ``ExpectationType.observed``): Selects
              which Asimov dataset to use (observed-like or background-only);
              see :func:`~spey_olll.OLLLInterface._loglikelihood_builder` for
              details.
            kwargs: Additional keyword arguments (unused, kept for interface
              compatibility with ``spey``).

        Returns:
            ``float``:
            Negative log-likelihood of the Asimov dataset evaluated at
            ``poi_test``.
        """
        return self._loglikelihood_builder(expected=expected, asimov=True)(
            np.array([poi_test])
        )

    def minimize_asimov_negative_loglikelihood(
        self,
        expected: ExpectationType = ExpectationType.observed,
        test_statistics: str = "qtilde",
        init_pars: list[float] | None = None,
        par_bounds: list[tuple[float, float]] | None = None,
        **kwargs,
    ) -> tuple[float, np.ndarray]:
        """
        Minimize the negative log-likelihood computed on the Asimov dataset.

        Args:
            expected (``ExpectationType``, default ``ExpectationType.observed``): Selects
              which Asimov dataset to use (observed-like or background-only);
              see :func:`~spey_olll.OLLLInterface._loglikelihood_builder` for
              details.
            test_statistics (``str``, default ``"qtilde"``): Test statistic
              that determines whether negative signal strengths are allowed
              during minimization. ``"q"`` and ``"qmu"`` allow
              :math:`\\hat\\mu < 0`; any other value forces
              :math:`\\hat\\mu \\geq 0`.
            init_pars (``Optional[List[float]]``, default ``None``): Initial
              parameter values passed to the optimiser. If ``None``, the
              values suggested by :func:`~spey_olll.OLLLInterface.config` are
              used.
            par_bounds (``Optional[List[Tuple[float, float]]]``, default ``None``): Parameter
              bounds passed to the optimiser. If ``None``, the bounds
              suggested by :func:`~spey_olll.OLLLInterface.config` are used.
            kwargs: Additional keyword arguments (unused, kept for interface
              compatibility with ``spey``).

        Returns:
            ``Tuple[float, np.ndarray]``:
            Best-fit value of the parameter of interest and the negative
            log-likelihood evaluated at the minimum.
        """
        allow_negative_signal: bool = test_statistics in ["q", "qmu"]

        fit_opts = {
            "func": self._loglikelihood_builder(expected=expected, asimov=True),
            "do_grad": False,
            "model_configuration": self.config(
                allow_negative_signal=allow_negative_signal
            ),
            "logpdf": self._loglikelihood_builder(
                expected=expected, asimov=True, negative=False
            ),
        }

        logpdf, fit_param = fit(
            **fit_opts, initial_parameters=init_pars, bounds=par_bounds
        )

        return fit_param[0], -logpdf
