from __future__ import annotations

import os
from pathlib import Path
from re import T
from typing import Any, Callable, Optional, Sequence
from lmfit.parameter import Parameters
import warnings

import numpy as np
from numpy.lib.function_base import disp
import scipy.fft
import scipy.optimize
import statsmodels.api as sm
import lmfit
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from statsmodels.regression.rolling import RollingOLS

from joblib import Parallel, delayed
from numba import njit, objmode, prange
from numba.typed import Dict
from numba.core import types

from tqdm.auto import tqdm

from ddm.image.frame import Framestack
from ddm.utils import log_spaced

CPU_COUNT = os.cpu_count()

# Most of this code is lifted shamelessly from https://github.com/MathieuLeocmach/DDM


# @jit(parallel=True)
def ddm(
    stack: Framestack,
    n_taus: Sequence[int],
    max_couples: int = 100,
    progress_bar: bool = True,
):
    radial_average = RadialAverager(stack.shape)

    iqtaus = np.zeros([len(n_taus), len(radial_average.pixel_density)])

    for i, n_tau in tqdm(enumerate(n_taus), total=len(n_taus), disable=not progress_bar):
        time_averaged = time_average(stack, n_tau, max_couples=max_couples)
        iqtaus[i] = radial_average(time_averaged)

    return iqtaus


@njit(parallel=True)
def differential_spectrum(frame1: np.ndarray, frame2: np.ndarray, workers: int = 0) -> np.ndarray:
    """
    This performs an FFT on the difference between the two frames.
    """
    # Todo: CuFFT
    if workers == 0:
        workers = CPU_COUNT

    diff: np.ndarray = frame1 - frame2

    with objmode(transformed="complex128[:, :]"):
        transformed = scipy.fft.fft2(diff, overwrite_x=True, workers=workers)

    absed = np.abs(transformed)
    squared = np.square(absed)

    return squared


# @jit(parallel=True, forceobj=True)
def time_average(
    stack: Framestack, n_tau: int, max_couples: int = 300, workers: int = 0
) -> np.ndarray:
    if workers == 0:
        workers = CPU_COUNT

    # How many frames to increment by
    increment = max([(len(stack) - n_tau) // max_couples, 1])

    # Precompute all initial times
    initial_times = np.arange(0, len(stack) - n_tau, increment)

    # This will be parallized by Numba
    sums = Parallel(n_jobs=workers)(
        delayed(differential_spectrum)(stack[t], stack[t + n_tau]) for t in initial_times
    )

    avg_fft = np.sum(sums, axis=0)

    # avg_fft = np.zeros(stack.shape[0])

    # for i in prange(len(initial_times)):
    #     t = initial_times[i]
    #     avg_fft += differential_spectrum(stack[t], stack[t + n_tau])

    return avg_fft / len(initial_times)


class RadialAverager(object):
    """Radial average of a 2D array centred on (0,0), like the result of fft2d."""

    def __init__(self, shape: tuple[int, int]) -> None:
        """
        A RadialAverager instance can process only arrays of a given shape,
        fixed at instanciation.
        """
        self.shape = shape

        if len(shape) != 2:
            raise ValueError("Invalid shape.")

        # Calculate a matrix of distances in frequency space
        self.dists = np.sqrt(
            np.fft.fftfreq(shape[0])[:, None] ** 2 + np.fft.fftfreq(shape[1])[None, :] ** 2
        )

        # Dump the cross
        self.dists[0] = 0
        self.dists[:, 0] = 0

        # Discretize distances into bins
        self.bins = np.arange(max(shape) // 2 + 1) / float(max(shape))

        # Number of pixels at each distance
        self.pixel_density = np.histogram(self.dists, self.bins)[0]

    def __call__(self, spectrum: np.ndarray) -> np.ndarray:
        """Perform and return the radial average of the spectrum"""
        assert spectrum.shape == self.dists.shape

        hw = np.histogram(self.dists, self.bins, weights=spectrum)[0]

        return hw / self.pixel_density


class DDM:
    T_MAX: int = -6

    def __init__(
        self,
        stack: Framestack,
        framerate: float,
        micrometre_per_pixel: float,
        workers: Optional[int] = None,
    ) -> None:
        self.stack = stack
        self.framerate = framerate
        self.micrometre_per_pixel = micrometre_per_pixel

        self.taus: Optional[np.ndarray] = None
        self.iqtaus: Optional[np.ndarray] = None
        self.tau_range: Optional[tuple[int, int]] = None

        self.workers: int = workers or os.cpu_count()

        self.radial_averager = RadialAverager(stack.shape)

    def _require_attr(self, attr: str) -> None:
        if getattr(self, attr) is None:
            msg = (
                "DDM object is in illegal state for requested operation. " f"`{attr}`` must be set."
            )

            raise ValueError(msg)

    @classmethod
    def from_folder(
        cls: DDM,
        folder: Path,
        framerate: float,
        micrometre_per_pixel: float,
        glob_pattern: str = "*.pgm",
    ) -> DDM:

        stack = Framestack.from_folder(folder, glob_pattern=glob_pattern)

        return cls(stack, framerate, micrometre_per_pixel)

    def get_differential_spectrum(self, idx1: int, idx2: int) -> np.ndarray:
        diff = differential_spectrum(self.stack[idx1], self.stack[idx2], workers=self.workers)

        return diff

    def plot_differential_spectrum(
        self, differential_spectrum: np.ndarray, brightness: float = 1.0
    ) -> Figure:
        fig = plt.figure()
        plt.imshow(
            scipy.fft.fftshift(differential_spectrum),
            "hot",
            vmin=0.0,
            vmax=differential_spectrum.max() / brightness,
        )

        return fig

    def get_time_average(self, n_tau: int, *, max_couples: int = 50) -> np.ndarray:
        average = time_average(
            self.stack, n_tau=n_tau, max_couples=max_couples, workers=self.workers
        )

        return average

    def plot_time_average(self, average: np.ndarray, brightness: float = 1.0) -> Figure:
        fig = plt.figure()
        plt.imshow(
            scipy.fft.fftshift(average),
            "hot",
            vmin=0.0,
            vmax=average.max() / brightness,
        )

        return fig

    def get_radial_average(self, matrix: np.ndarray) -> np.ndarray:
        if self.radial_averager.shape != self.stack.shape:
            self.radial_averager = RadialAverager(self.stack.shape)

        average = self.radial_averager(matrix)

        return average

    def plot_radial_average(self, average_array: np.ndarray) -> Figure:
        fig = plt.Figure()

        plt.xscale("log")
        plt.yscale("log")
        plt.plot(average_array)

        return fig

    def get_log_spaced_taus(self, taus_per_decade: int = 25) -> Sequence[int]:
        return log_spaced(len(self.stack), taus_per_decade)

    def tau_to_time(self, tau: int) -> float:
        return tau / self.framerate

    def taus_to_times(self, taus: np.ndarray) -> np.ndarray:
        return taus / self.framerate

    def iqtaus_to_qs(self, iqtaus: Optional[np.ndarray] = None) -> np.ndarray:
        if iqtaus is None:
            iqtaus = self.iqtaus

        nqs = iqtaus.shape[-1]
        qs = 2 * np.pi / (2 * nqs * self.micrometre_per_pixel) * np.arange(nqs)

        return qs

    # TODO: Change to run_ddm
    def analyse(
        self, taus: Sequence[int], *, max_couples: int = 50, progress_bar: bool = True
    ) -> np.ndarray:
        iqtaus = ddm(self.stack, taus, max_couples=max_couples, progress_bar=progress_bar)

        self.taus = taus

        self.iqtaus = iqtaus

        return iqtaus

    # Post analyse tools

    @staticmethod
    def _isf_polydisperse(
        parameters: Sequence[Any], taus: Sequence[float], dispersity_order: int
    ) -> Callable:
        r"""
        Args:
            dispersity_order: 1 is monodisperse, 2 is bidisperse, etc
            ...

        $$
        I(q, τ) = A(q) * \qty[1 - f(q, τ)] + B(q)
        $$

        Where, for Brownian Motion in monodisperse solutions:
        $$
        f(q, τ) = \exp{\frac{-τ}{τ_c(q)}}
        $$

        For higher order dispersity solutions f(q, τ) is just sum of $n$ f(q, τ's)

        I.e. second order:
        $$
        f(q, τ) = α_1 * \exp{\frac{-τ}{τ_1(q)}} + α_2 * \exp{\frac{-τ}{τ_2(q)}}
        $$

        $$
        And Σα_i = 1
        $$

        α's are then proportional to the relative amplitude of the signal produced by
        each particle.

        We fit one Fourier Mode at a time.

        Our parameters are:
        [0]: A
        [1]: B
        [2]: tau_i's

        """
        print(f"Dispersity order: {dispersity_order}")

        print("taus:")
        print(taus)

        print("Parameters")
        print(parameters)
        A = parameters[0]
        B = parameters[1]

        # Equations for constraint on alphas
        alphas = parameters[2 : 2 + dispersity_order]
        print("Alphas")
        print(alphas)

        tau_cs = parameters[2 + dispersity_order : 2 + dispersity_order + 1 + dispersity_order]
        print("Tau CS")
        print(tau_cs)

        fs_inners = (-np.tile(taus, (2, 1)).T / tau_cs).T
        print("fs_inners")
        print(fs_inners)

        fs = np.exp(fs_inners)
        print("fs")
        print(fs)

        # fs = alphas * np.exp(-taus / tau_cs)

        # f = np.sum(alphas * np.exp(-taus / tau_cs))

        I = A * (1 - fs) + B

        print("I")
        print(I)

        # Compute alphas constraint
        for i in range(len(alphas)):
            alpha_constraints = 1 - np.sum(np.delete(alphas, i))

        print(alpha_constraints)

        return I

    @staticmethod
    def _isf_fitter_poly(
        parameters: Sequence[Any], taus: Sequence[float], dispersity_order: int, log_iqtau: Any
    ) -> Any:
        x = np.log(DDM._isf_polydisperse(parameters, taus, dispersity_order)) - log_iqtau

        return x

    @staticmethod
    def _log_isf_monodisperse(parameters: Sequence[Any], taus: Sequence[float]) -> np.ndarray:
        r"""
        $$
        I(q, τ) = A(q) * \qty[1 - f(q, τ)] + B(q)
        $$

        Where, for Brownian Motion:
        $$
        f(q, τ) = \exp{\frac{-τ}{τ_c(q)}}
        $$

        We fit one Fourier Mode at a time.

        Our parameters are:
        [0]: A
        [1]: B
        [2]: tau_c

        """
        A = parameters[0]
        B = parameters[1]
        tau_c = parameters[2]

        f = np.exp(-taus / tau_c)
        # print(f)

        I = A * (1 - f) + B
        # print(I)

        return np.log(I)

    @staticmethod
    def _isf_fitter(parameters: Sequence[Any], taus: Sequence[float], log_iqtau: Any) -> Any:
        x = DDM._log_isf_monodisperse(parameters, taus) - log_iqtau

        return x

    def fit_image_structure_functions_polydisperse(
        self, dispersity_order: int
    ) -> tuple[np.ndarray, np.ndarray]:
        self._require_attr("iqtaus")
        self._require_attr("taus")

        nqs = self.iqtaus.shape[-1]
        times = self.taus_to_times(self.taus)

        params = np.zeros([nqs, 2, dispersity_order, dispersity_order])  # 2 + 2n params
        fitting_matrix = np.zeros(self.iqtaus[: self.T_MAX].T.shape)

        for iq, iqtau in enumerate(self.iqtaus[: self.T_MAX].T):
            initial_guess = np.array(
                [
                    [iqtau.ptp(), iqtau.min()],
                    [1.0 / dispersity_order] * dispersity_order,
                    [1] * dispersity_order,
                ]
            ).flatten()

            print("Initial guess:")
            print(initial_guess)

            print("Iqtau")
            print(iqtau)

            params[iq] = scipy.optimize.leastsq(
                self._isf_fitter_poly,
                initial_guess,
                args=(times[: self.T_MAX], dispersity_order, np.log(iqtau)),
            )[0]

            fitting_matrix[iq] = np.exp(self._log_ddm(params[iq], times[: self.T_MAX]))

        self.isf_fits = fitting_matrix
        self.isf_params = params

        # Return last params for inspection
        return (fitting_matrix, params)

    def fit_image_structure_functions_lmfit(
        self, dispersity_order: int,
        method_sequence: Optional[list[str]] = None
    ) -> tuple[np.ndarray, np.ndarray]:
        # self.T_MAX = 0
        t_max = self.T_MAX

        if not method_sequence:
            method_sequence = ["leastsq"]

        self._require_attr("iqtaus")
        self._require_attr("taus")

        times = self.taus_to_times(self.taus)

        # @njit
        # def get_idx_range(var_type, i, j) -> tuple[int, int]:
        # Packing order:
        # Where j runs from 0 -> J
        # Where i runs from 0 -> I
        # A_{0-J}
        # B_{0-J}
        # tau_c_0_{0-J}
        # alpha_{0-I}_{0-J}

        # @njit(parallel=True)

        def fitter2(
            a_array: np.ndarray,
            b_array: np.ndarray,
            tau_c_0_array: np.ndarray,
            alpha_array: np.ndarray,
            beta_array: np.ndarray,
            times: np.ndarray,
        ):
            F = intermediate_scattering_function2(
                tau_c_0_array, alpha_array, beta_array, times
            )

            # I = A * (1 - F) + B
            # y1 =  1 - F
            y1 = (1 - F)

            # y2 = A * (1 - F)
            y2 = np.einsum("j,jk->jk",a_array, y1)

            # I = A * (1 - F) + B
            I = y2 + b_array[:, None]

            return I

        def intermediate_scattering_function2(
            tau_c_0_array: np.ndarray,
            alpha_array: np.ndarray,
            beta_array: np.ndarray,
            times: np.ndarray,
        ):
            r"""
            This is a single $f_i(q, t) = α_i * \exp(-\frac{t}{{γ_i ⋅ τ_ci})
            """
            # α * exp(-t/(β * τ_c))
            # x1 = β * τ_c
            x1 = tau_c_0_array * beta_array[:, np.newaxis]

            # x2 = exp(-t/(β * τ_c))
            x2 = np.exp(-times / x1[:, :, np.newaxis])

            # x3 = A * exp(-t(β * τ_c))
            x3 = np.einsum("ji,ijt->ijt", alpha_array, x2)


            # sum over i's
            F = np.sum(x3, 0)

            return F

        def objective2(
            times: np.ndarray,
            a_array: np.ndarray,
            b_array: np.ndarray,
            tau_c_0_array: np.ndarray,
            alpha_array: np.ndarray,
            beta_array: np.ndarray,
            dispersity_order: int,
            iqtaus,
            t_max,
        ):
            residuals = 0.0 * iqtaus[:t_max].T

            for j, iqtau in enumerate(iqtaus[:t_max].T):
                # j is the idx of the q we are using

                experimental_data = iqtau.T
                log_experimental_data = np.log(experimental_data)

                guess = fitter2(
                    a_array,
                    b_array,
                    tau_c_0_array,
                    alpha_array,
                    beta_array,
                    times[:t_max],
                    dispersity_order,
                )
                log_guess = np.log(guess)

                residuals[j, :] = log_experimental_data - log_guess
                # residuals[j, :] = guess - experimental_data

            # print(experimental_data)
            # print(guess)
            return residuals.T.flatten()

        def fitter(
            params: Parameters,
            times: np.ndarray,
            j: int,
            dispersity_order: int,
        ):

            A = params[f"A_{j}"]
            B = params[f"B_{j}"]

            F = np.zeros(times.shape)

            for i in prange(dispersity_order):
                F += intermediate_scattering_function(params, times, j, i)

            I = A * (1 - F) + B

            return I

        # @njit
        def intermediate_scattering_function(params: Parameters, times: np.ndarray, j: int, i: int):
            r"""
            This is a single $f_i(q, t) = α_i * \exp(-\frac{t}{{γ_i ⋅ τ_ci})
            """
            tau_c_0 = params[f"tau_c_{j}_0"]

            alpha_i = params[f"alpha_{j}_{i}"]
            beta_i = params[f"beta_{i}"]

            f_i = alpha_i * np.exp(-times / (beta_i * tau_c_0))

            return f_i

        # @njit(parallel=True)
        def objective(params: Parameters, times, dispersity_order, iqtaus, t_max):
            residuals = 0.0 * iqtaus[:t_max].T

            for j, iqtau in enumerate(iqtaus[:t_max].T):
                # j is the idx of the q we are using

                experimental_data = iqtau.T
                log_experimental_data = np.log(experimental_data)

                guess = fitter(params, times[:t_max], j, dispersity_order)
                log_guess = np.log(guess)

                residuals[j, :] = log_experimental_data - log_guess
                # residuals[j, :] = guess - experimental_data

            # print(experimental_data)
            # print(guess)
            return residuals.T.flatten()

        # def objective_flat(params: np, times, dispersity_order, iqtaus, t_max):
        #     residuals = 0.0 * iqtaus[:t_max].T

        #     for j, iqtau in enumerate(iqtaus[:t_max].T):
        #         # j is the idx of the q we are using

        #         experimental_data = iqtau.T
        #         log_experimental_data = np.log(experimental_data)

        #         guess = fitter(params, times[:t_max], j, dispersity_order)
        #         log_guess = np.log(guess)

        #         residuals[j, :] = log_experimental_data - log_guess
                # residuals[j, :] = guess - experimental_data

            # print(experimental_data)
            # print(guess)
            return residuals.T.flatten()

        def objective_wrapper(params: Parameters, raw_iqtaus, times, dispersity_order):
            t_max = -6
            iqtaus = raw_iqtaus[:t_max]

            params_flat_arr = np.array(list(params.valuesdict().values()))
            # print(params_flat_arr)

            nqs = iqtaus.shape[-1]

            idx = 0

            size = dispersity_order
            beta_array = params_flat_arr[idx:idx + size]
            idx += size

            size = nqs
            a_array = params_flat_arr[idx:idx + size]
            idx += size

            size = nqs
            b_array = params_flat_arr[idx:idx + size]
            idx += size

            size = nqs
            tau_c_0_array = params_flat_arr[idx:idx + size]
            idx += size

            size = nqs * dispersity_order
            alpha_array = params_flat_arr[idx:idx + size]
            alpha_array = alpha_array.reshape(nqs, dispersity_order)
            idx += size

            guess = fitter2(
                a_array,
                b_array,
                tau_c_0_array,
                alpha_array,
                beta_array,
                times[:t_max],
            )

            log_guess = np.log(guess)
            log_experiment = np.log(iqtaus.T)

            residuals = log_experiment - log_guess

            return residuals.ravel()


        fit_params = lmfit.Parameters()

        # NOTE: ORDER MATTERS FOR UNRAVELING!
        # Must come in order:
        # betas
        # A's

        ### beta's
        # Make one beta per dispersity order
        # with first beta constrained to one
        for i in range(dispersity_order):
            # WLOG first tau_c_j_0 can be largest tau due to commutative property
            fit_params.add(f"beta_{i}", value = 0.5 ** i, min=0.0, max=1.0)

        fit_params["beta_0"].expr = "1"

        ### A's
        for j, iqtau in enumerate(self.iqtaus[:t_max].T):
            # A, optical transfer
            fit_params.add(f"A_{j}", value=iqtau.ptp(), min=0.0)

        ### B's
        for j, iqtau in enumerate(self.iqtaus[:t_max].T):
            # B, noise
            fit_params.add(f"B_{j}", value=iqtau.min(), min=0.0)

        ### tau_c_0's
        for j, iqtau in enumerate(self.iqtaus[:t_max].T):
            fit_params.add(f"tau_c_{j}_0", value=1.0, min=0.0, max=100.0)


        ### Alphas
        for j, iqtau in enumerate(self.iqtaus[:t_max].T):
            # j is the idx of the q we are using
            for i in range(dispersity_order):
                # i is the idx of the dispersity
                for i in range(dispersity_order):
                    fit_params.add(
                        f"alpha_{j}_{i}",
                        value=1.0 / dispersity_order,
                        min=0.0,
                        max=1.0,
                    )

                other_alphas = [f"alpha_{j}_{i}" for i in range(dispersity_order) if i != 0]
                fit_params[f"alpha_{j}_0"].expr = f"1-{'-'.join(['0', *other_alphas])}"



        # isf_model = lmfit.Model(objective2)
        # model_params = isf_model.make_params()

        # isf_model.fit()

        # print(f'independent variables: {isf_model.independent_vars}')
        # print(isf_model.param_names)
        # print(model_params)

        # fit_params.pretty_print()

        # try:
        # array_fit = lmfit.minimize(
        #     objective_wrapper,
        #     fit_params,
        #     method="leastsq",
        #     args=(self.iqtaus, times, dispersity_order),
        #     max_nfev=10000
        # )

        # return array_fit
        # except:
            # pass
        # return


        for k, method in enumerate(method_sequence):
            print(f"Doing fit {k+1}/{len(method_sequence)} using method `{method}`...")

            fit = lmfit.minimize(
                objective,
                fit_params,
                method=method,
                nan_policy="propagate",
                args=(times, dispersity_order, self.iqtaus, t_max),
                max_nfev=10000
            )

            fit_params = fit.params

        print("Done.")
        return fit

        # method2 = "leastsq"
        # print(f"Doing another fit based on result from last fit using {method2}")
        # # Try Least-squares using params found by Nelder-Mead
        # fit2 = lmfit.minimize(
        #     objective,
        #     fit1.params,
        #     method=method2,
        #     nan_policy="propagate",
        #     args=(times, dispersity_order, self.iqtaus, t_max),
        # )

        fit2 = fit1

        return fit2

    def fit_image_structure_functions(self) -> tuple[np.ndarray, np.ndarray]:
        self._require_attr("iqtaus")
        self._require_attr("taus")

        nqs = self.iqtaus.shape[-1]
        times = self.taus_to_times(self.taus)

        params = np.zeros([nqs, 3])  # 3 params
        fitting_matrix = np.zeros(self.iqtaus[: self.T_MAX].T.shape)

        for iq, iqtau in enumerate(self.iqtaus[: self.T_MAX].T):
            params[iq] = scipy.optimize.leastsq(
                self._isf_fitter,
                [iqtau.ptp(), iqtau.min(), 1],
                args=(times[: self.T_MAX], np.log(iqtau)),
            )[0]

            fitting_matrix[iq] = np.exp(self._log_isf_monodisperse(params[iq], times[: self.T_MAX]))

        self.isf_fits = fitting_matrix
        self.isf_params = params

        # Return last params for inspection
        return (fitting_matrix, params)

    def plot_image_structure_function_params(self) -> Figure:
        self._require_attr("iqtaus")
        self._require_attr("isf_params")

        qs = self.iqtaus_to_qs(iqtaus=self.iqtaus)

        fig = plt.figure()
        fig.set_size_inches(10, 10)

        plt.plot(qs, self.isf_params[:, 0], "o")  # A
        plt.plot(qs, self.isf_params[:, 1], "o")  # B

        plt.xscale("log")
        plt.yscale("log")

        plt.xlabel(r"$q\,(\mu m^{-1})$")
        plt.ylabel(r"$A(q),\, B(q)$")

        return fig

    @staticmethod
    def _calculate_delta_t_qs(tau_range: tuple[int, int], num_delta_t_lines: int) -> np.ndarray:
        delta_t_qs = np.logspace(
            np.log10(tau_range[0]), np.log10(tau_range[1]), num_delta_t_lines, base=10
        ).astype(int)

        return delta_t_qs

    def plot_image_structure_functions(
        self,
        tau_range: Optional[tuple[int, int]] = None,
        *,
        q_interval: int = 5,
        num_delta_t_lines: int = 10,
    ) -> Figure:
        if tau_range is None:
            self._require_attr("tau_range")
            tau_range = self.tau_range

        self._require_attr("iqtaus")
        self._require_attr("taus")
        self._require_attr("isf_fits")

        times = self.taus_to_times(self.taus)
        qs = self.iqtaus_to_qs(self.iqtaus)

        fig = plt.figure()
        fig.set_size_inches(20, 8)

        # Plot ISF for various $q$ as a function of time deltas
        ax1 = plt.subplot(1, 2, 1)
        for i in range(0, len(times[: self.T_MAX]), q_interval):
            plt.plot(
                qs,
                self.iqtaus[i] / 512 ** 2,
                "o",
                color=plt.cm.autumn(i / float(len(times[: self.T_MAX]))),
            )
            plt.plot(qs, self.isf_fits[:, i] / 512 ** 2, "-k")

        plt.xscale("log")
        plt.yscale("log")
        plt.ylabel(r"$\mathcal{D}$")
        plt.xlabel(r"$q\,(\mu m^{-1})$")

        ax2 = plt.subplot(1, 2, 2, sharey=ax1)

        delta_t_qs = self._calculate_delta_t_qs(
            tau_range=tau_range, num_delta_t_lines=num_delta_t_lines
        )

        for i, iq in enumerate(delta_t_qs):
            plt.plot(
                times[: self.T_MAX],
                self.iqtaus[: self.T_MAX, iq] / 512 ** 2,
                "o",
                color=plt.cm.autumn(i / 10.0),
            )
            plt.plot(times[: self.T_MAX], self.isf_fits[iq] / 512 ** 2, "-k")

        plt.xscale("log")
        plt.xlabel(r"$\Delta t\,(s)$")
        plt.setp(ax2.get_yticklabels(), visible=False)

        fig.suptitle("Image Structure Functions for various choices of $q$ as a function of $Δt$")

        return fig

    def plot_image_structure_functions_tau_c(
        self,
        tau_range: Optional[tuple[int, int]] = None,
        *,
        num_delta_t_lines: int = 10,
    ) -> Figure:
        if tau_range is None:
            self._require_attr("tau_range")
            tau_range = self.tau_range

        self._require_attr("isf_params")
        self._require_attr("taus")
        self._require_attr("iqtaus")

        fig = plt.figure(figsize=(20, 8))

        times = self.taus_to_times(self.taus)
        qs = self.iqtaus_to_qs(self.iqtaus)

        delta_t_qs = self._calculate_delta_t_qs(
            tau_range=tau_range, num_delta_t_lines=num_delta_t_lines
        )

        ax1 = plt.subplot(1, 2, 1)
        for i, iq in enumerate(delta_t_qs):
            plt.plot(
                times[: self.T_MAX],
                1
                - (self.iqtaus[: self.T_MAX, iq] - self.isf_params[iq, 1]) / self.isf_params[iq, 0],
                "o",
                color=plt.cm.autumn(i / 10.0),
            )
            plt.plot(
                times[: self.T_MAX],
                np.exp(-times[: self.T_MAX] / self.isf_params[iq, 2]),
                "-k",
            )

        plt.xscale("log")
        plt.ylabel(r"$f(q,\Delta t)$")
        plt.xlabel(r"$\Delta t\,(s)$")

        ax2 = plt.subplot(1, 2, 2, sharey=ax1)
        for i, iq in enumerate(delta_t_qs):
            plt.plot(
                qs[iq] ** 2 * times[: self.T_MAX],
                1
                - (self.iqtaus[: self.T_MAX, iq] - self.isf_params[iq, 1]) / self.isf_params[iq, 0],
                "o",
                color=plt.cm.autumn(i / 10.0),
            )

        plt.xscale("log")
        plt.xlabel(r"$q^2\Delta t\,(s/\mu m^2)$")
        plt.setp(ax2.get_yticklabels(), visible=False)
        plt.ylim(-0.1, 1.1)

        return fig

    def plot_image_function_params_q(
        self,
        tau_range: Optional[tuple[int, int]] = None,
    ) -> Figure:
        if tau_range is None:
            self._require_attr("tau_range")
            tau_range = self.tau_range

        self._require_attr("isf_params")
        self._require_attr("taus")
        self._require_attr("iqtaus")

        qs = self.iqtaus_to_qs(self.iqtaus)

        plt.plot(qs, self.isf_params[:, 2], "o")

        plt.xscale("log")
        plt.yscale("log")

        plt.xlabel(r"$q\,(\mu m^{-1})$")
        plt.ylabel(r"$A(q),\, B(q)$")

        plt.axvspan(qs[tau_range[0]], qs[tau_range[1]], color=(0.9, 0.9, 0.9))
        D = np.exp(
            -scipy.optimize.leastsq(
                lambda p, q, td: p[0] - 2 * np.log(q) - np.log(td),
                [-1.0],
                args=(
                    qs[tau_range[0] : tau_range[1]],
                    self.isf_params[tau_range[0] : tau_range[1], 2],
                ),
            )[0][0]
        )

        plt.plot([0.1, 4], 1 / (D * np.array([0.1, 4]) ** 2), "-r")
        print("D = {:.02f} µm²/s".format(D))

        return plt

    def find_diffusion_coefficient_and_tau_range(
        self,
        fit_fraction: float = 0.75,
        fit_fraction_minimum: float = 0.05,
        fit_fraction_step: float = 0.02,
        minimal_r_squared: float = 0.98,
        reset_interval: int = 3,
    ):
        self._require_attr("isf_params")
        self._require_attr("iqtaus")

        tau_cs = self.isf_params[:, 2]

        fig = plt.figure()

        qs = self.iqtaus_to_qs(self.iqtaus)

        log_qs = np.log(qs)
        log_tau_cs = np.log(tau_cs)

        # Loop over decreasing fit fractions until we give up or find a good match
        past_attempted_fits: list[dict[str, Any]] = []
        while True:
            logx = log_qs.copy()
            logy = log_tau_cs.copy()

            X = logx
            X = sm.add_constant(X)

            window = np.ceil(len(qs) * fit_fraction).astype(int)

            rolling_ols = RollingOLS(logy, X, window)
            result = rolling_ols.fit(reset=reset_interval)

            best_rsq = np.nanmax(result.rsquared)

            if best_rsq >= minimal_r_squared:
                break

            if fit_fraction == fit_fraction_minimum:
                # Recover best past fit
                best_attempt = sorted(
                    past_attempted_fits, key=lambda fit: fit["best_rsq"], reverse=True
                )[0]

                fit_fraction = best_attempt["fit_fraction"]
                window = best_attempt["window"]
                result = best_attempt["result"]
                best_rsq = best_attempt["best_rsq"]

                break

            # Save attempted fit
            past_attempted_fits.append(
                {
                    "fit_fraction": fit_fraction,
                    "window": window,
                    "result": result,
                    "best_rsq": best_rsq,
                }
            )

            fit_fraction = max(fit_fraction - fit_fraction_step, fit_fraction_minimum)

        idx_best_rsq = np.nanargmax(result.rsquared)

        b, a = result.params[idx_best_rsq]

        b_std_dev = result.bse[idx_best_rsq][0]
        a_std_dev = result.bse[idx_best_rsq][1]

        fitted_y = a * log_qs + b

        iqmin = idx_best_rsq - window
        iqmax = idx_best_rsq

        diff_coeff = np.exp(-b)

        return_result = {
            "fit_fraction": fit_fraction,
            "window": window,
            "r_squared": best_rsq,
            "b": b,
            "b_std_dev": b_std_dev,
            "a": a,
            "a_std_dev": a_std_dev,
            "diffusion_coefficient": diff_coeff,
            "idx_best_rsq": idx_best_rsq,
            "tau_range": [iqmin, iqmax],
            "figure": fig,
        }

        fig = plt.figure()
        fig.set_size_inches(20, 10)

        plt.plot(qs, tau_cs, "o")
        plt.plot(qs, np.exp(fitted_y))
        plt.axvspan(qs[iqmin], qs[iqmax], color=(0.9, 0.9, 0.9))

        plt.xscale("log")
        plt.yscale("log")

        self.regression_results = return_result
        self.tau_range = return_result["tau_range"]

        return return_result
