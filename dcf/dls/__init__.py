from collections.abc import Callable
from math import pi

from uncertainties.umath import radians, sin

from dcf.constants import k_B


def make_particle_sizer(
    viscosity: float, temperature: float, wavelength: float, refractive_index: float
) -> Callable[[float, float], float]:
    def particle_sizer(tau, theta):
        a = (
            k_B
            * temperature
            * tau
            / (3 * pi * viscosity)
            * ((4 * pi * refractive_index) / wavelength * sin(radians(theta / 2))) ** 2
        )

        return a

    return particle_sizer
