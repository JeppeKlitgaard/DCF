import sys
from pathlib import Path

import numpy as np

from matplotlib import pyplot as plt

from dcf.ddm import diameter_calculator
from ddm.analysis import DDM, ddm

# sys.path.append("../")  # go to parent dir


data_path = (Path("G:") / "My Drive" / "Dynamics in Complex Fluids" / "DDM" / "Data").resolve()
experiment_path = data_path / "2DE01_1D_1E_1_17"

plt.rcParams["animation.html"] = "jshtml"
# %matplotlib ipympl

CROP_SIZE = (128, 128)


print("Setting up DDM")
ddm = DDM.from_folder(experiment_path, 100.0, 0.234)
ddm.stack.crop(CROP_SIZE)
print("Loading data")
ddm.stack.preload()

taus = ddm.get_log_spaced_taus(25)

print("Running DDM")
iqtaus = ddm.analyse(taus, max_couples=30)

print("Fitting ISF's")
a = ddm.fit_image_structure_functions_lmfit(2)
a.params.pretty_print()
print("Done")
