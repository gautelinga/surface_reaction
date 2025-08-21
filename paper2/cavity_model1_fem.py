import numpy as np
from scipy.integrate import solve_bvp
import matplotlib.pyplot as plt

# x^2 y'' + x^2 y' + (1 + x) y + 1 = 0

# x^2 y'' = [x^2 y']' - 2x y'

# 4 [x^2 y']' - x^2 y' + (1 + x) y = 1
