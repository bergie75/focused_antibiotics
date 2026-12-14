import numpy as np
from scipy.stats.qmc import LatinHypercube
from copy import deepcopy
import pandas as pd
import os

# file = os.path.join(os.getcwd(), "focused_antibiotics", "data", "h254a.xlsx")
# df = pd.read_excel(file, usecols=["RXDRGNAM"])
# count = (df["RXDRGNAM"] == "PROTON PUMP INHIBITORS").sum()
# print(count)
x=[1,2,3,4,5]
x.append(6)
y=np.array([1,2,3,4,5].append(6))
print(x)
print(y)