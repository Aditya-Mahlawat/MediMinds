import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import kagglehub
import os

# Download the synthetic medical dataset from Kaggle
path = kagglehub.dataset_download("imtkaggleteam/synthetic-medical-dataset")
print(f"Dataset downloaded to: {path}")

# List the downloaded files
print("Downloaded files:")
for file in os.listdir(path):
    print(f"  - {file}")

# You can now load the data files using pandas
# For example, if there's a CSV file:
# df = pd.read_csv(os.path.join(path, "filename.csv"))
