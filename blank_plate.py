import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from mpl_toolkits.mplot3d import Axes3D


file_path = Path(r'./20241028/111/analysis.csv')
data = pd.read_csv(file_path)


# Plot L, A, and B against Well
plt.figure(figsize=(10, 6))

plt.plot(data['Well'], data['L'], label='L', marker='o')
plt.plot(data['Well'], data['A'], label='A', marker='o')
plt.plot(data['Well'], data['B'], label='B', marker='o')
plt.plot(data['Well'], data['E'], label='E', marker='o')

# Set labels and title
plt.xlabel('Well')
plt.ylabel('Values')
plt.title('Well vs. L, A, B')
plt.xticks(data['Well'], data['Well'], rotation=90)  # Set x-ticks to well names
plt.legend()

# Display the plot
plt.show()