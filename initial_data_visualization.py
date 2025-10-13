import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from sklearn.metrics import root_mean_squared_error
from mpl_toolkits.mplot3d import Axes3D

# upload csv file
file_path1 = Path(r'./20241028/110/analysis.csv')
file_path2 = Path(r'./20241028/111/analysis.csv')
data1 = pd.read_csv(file_path1)
data2 = pd.read_csv(file_path2)


# Extracting the relevant columns
x1 = data1['L']
y1 = data1['A']
z1 = data1['B']

x2 = data2['L']
y2 = data2['A']
z2 = data2['B']


# Creating a 3D scatter plot
fig = plt.figure(figsize=(14, 7))

# Plot for data1
ax1 = fig.add_subplot(421, projection='3d')
ax1.scatter(x1, y1, z1, c='b', marker='o')
ax1.set_xlim(0, 100)
ax1.set_ylim(-20, 20)
ax1.set_zlim(-20,20)
ax1.set_xlabel('L')
ax1.set_ylabel('A')
ax1.set_zlabel('B')
ax1.set_title('3D Scatter Plot of Data1 (L, A, B)')

# Plot for data2
ax2 = fig.add_subplot(422, projection='3d')
ax2.scatter(x2, y2, z2, c='r', marker='^')  # Different color and marker for distinction
ax2.set_xlim(0, 100)
ax2.set_ylim(-20, 20)
ax2.set_zlim(-20,20)
ax2.set_xlabel('L')
ax2.set_ylabel('A')
ax2.set_zlabel('B')
ax2.set_title('3D Scatter Plot of Data2 (L, A, B)')

# Show the plot
plt.tight_layout()
plt.show()