import matplotlib.pyplot as plt
from scipy.cluster import hierarchy
from scipy.spatial import distance

df = [[0, 0.24, 0.22, 0.37, 0.34, 0.23],
      [0.24, 0, 0.15, 0.20, 0.14, 0.25],
      [0.22, 0.15, 0, 0.15, 0.28, 0.11],
      [0.37, 0.20, 0.15, 0, 0.29, 0.22],
      [0.34, 0.14, 0.28, 0.29, 0, 0.39],
      [0.23, 0.25, 0.11, 0.22, 0.39, 0]]

df_condensed = distance.squareform(df)

labels = ["P1", "P2", "P3", "P4", "P5", "P6"]

plt.figure(figsize=(10,5))

plt.subplot(1,3,1)
plt.title("Single Linkage")
clusters = hierarchy.linkage(df_condensed, method="single")
dendrogram = hierarchy.dendrogram(clusters, labels = labels)

plt.subplot(1,3,2)
plt.title("Complete Linkage")
clusters = hierarchy.linkage(df_condensed, method="complete")
dendrogram = hierarchy.dendrogram(clusters, labels = labels)

plt.subplot(1,3,3)
plt.title("Average Linkage")
clusters = hierarchy.linkage(df_condensed, method="average")
dendrogram = hierarchy.dendrogram(clusters, labels = labels)

plt.tight_layout()
plt.show()