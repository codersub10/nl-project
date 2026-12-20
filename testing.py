import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

N=50
k_neighbors = 4
seed = 42

G = nx.watts_strogatz_graph(n=N, k=k_neighbors, p=0.0, seed=seed)

print((nx.laplacian_matrix(G).toarray().astype(float)).shape)