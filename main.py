# Python code to generate a random editable grid and find the shortest path (4-directional) using BFS.
# This code will:
# 1. Create a random grid with obstacles.
# 2. Allow simple programmatic edits to the grid (set/remove obstacles, change start/end).
# 3. Run BFS to find the shortest path (4 directions).
# 4. Print the grid to console and show a visualization with matplotlib.
# You can re-run the cell with different parameters to get new random grids or edits.

import random
from collections import deque
import matplotlib.pyplot as plt
import numpy as np


rows = 5000
cols = 5000
obstacle_probe = 0.17 #27-37-47
seed = 22


class GridPathfinder:

    def __init__(self, rows=rows, cols=cols, obstacle_prob=obstacle_probe, seed=seed):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self.rows = rows
        self.cols = cols
        self.grid = [[0 for _ in range(cols)] for _ in range(rows)]  # 0 = free, 1 = obstacle
        self.start = (0, 0)
        self.end = (rows - 1, cols - 1)
        self._generate_random(obstacle_prob)

    def _generate_random(self, obstacle_prob):
        for r in range(self.rows):
            for c in range(self.cols):
                if random.random() < obstacle_prob:
                    self.grid[r][c] = 1
                else:
                    self.grid[r][c] = 0
        # ensure start & end are free
        self.grid[self.start[0]][self.start[1]] = 0
        self.grid[self.end[0]][self.end[1]] = 0

    def set_start(self, r, c):
        if 0 <= r < self.rows and 0 <= c < self.cols:
            self.start = (r, c)
            self.grid[r][c] = 0
        else:
            raise IndexError("Start coordinates out of range")

    def set_end(self, r, c):
        if 0 <= r < self.rows and 0 <= c < self.cols:
            self.end = (r, c)
            self.grid[r][c] = 0
        else:
            raise IndexError("End coordinates out of range")

    def set_obstacle(self, r, c):
        if 0 <= r < self.rows and 0 <= c < self.cols:
            if (r, c) != self.start and (r, c) != self.end:
                self.grid[r][c] = 1
        else:
            raise IndexError("Coordinates out of range")

    def remove_obstacle(self, r, c):
        if 0 <= r < self.rows and 0 <= c < self.cols:
            self.grid[r][c] = 0
        else:
            raise IndexError("Coordinates out of range")

    def neighbors(self, r, c):
        # 4-directional moves (up, down, left, right)
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols and self.grid[nr][nc] == 0:
                yield (nr, nc)

    def bfs_shortest_path(self):
        start = self.start
        end = self.end
        q = deque([start])
        visited = [[False] * self.cols for _ in range(self.rows)]
        parent = [[None] * self.cols for _ in range(self.rows)]
        visited[start[0]][start[1]] = True

        while q:
            r, c = q.popleft()
            if (r, c) == end:
                break
            for nr, nc in self.neighbors(r, c):
                if not visited[nr][nc]:
                    visited[nr][nc] = True
                    parent[nr][nc] = (r, c)
                    q.append((nr, nc))

        # reconstruct path
        if not visited[end[0]][end[1]]:
            return None  # no path
        path = []
        cur = end
        while cur is not None:
            path.append(cur)
            cur = parent[cur[0]][cur[1]]
        path.reverse()
        return path

    def print_grid_with_path(self, path=None):
        symbol_map = {0: '.', 1: '#'}  # free, obstacle
        display = [[symbol_map[self.grid[r][c]] for c in range(self.cols)] for r in range(self.rows)]
        sr, sc = self.start
        er, ec = self.end
        display[sr][sc] = 'S'
        display[er][ec] = 'E'
        if path:
            for (r, c) in path:
                if (r, c) != self.start and (r, c) != self.end:
                    display[r][c] = '*'
        # print
        print("\n".join("".join(row) for row in display))

    def visualize(self, path=None, figsize=(10, 6)):


        # create numeric image: 0=free, 1=obstacle, 2=path, 3=start, 4=end
        img = np.array(self.grid, dtype=int)

        if path:
            for (r, c) in path:
                if (r, c) != self.start and (r, c) != self.end:
                    img[r, c] = 2  # path

        img[self.start[0], self.start[1]] = 3
        img[self.end[0], self.end[1]] = 4


        plt.figure(figsize=figsize)
        plt.title(
            f"Grid {self.rows}x{self.cols} — S={self.start}, F={self.end} — "
            "0:free, 1:obs, 2:path, 3:S, 4:E"
        )
        plt.imshow(img, interpolation="nearest")
        plt.xticks([])
        plt.yticks([])
        plt.show()


# Example usage: create grid, optionally edit, find the shortest path, print & visualize.
gp = GridPathfinder(rows=rows, cols=cols, obstacle_prob=obstacle_probe, seed=seed)
# You can change start/end or obstacles like:
# gp.set_start(0,0)
# gp.set_end(19,29)
# gp.set_obstacle(5,6)
# gp.remove_obstacle(5,6)

path = gp.bfs_shortest_path()
if path is None:
    print("\nBu grid üzerinde S -> E arasında bir yol bulunamadı. (Engeller çok yoğun olabilir.)\n")
else:
    gp.print_grid_with_path(path)
    gp.visualize(path)
    print(f"\nEn kısa yol bulundu. Adım sayısı (dahil): {len(path)}\n")



