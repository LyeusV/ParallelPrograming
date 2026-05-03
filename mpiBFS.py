from mpi4py import MPI
import numpy as np

# ==============================
# KONFİGÜRASYON
# ==============================
GRID_SIZE = 10000
ENGEL_SIKLIGI = 0.35
SEED = 100

START_POS = (10, 10)
GOAL_POS = (GRID_SIZE - 10, GRID_SIZE - 10)

# ==============================
# MPI SETUP
# ==============================
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# ==============================
# GRID BÖLME (ROW-WISE)
# ==============================
rows_per_proc = GRID_SIZE // size
extra = GRID_SIZE % size

start_row = rank * rows_per_proc + min(rank, extra)
local_rows = rows_per_proc + (1 if rank < extra else 0)
end_row = start_row + local_rows

# ==============================
# GRID SADECE RANK 0'DA ÜRETİLİR
# ==============================
if rank == 0:
    np.random.seed(SEED)
    full_grid = np.random.rand(GRID_SIZE, GRID_SIZE) > ENGEL_SIKLIGI
    full_grid[START_POS] = True
    full_grid[GOAL_POS] = True
    # START ve GOAL çevresini garantiye al
    for dr, dc in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]:
        full_grid[START_POS[0] + dr, START_POS[1] + dc] = True
        full_grid[GOAL_POS[0] + dr, GOAL_POS[1] + dc] = True
else:
    full_grid = None

# ==============================
# SCATTERV HAZIRLIK
# ==============================
counts = []
displs = []
offset = 0

for i in range(size):
    rows = rows_per_proc + (1 if i < extra else 0)
    counts.append(rows * GRID_SIZE)
    displs.append(offset)
    offset += rows * GRID_SIZE

local_grid = np.empty((local_rows, GRID_SIZE), dtype=bool)

comm.Scatterv(
    [full_grid.ravel() if rank == 0 else None,
     counts,
     displs,
     MPI.BOOL],
    local_grid.ravel(),
    root=0
)

visited = np.zeros_like(local_grid, dtype=bool)

# ==============================
# YARDIMCI
# ==============================
def owner_of_row(row):
    if row < (rows_per_proc + 1) * extra:
        return row // (rows_per_proc + 1)
    return extra + (row - (rows_per_proc + 1) * extra) // rows_per_proc

directions = [(1,0), (-1,0), (0,1), (0,-1)]

# ==============================
# BFS BAŞLANGIÇ
# ==============================
frontier = []

if start_row <= START_POS[0] < end_row:
    r_local = START_POS[0] - start_row
    frontier.append((r_local, START_POS[1]))
    visited[r_local, START_POS[1]] = True

found = False
start_time = MPI.Wtime()

# ==============================
# BFS LOOP (LEVEL-SYNCHRONOUS)
# ==============================
while True:
    new_frontier = []
    outgoing = [[] for _ in range(size)]

    # --- LOCAL EXPANSION
    for r, c in frontier:
        for dr, dc in directions:
            nr_global = r + start_row + dr
            nc = c + dc

            if 0 <= nr_global < GRID_SIZE and 0 <= nc < GRID_SIZE:
                owner = owner_of_row(nr_global)

                if owner == rank:
                    nr_local = nr_global - start_row
                    if local_grid[nr_local, nc] and not visited[nr_local, nc]:
                        visited[nr_local, nc] = True
                        new_frontier.append((nr_local, nc))
                else:
                    outgoing[owner].append((nr_global, nc))

    # --- FRONTIER EXCHANGE (SAFE)
    incoming = comm.alltoall(outgoing)

    for msg_list in incoming:
        for nr_global, nc in msg_list:
            if start_row <= nr_global < end_row:
                nr_local = nr_global - start_row
                if local_grid[nr_local, nc] and not visited[nr_local, nc]:
                    visited[nr_local, nc] = True
                    new_frontier.append((nr_local, nc))

    frontier = new_frontier

    # --- GOAL KONTROL
    local_found = False
    if start_row <= GOAL_POS[0] < end_row:
        if visited[GOAL_POS[0] - start_row, GOAL_POS[1]]:
            local_found = True

    found = comm.allreduce(local_found, MPI.LOR)
    global_frontier = comm.allreduce(len(frontier), MPI.SUM)

    if found or global_frontier == 0:
        break

end_time = MPI.Wtime()

# ==============================
# RAPOR
# ==============================
if rank == 0:
    print(f"  - Hedef bulundu mu?: {found}")
    print(f"  - Sure: {end_time - start_time:.4f} sn")
    print(f"  - Process Sayisi: {size}")
