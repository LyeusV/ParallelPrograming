import numpy as np
import time
import multiprocessing as mp
from PIL import Image, ImageDraw, ImageFont

# =========================================================
# 1️⃣ YAPILANDIRMA
# =========================================================
GRID_SIZE = 10001        # 10001 çok büyük görsel üretir
ENGEL_SIKLIGI = 0.35
SEED = 100
#WORKER_COUNT = 20
WORKER_COUNT = mp.cpu_count()

START_POS = (10, 10)
GOAL_POS = (GRID_SIZE - 10, GRID_SIZE - 10)

# =========================================================
# 2️⃣ PAYLAŞILAN GLOBAL ALANLAR
# =========================================================
grid_raw = None
visited_raw = None
parent_raw = None


def init_worker(g_raw, v_raw, p_raw):
    global grid_raw, visited_raw, parent_raw
    grid_raw = g_raw
    visited_raw = v_raw
    parent_raw = p_raw


def worker_task(chunk, size):
    grid = np.frombuffer(grid_raw.get_obj(), dtype=bool).reshape((size, size))
    visited = np.frombuffer(visited_raw.get_obj(), dtype=bool).reshape((size, size))
    parent = np.frombuffer(parent_raw.get_obj(), dtype=np.int32).reshape((size, size, 2))

    found = []
    directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    for r, c in chunk:
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size:
                if grid[nr, nc] and not visited[nr, nc]:
                    visited[nr, nc] = True
                    parent[nr, nc] = [r, c]
                    found.append((nr, nc))
    return found


# =========================================================
# 3️⃣ GÖRSELLEŞTİRME (TEK ÇEKİRDEKLE AYNI)
# =========================================================
def visualize_grid(
    start, goal, grid, path, filename,
    search_duration, total_steps,
    manhattan_distance, extra_steps,
    obstacle_prob, seed,
    cell_size=1   # 2, 4, 8 → gerçek çözünürlük artar
):
    N, M = grid.shape
    H, W = N * cell_size, M * cell_size

    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:] = [200, 200, 200]  # Zemin

    # --- Engeller ---
    for r in range(N):
        for c in range(M):
            if not grid[r, c]:
                img[
                    r*cell_size:(r+1)*cell_size,
                    c*cell_size:(c+1)*cell_size
                ] = [0, 0, 0]

    # --- Yol ---
    for r, c in path[1:-1]:
        img[
            r*cell_size:(r+1)*cell_size,
            c*cell_size:(c+1)*cell_size
        ] = [0, 0, 255]

    # --- Start / Goal ---
    sr, sc = start
    gr, gc = goal

    img[
        sr*cell_size:(sr+1)*cell_size,
        sc*cell_size:(sc+1)*cell_size
    ] = [0, 255, 0]

    img[
        gr*cell_size:(gr+1)*cell_size,
        gc*cell_size:(gc+1)*cell_size
    ] = [255, 0, 0]

    img_pure = Image.fromarray(img)

    # --- Metin Alanı ---
    info = (
        f"Paralel BFS Analizi | Seed: {seed}\n"
        f"Grid: {N}x{M} | Engel: %{obstacle_prob*100:.2f}\n"
        f"Süre: {search_duration:.4f} sn | Çekirdek: {WORKER_COUNT}\n"
        f"Yol: {total_steps} | Manhattan: {manhattan_distance} | Fazla: {extra_steps}"
    )

    margin_top = 120
    margin = 20
    canvas = Image.new(
        "RGB",
        (W + 2 * margin, H + margin_top + margin),
        "white"
    )
    canvas.paste(img_pure, (margin, margin_top))

    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()

    y = 10
    for line in info.split("\n"):
        bbox = draw.textbbox((0, 0), line, font=font)
        w = bbox[2] - bbox[0]
        draw.text(((canvas.width - w) // 2, y), line, fill="black", font=font)
        y += 26

    canvas.save(filename)
    print(f"🖼️ Yüksek çözünürlüklü çıktı: {filename}")
    print(f"📐 Gerçek çözünürlük: {canvas.width} x {canvas.height}")




# =========================================================
# 4️⃣ PARALEL BFS
# =========================================================
def run_parallel_bfs():
    print(f"\n--- PARALEL BFS ({WORKER_COUNT} ÇEKİRDEK) ---")

    g_raw = mp.Array('b', GRID_SIZE * GRID_SIZE)
    v_raw = mp.Array('b', GRID_SIZE * GRID_SIZE)
    p_raw = mp.Array('i', GRID_SIZE * GRID_SIZE * 2)

    grid = np.frombuffer(g_raw.get_obj(), dtype=bool).reshape((GRID_SIZE, GRID_SIZE))
    visited = np.frombuffer(v_raw.get_obj(), dtype=bool).reshape((GRID_SIZE, GRID_SIZE))
    parent = np.frombuffer(p_raw.get_obj(), dtype=np.int32).reshape((GRID_SIZE, GRID_SIZE, 2))
    parent.fill(-1)

    np.random.seed(SEED)
    grid[:] = np.random.rand(GRID_SIZE, GRID_SIZE) > ENGEL_SIKLIGI
    grid[START_POS] = True
    grid[GOAL_POS] = True

    frontier = [START_POS]
    visited[START_POS] = True

    pool = mp.Pool(WORKER_COUNT, initializer=init_worker,
                   initargs=(g_raw, v_raw, p_raw))

    start_time = time.perf_counter()
    found = False

    while frontier:
        chunk_size = max(1, len(frontier) // WORKER_COUNT)
        chunks = [frontier[i:i + chunk_size] for i in range(0, len(frontier), chunk_size)]

        results = pool.starmap(worker_task, [(c, GRID_SIZE) for c in chunks])
        frontier = [n for r in results for n in r]

        if visited[GOAL_POS]:
            found = True
            break

    pool.close()
    pool.join()

    search_duration = time.perf_counter() - start_time
    print(f"⏱️ BFS Süresi: {search_duration:.4f} sn")

    if not found:
        print("❌ Yol bulunamadı.")
        return

    # =====================================================
    # 5️⃣ BACKTRACKING
    # =====================================================
    path = []
    cur = GOAL_POS
    while cur != START_POS:
        path.append(cur)
        cur = tuple(parent[cur[0], cur[1]])
    path.append(START_POS)
    path.reverse()

    total_steps = len(path) - 1
    manhattan = abs(START_POS[0] - GOAL_POS[0]) + abs(START_POS[1] - GOAL_POS[1])
    extra_steps = total_steps - manhattan

    print("✅ Yol bulundu")
    print(f"👣 Yol Uzunluğu: {total_steps}")
    print(f"📏 Manhattan: {manhattan}")
    print(f"🚧 Fazladan Adım: {extra_steps}")

    visualize_grid(
        START_POS, GOAL_POS, grid, path,
        filename="parallel_bfs1.png",
        search_duration=search_duration,
        total_steps=total_steps,
        manhattan_distance=manhattan,
        extra_steps=extra_steps,
        obstacle_prob=ENGEL_SIKLIGI,
        seed=SEED
    )


if __name__ == "__main__":
    run_parallel_bfs()
