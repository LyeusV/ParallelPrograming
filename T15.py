# Dosya Adı: tek_cekirdek_grid_bfs.py - Engel Sıklığı Testi İçin Parametre Güncelleme

import numpy as np
import time
# ... (Diğer importlar aynı)
from collections import deque
from PIL import Image, ImageDraw, ImageFont
import random

# --- Yapılandırma ---
GRID_SIZE = 10001 #5001
ENGEL_SIKLIGI = 0.35  # Test ettiğiniz %45 engel sıklığı
# --- Grid Temsili Değerler (Aynı) ---
ENGEL = False
YOL = True
CURRENT_SEED = 45  # Sizin seed'iniz


# ... (generate_grid ve bfs_path fonksiyonları aynı kalır)

def generate_grid(size, obstacle_prob, start_pos, goal_pos, seed):
    # ... (Fonksiyon içeriği aynı kalır)
    if seed is not None:
        np.random.seed(seed)
    grid = np.random.rand(size, size) > obstacle_prob
    grid[start_pos] = YOL
    grid[goal_pos] = YOL
    return grid


def bfs_path(grid, start, goal):
    # ... (Fonksiyon içeriği aynı kalır)
    rows, cols = grid.shape
    visited = np.zeros_like(grid, dtype=bool)
    parent = np.full((rows, cols, 2), -1, dtype=int)
    directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    q = deque([start])
    visited[start] = True
    start_time = time.perf_counter()

    while q:
        r, c = q.popleft()
        if (r, c) == goal:
            break
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] and not visited[nr, nc]:
                visited[nr, nc] = True
                parent[nr, nc] = [r, c]
                q.append((nr, nc))

    end_time = time.perf_counter()
    search_duration = end_time - start_time

    if not visited[goal]:
        return [], 0, search_duration

    path = []
    node = goal
    while tuple(node) != (-1, -1):
        path.append(tuple(node))
        node = parent[node[0], node[1]]
    path.reverse()

    step_count = len(path) - 1 if path else 0
    return path, step_count, search_duration


# visualize_grid (Aynı kalır, hata düzeltmesi içerir)
def visualize_grid(start, goal, grid, path, filename, search_duration, total_steps, manhattan_distance, extra_steps,
                   obstacle_prob, seed):
    # ... (Fonksiyon içeriği aynı kalır)
    N, M = grid.shape

    img_array = np.zeros((N, M, 3), dtype=np.uint8)
    img_array[:, :] = [200, 200, 200]
    img_array[~grid] = [0, 0, 0]

    for (r, c) in path[1:-1]:
        img_array[r, c] = [0, 0, 255]

    img_array[start] = [0, 255, 0]
    img_array[goal] = [255, 0, 0]

    img_pure = Image.fromarray(img_array)

    metrik_bilgisi = (
        f"BFS Analiz Raporu | Seed: {seed}\n"
        f"Boyut: {N}x{M} | Engel Sıklığı: {obstacle_prob * 100:.2f}%\n"
        f"Başlangıç: {start} -> Bitiş: {goal} | Süre: {search_duration:.4f} sn\n"
        f"Toplam Adım: {total_steps} | Manhattan Mesafe: {manhattan_distance} | Fazladan Adım: {extra_steps}"
    )

    margin_top = 100
    margin_side = 20

    new_width = M + 2 * margin_side
    new_height = N + margin_top + 2 * margin_side

    img_with_margin = Image.new('RGB', (new_width, new_height), color='white')
    img_with_margin.paste(img_pure, (margin_side, margin_top + margin_side))

    draw = ImageDraw.Draw(img_with_margin)

    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except IOError:
        font = ImageFont.load_default()

    text_x = new_width // 2
    text_y = 5

    lines = metrik_bilgisi.split('\n')
    current_y = text_y

    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        textwidth = bbox[2] - bbox[0]
        textheight = bbox[3] - bbox[1]

        draw.text((text_x - textwidth // 2, current_y), line, font=font, fill='black')
        current_y += textheight + 2

    try:
        img_with_margin.save(filename)
        print(f"✅ Görsel başarıyla kaydedildi. (Dosya: {filename}, Çözünürlük: {new_width}x{new_height} piksel)")

    except Exception as e:
        print(f"❌ Görsel kaydetme sırasında hata oluştu: {e}")


# --- Ana Çalışma Akışı ---
def main():
    size = GRID_SIZE
    obstacle_prob = ENGEL_SIKLIGI

    # *** YOL BULMA OLASILIĞINI ARTIRMAK İÇİN GÜNCELLEME ***
    # Daha önce başarısız olan rastgele noktaları, köşelere taşıyorum.
    start_pos_new = (10, 10)
    goal_pos_new = (size - 10, size - 10)

    # Rastgele bir seed ile deneyelim (Örn: 100)
    current_seed_new = 100

    print(f"--- Tek Çekirdekli BFS Analizi ---")
    print(f"📌 Grid Boyutu: {size}x{size} | Engel Sıklığı: {obstacle_prob * 100:.0f}% | Seed: {current_seed_new}")
    print(f"📌 Başlangıç: {start_pos_new} | Bitiş: {goal_pos_new}")

    grid = generate_grid(size, obstacle_prob, start_pos_new, goal_pos_new, seed=current_seed_new)

    start_total_time = time.perf_counter()
    path, step_count, search_duration = bfs_path(grid, start_pos_new, goal_pos_new)
    end_total_time = time.perf_counter()

    total_execution_time = end_total_time - start_total_time

    print("\n--- Sonuçlar ---")
    print(f"⏱️ BFS Arama Süresi: {search_duration:.4f} sn")
    print(f"⏱️ Toplam Çalışma Süresi: {total_execution_time:.4f} sn")

    if path:
        manhattan_distance = abs(start_pos_new[0] - goal_pos_new[0]) + abs(start_pos_new[1] - goal_pos_new[1])
        total_steps = step_count
        extra_steps_due_to_obstacles = total_steps - manhattan_distance

        print(f"🎉 Yol Başarıyla Bulundu.")
        print(f"👣 Toplam Grid Adımı (Yol Uzunluğu): {total_steps}")
        print(f"📏 Direkt (Manhattan) Mesafe: {manhattan_distance}")
        print(f"🚧 Engeller Yüzünden Gidilen Fazladan Adım: {extra_steps_due_to_obstacles}")

        filename = f"grid_bfs.png"
        visualize_grid(start_pos_new, goal_pos_new, grid, path, filename, search_duration,
                       total_steps, manhattan_distance, extra_steps_due_to_obstacles,
                       obstacle_prob, current_seed_new)

    else:
        print("😞 Yol Bulunamadı. Rastgelelik nedeniyle bağlantı kesilmiştir. Engel yüzdesini düşürmeyi deneyin.")


if __name__ == "__main__":
    main()