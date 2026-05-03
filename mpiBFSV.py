from mpi4py import MPI
import numpy as np
import time
from PIL import Image, ImageDraw, ImageFont

# ==============================
# 1. KONFİGÜRASYON
# ==============================
GRID_SIZE = 10000
ENGEL_SIKLIGI = 0.35
SEED = 100

START_POS = (10, 10)
GOAL_POS = (GRID_SIZE - 10, GRID_SIZE - 10)

# ==============================
# 2. MPI SETUP
# ==============================
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Row-wise (Satır Bazlı) Bölme İşlemi
rows_per_proc = GRID_SIZE // size
extra = GRID_SIZE % size
start_row = rank * rows_per_proc + min(rank, extra)
local_rows = rows_per_proc + (1 if rank < extra else 0)
end_row = start_row + local_rows

# ==============================
# 3. GRID ÜRETİMİ VE DAĞITIMI
# ==============================
if rank == 0:
    np.random.seed(SEED)
    full_grid = np.random.rand(GRID_SIZE, GRID_SIZE) > ENGEL_SIKLIGI
    full_grid[START_POS] = True
    full_grid[GOAL_POS] = True
else:
    full_grid = None

local_grid = np.empty((local_rows, GRID_SIZE), dtype=bool)
counts = [(GRID_SIZE // size + (1 if i < extra else 0)) * GRID_SIZE for i in range(size)]
displs = [sum(counts[:i]) for i in range(size)]

# Veriyi dağıt (Scatter)
comm.Scatterv([full_grid, counts, displs, MPI.BOOL], local_grid, root=0)

visited = np.zeros_like(local_grid, dtype=bool)
parent_map = {}


# ==============================
# 4. YARDIMCI FONKSİYONLAR
# ==============================
def owner_of_row(row):
    if row < (rows_per_proc + 1) * extra: return row // (rows_per_proc + 1)
    return extra + (row - (rows_per_proc + 1) * extra) // rows_per_proc


directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]

# ==============================
# 5. PARALEL BFS DÖNGÜSÜ
# ==============================
frontier = []
if start_row <= START_POS[0] < end_row:
    r_local = START_POS[0] - start_row
    frontier.append((r_local, START_POS[1]))
    visited[r_local, START_POS[1]] = True

found = False
start_time = MPI.Wtime()

while True:
    new_frontier = []
    outgoing = [[] for _ in range(size)]

    for r, c in frontier:
        for dr, dc in directions:
            nr_g, nc = r + start_row + dr, c + dc
            if 0 <= nr_g < GRID_SIZE and 0 <= nc < GRID_SIZE:
                owner = owner_of_row(nr_g)
                if owner == rank:
                    nr_l = nr_g - start_row
                    if local_grid[nr_l, nc] and not visited[nr_l, nc]:
                        visited[nr_l, nc] = True
                        parent_map[(nr_g, nc)] = (r + start_row, c)
                        new_frontier.append((nr_l, nc))
                else:
                    outgoing[owner].append((nr_g, nc, r + start_row, c))

    # Sınır hücreleri takası
    # incoming = comm.alltoall(outgoing)
    # for msg_list in incoming:
    #     for nr_g, nc, pr_g, pc_g in msg_list:
    #         nr_l = nr_g - start_row
    #         if not visited[nr_l, nc]:
    #             visited[nr_l, nc] = True
    #             parent_map[(nr_g, nc)] = (pr_g, pc_g)
    #             new_frontier.append((nr_l, nc))


    # --- FRONTIER EXCHANGE (Sıralı ve Deterministik) ---
    incoming = comm.alltoall(outgoing)

    # Gelen mesajları rank sırasına göre işle
    for sender_rank in range(size):
        msg_list = incoming[sender_rank]
        for nr_g, nc, pr_g, pc_g in msg_list:
            nr_l = nr_g - start_row
            if not visited[nr_l, nc]:
                visited[nr_l, nc] = True
                parent_map[(nr_g, nc)] = (pr_g, pc_g)
                new_frontier.append((nr_l, nc))

    frontier = new_frontier
    local_found = visited[GOAL_POS[0] - start_row, GOAL_POS[1]] if start_row <= GOAL_POS[0] < end_row else False
    found = comm.allreduce(local_found, MPI.LOR)

    global_frontier_size = comm.allreduce(len(frontier), MPI.SUM)
    if found or global_frontier_size == 0: break

duration = MPI.Wtime() - start_time




# ==============================
# 6. SONUÇLARIN TOPLANMASI VE GÖRSELLEŞTİRME
# ==============================


# /////////// frontier Color Code //////////////


all_parents = comm.gather(parent_map, root=0)

if rank == 0:
    global_parents = {}
    for p_dict in all_parents: global_parents.update(p_dict)

    path = []
    if found:
        curr = GOAL_POS
        while curr in global_parents:
            path.append(curr)
            curr = global_parents[curr]
        path.append(START_POS)
        path.reverse()


    # --- RANK RENK PALETİ ---
    # Her rank için benzersiz ve parlak bir renk üretir
    def get_rank_color(r_idx):
        np.random.seed(r_idx + 50)  # Sabit renkler
        return tuple(np.random.randint(100, 255, size=3).tolist())


    rank_colors = [get_rank_color(i) for i in range(size)]

    # Görsel Hazırlama
    img = np.zeros((GRID_SIZE, GRID_SIZE, 3), dtype=np.uint8)
    img[:] = [30, 30, 30]  # Arka plan koyu gri/siyah
    img[full_grid] = [60, 60, 60]  # Geçilebilir alanlar biraz daha açık gri

    if found:
        for node in path:
            r_global, c_global = node
            owner = owner_of_row(r_global)

            img[r_global, c_global] = rank_colors[owner]

    # Başlangıç ve Bitiş (Daha büyük kareler olarak işaretlenebilir)
    img[START_POS] = [255, 255, 255]  # Beyaz
    img[GOAL_POS] = [255, 0, 0]  # Kırmızı

    # --- GÖRSEL RAPORLAMA ---
    canvas_w = GRID_SIZE + 60
    canvas_h = GRID_SIZE + 250
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    canvas.paste(Image.fromarray(img), (30, 220))
    draw = ImageDraw.Draw(canvas)

    # Lejant (Hangi renk hangi rank?)
    legend_y = 20
    draw.text((30, legend_y), "CPU RENK ANALIZI (Yolu Hangi CPU Buldu?)", fill="black")

    # İlk 10 rank'ın rengini lejant olarak yaz (çok fazla varsa hepsini yazma)
    for i in range(min(size, 20)):
        color_hex = '#%02x%02x%02x' % rank_colors[i]
        draw.rectangle([30 + (i * 40), legend_y + 25, 60 + (i * 40), legend_y + 45], fill=color_hex)
        draw.text((30 + (i * 40), legend_y + 50), f"R{i}", fill="black")

    report_text = (
        f"Durum: {'BASARILI' if found else 'YOL BULUNAMADI'}\n"
        f"Toplam Adim: {len(path) - 1}\n"
        f"Sure: {duration:.4f} sn"
    )
    draw.text((30, legend_y + 80), report_text, fill="black")

    canvas.save("mpi_renkli_yol_analizi.png")
    print(f"\n[Analiz Tamamlandi] Yol, CPU sahipliğine göre renklendirildi.")



# /////////// Grid Color Code //////////////

# all_parents = comm.gather(parent_map, root=0)
#
# if rank == 0:
#     global_parents = {}
#     for p_dict in all_parents: global_parents.update(p_dict)
#
#     path = []
#     if found:
#         curr = GOAL_POS
#         while curr in global_parents:
#             path.append(curr)
#             curr = global_parents[curr]
#         path.append(START_POS)
#         path.reverse()
#
#
#     # --- RENK PALETİ OLUŞTURMA (Her Rank İçin Farklı Bir Renk) ---
#     def get_rank_color(r):
#         # Her rank için farklı bir pastel ton üretir
#         np.random.seed(r + 1000)  # Sabit renkler için
#         return list(np.random.choice(range(150, 255), size=3))
#
#
#     # Görsel Hazırlama
#     img = np.zeros((GRID_SIZE, GRID_SIZE, 3), dtype=np.uint8)
#
#     # 1. Her Rank'ın Bölgesini Kendi Rengiyle Boya
#     for r in range(size):
#         r_start = r * rows_per_proc + min(r, extra)
#         r_local_count = rows_per_proc + (1 if r < extra else 0)
#         r_end = r_start + r_local_count
#
#         color = get_rank_color(r)
#         # O rank'a ait satırları boya
#         img[r_start:r_end, :] = color
#
#     # 2. Engelleri Üzerine Bindir (Engelleri biraz şeffaf veya koyu yapalım)
#     # Engel olan (False) yerleri koyu gri yap (Hangi rank'ta olursa olsun)
#     img[~full_grid] = [40, 40, 40]
#
#     # 3. Yolu Çiz (Belirgin bir renk: Parlak Mavi veya Sarı)
#     for r, c in path:
#         img[r, c] = [255, 255, 0]  # Sarı yol daha iyi görünebilir
#
#     # 4. Başlangıç ve Bitiş Noktaları
#     img[START_POS] = [0, 255, 0]  # Yeşil
#     img[GOAL_POS] = [255, 0, 0]  # Kırmızı
#
#     # --- GÖRSELİ KAYDETME (Aynı Mantık) ---
#     canvas_w = GRID_SIZE + 60
#     canvas_h = GRID_SIZE + 200
#     canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
#     canvas.paste(Image.fromarray(img), (30, 160))
#
#     draw = ImageDraw.Draw(canvas)
#
#     # Rank renklerini açıklayan bir lejant ekleyelim
#     legend_info = f"Renkler: {size} farkli cekirdek bolgesi boyandi."
#
#     report_text = (
#         f"MPI BFS PARALEL ANALIZ RAPORU\n"
#         f"{'=' * 40}\n"
#         f"Durum: {'BASARILI' if found else 'YOL BULUNAMADI'}\n"
#         f"Cekirdek Sayisi: {size} | {legend_info}\n"
#         f"Grid Boyutu: {GRID_SIZE}x{GRID_SIZE}\n"
#         f"Bulunan Yol: {len(path) - 1 if found else 0} Adim\n"
#         f"Sure: {duration:.4f} sn"
#     )
#
#     draw.text((30, 20), report_text, fill="black")
#     canvas.save("mpi_bfs_rapor_renk.png")
#     print(f"\n[OK] Bolgelere ayrilmis gorsel 'mpi_bfs_bolgeli_rapor.png' olarak kaydedildi.")




# /////////// Main Code //////////////
# all_parents = comm.gather(parent_map, root=0)
#
# if rank == 0:
#     global_parents = {}
#     for p_dict in all_parents: global_parents.update(p_dict)
#
#     path = []
#     if found:
#         curr = GOAL_POS
#         while curr in global_parents:
#             path.append(curr)
#             curr = global_parents[curr]
#         path.append(START_POS)
#         path.reverse()
#
#
#     # Görsel Hazırlama
#     img = np.zeros((GRID_SIZE, GRID_SIZE, 3), dtype=np.uint8)
#     img[:] = [220, 220, 220]  # Arka plan gri
#     img[~full_grid] = [40, 40, 40]  # Engeller siyah/koyu gri
#     for r, c in path: img[r, c] = [0, 100, 255]  # Yol mavi
#     img[START_POS] = [0, 255, 0]  # Başlangıç yeşil
#     img[GOAL_POS] = [255, 0, 0]  # Bitiş kırmızı
#
#     canvas_w = GRID_SIZE + 60
#     canvas_h = GRID_SIZE + 180
#     canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
#     canvas.paste(Image.fromarray(img), (30, 140))
#
#     draw = ImageDraw.Draw(canvas)
#     status_text = "BASARILI" if found else "YOL BULUNAMADI"
#
#     report_text = (
#         f"MPI BFS PARALEL ANALIZ RAPORU\n"
#         f"{'=' * 40}\n"
#         f"Durum: {status_text} | Cekirdek Sayisi: {size}\n"
#         f"Grid Boyutu: {GRID_SIZE}x{GRID_SIZE} | Seed: {SEED}\n"
#         f"Engel Olmasaydi En Kisa Yol (Manhattan): {ideal_path_len} Adim\n"
#         f"Bulunan Yol Uzunlugu: {total_steps} Adim\n"
#         f"Paralel BFS Suresi: {duration:.4f} saniye"
#     )
#
#     draw.text((30, 20), report_text, fill="black")
#     canvas.save("mpi_bfs_rapor.png")


    total_steps = len(path) - 1 if found else 0

    ideal_path_len = abs(START_POS[0] - GOAL_POS[0]) + abs(START_POS[1] - GOAL_POS[1])

    # Terminal Çıktısı
    print("\n" + "=" * 50)
    print("      MPI PARALEL BFS SONUCLARI")
    print("=" * 50)
    print(f"Cekirdek Sayisi         : {size}")
    print(f"Yol Bulundu mu?         : {'Evet' if found else 'Hayir'}")
    print(f"En Kisa Yol (Manhattan) : {ideal_path_len} Adim")
    print(f"Bulunan Yol Uzunlugu    : {total_steps} adim")
    print(f"Toplam BFS Suresi       : {duration:.4f} sn")
    print(f"Gorsel Rapor Kaydedildi : mpi_bfs_rapor.png")
    print("=" * 50)


#mpiexec -n 1 python mpiBFSV.py ; mpiexec -n 2 python mpiBFSV.py ; mpiexec -n 4 python mpiBFSV.py ; mpiexec -n 8 python mpiBFSV.py ; mpiexec -n 14 python mpiBFSV.py ; mpiexec -n 20 python mpiBFSV.py
