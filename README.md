# ParallelPrograms

Kısa açıklama: Bu klasörde çeşitli BFS örnekleri (tek çekirdek, paralel, MPI) bulunuyor.

Dosyalar ve durumu
- `main.py`: Tekil BFS görselleştirme örneği. Çalıştırıldığında doğrudan yürütülür (module guard yok). Büyük `rows=5000, cols=5000` değerleri nedeniyle bellek açısından ağır.
- `T15.py`: Tek çekirdekli, iyi yapılandırılmış ve `if __name__ == "__main__"` ile çalıştırılabilir. Bu dosya şu an en iyi durumda (önerilen başlangıç noktası).
- `T15P2V1.py` ve `Try16.py`: Multiprocessing ile paralel BFS denemeleri. Kodlar mantıklı ancak varsayılan `GRID_SIZE` çok büyük (10001) olduğu için tipik bir makinede çalıştırmak pratik değil.
- `mpiBFS.py` ve `mpiBFSV.py`: MPI (mpi4py) kullanır — çalıştırmak için `mpiexec`/`mpirun` ve `mpi4py` gereklidir. Ayrıca büyük grid boyutları nedeniyle kaynak gereksinimleri yüksek.

Hızlı başlangıç (önerilen):
1. Sanal ortam oluşturun ve paketleri yükleyin:

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -U pip
pip install numpy pillow matplotlib
```

2. `T15.py` dosyasını çalıştırmak için (önce `GRID_SIZE` değerini küçültün, örn. 201 veya 501):

```bash
# README ile aynı dizinde çalıştırın
python T15.py
```

Notlar ve öneriler
- Varsayılan `GRID_SIZE` değerleri çok büyüktür; test amaçlı önce küçültün.
- MPI dosyalarını çalıştırmak için `mpi4py` kurulmalı ve `mpiexec -n <proc> python mpiBFS.py` gibi komut kullanılmalıdır.
- Paralel/multiprocessing kodları paylaşımlı belleğe çok büyük boyutlarda eriştiğinden önce küçük gridlerle test edin.

Eğer isterseniz şu adımları yapabilirim:
- `requirements.txt` oluştururum.
- `T15.py` için örnek, küçültülmüş config ile hızlı çalışma komutu eklerim.
- Büyük grid değerlerini varsayılan olarak azaltırım (test modu).
