import numpy as np
import time
import matplotlib.pyplot as plt
from skimage import io, color, img_as_float
from skimage.metrics import structural_similarity as ssim


def dist_manual(A, B):
    # distancia euclidiana simple
    return np.sqrt(np.sum((A[:, np.newaxis] - B) ** 2, axis=2))


class MiKMeans:
    def __init__(self, k=3, max_iter=20):
        self.k = k
        self.max_iter = max_iter
        self.centroids = None
        self.labels = None

    def fit(self, pixeles, init_centros=None):
        # decide centros iniciales
        if init_centros is not None:
            self.centroids = init_centros.copy()
        else:
            self.centroids = pixeles[np.random.choice(len(pixeles), self.k)]

        # ajuste iterativo
        for _ in range(self.max_iter):
            dists = np.linalg.norm(pixeles[:, np.newaxis] - self.centroids, axis=2)
            self.labels = np.argmin(dists, axis=1)

            nuevos = []
            for i in range(self.k):
                mask = self.labels == i
                if np.any(mask):
                    nuevos.append(pixeles[mask].mean(axis=0))
                else:
                    nuevos.append(self.centroids[i])

            nuevos = np.array(nuevos)
            if np.allclose(self.centroids, nuevos):
                break
            self.centroids = nuevos

        return self


def calc_dbi_fast(pixeles, etiquetas, centros):
    # mide qué tan bien separados están los clusters "El juez" 
    k = len(centros)
    if k < 2:
        return 1.0

    dispersiones = []
    for i in range(k):
        grupo = pixeles[etiquetas == i]
        if len(grupo) > 0:
            dispersiones.append(np.mean(np.linalg.norm(grupo - centros[i], axis=1)))
        else:
            dispersiones.append(0)

    db = 0
    for i in range(k):
        ratios = []
        for j in range(k):
            if i != j:
                d = np.linalg.norm(centros[i] - centros[j]) + 1e-9
                ratios.append((dispersiones[i] + dispersiones[j]) / d)
        db += max(ratios)

    return db / k


class PSO_DBI: #EL CEREBRO EVOLUTIVO 
    def __init__(self, n_particulas=30, k=5):
        self.np = n_particulas
        self.k = k
        self.dim = k * 3
        self.w = 0.5
        self.c1 = 1.5
        self.c2 = 2.0
        self.prob_mut = 0.3

    def fitness(self, centros_flat, pixeles):
        # evalúa calidad con DBI
        centros = centros_flat.reshape(self.k, 3)
        dists = np.linalg.norm(pixeles[:, np.newaxis] - centros, axis=2)
        etiquetas = np.argmin(dists, axis=1)
        return calc_dbi_fast(pixeles, etiquetas, centros)

    def optimizar(self, pixeles, iters=30):
        # toma solo una parte de la imagen para acelerar
        n_muestra = min(1000, len(pixeles)) #solo busca los puntos mas importantes, para ahorrar tiempo 
        muestra = pixeles[np.random.choice(len(pixeles), n_muestra, replace=False)]

        # partículas arrancan en colores reales
        pos = pixeles[np.random.choice(len(pixeles), (self.np, self.k))].reshape(self.np, self.dim)
        vel = np.zeros_like(pos)

        pbest = pos.copy()
        pbest_val = np.array([self.fitness(p, muestra) for p in pos])
        gbest = pbest[np.argmin(pbest_val)].copy()
        gbest_val = np.min(pbest_val)

        historia = []

        for _ in range(iters):
            for i in range(self.np):
                r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                vel[i] = (
                    self.w * vel[i]
                    + self.c1 * r1 * (pbest[i] - pos[i])
                    + self.c2 * r2 * (gbest - pos[i])
                )

                pos[i] = np.clip(pos[i] + vel[i], 0, 255)

                # mutación para evitar estancarse
                if np.random.rand() < self.prob_mut: # “Este plan no funcionó, toca cambiar de estrategia.”
                    pos[i] = pixeles[np.random.choice(len(pixeles), self.k)].reshape(self.dim)

                f = self.fitness(pos[i], muestra)

                if f < pbest_val[i]:
                    pbest_val[i] = f
                    pbest[i] = pos[i].copy()

                if f < gbest_val:
                    gbest_val = f
                    gbest = pos[i].copy()

            historia.append(gbest_val)

        return gbest.reshape(self.k, 3), historia # El pso devuleve los mejores colores incilaes encontrados


def mostrar_dashboard(ruta_img, k=6):
    # carga imagen
    img = io.imread(ruta_img)
    if img.shape[2] == 4:
        img = color.rgba2rgb(img)

    pix = img.reshape(-1, 3).astype(np.float32)
    if pix.max() <= 1.0:
        pix *= 255

    gray = color.rgb2gray(img_as_float(img))

    # k-means normal
    t0 = time.time()
    km_t = MiKMeans(k=k).fit(pix)
    img_km = km_t.centroids[km_t.labels].reshape(img.shape).astype(np.uint8)
    dbi_km = calc_dbi_fast(pix, km_t.labels, km_t.centroids)
    ssim_km = ssim(gray, color.rgb2gray(img_as_float(img_km)), data_range=1.0)
    time_km = time.time() - t0

    # híbrido pso + kmeans
    t1 = time.time()
    pso = PSO_DBI(n_particulas=30, k=k)
    centros_pso, historia = pso.optimizar(pix, iters=30)
    km_h = MiKMeans(k=k).fit(pix, init_centros=centros_pso)
    img_h = km_h.centroids[km_h.labels].reshape(img.shape).astype(np.uint8)
    dbi_pso = calc_dbi_fast(pix, km_h.labels, km_h.centroids)
    ssim_pso = ssim(gray, color.rgb2gray(img_as_float(img_h)), data_range=1.0)
    time_h = time.time() - t1

    fig, axs = plt.subplots(2, 3, figsize=(18, 10))
    plt.suptitle(f"PSO + KMeans | K={k}", fontsize=16)

    axs[0, 0].imshow(img); axs[0, 0].set_title("Original")
    axs[0, 1].imshow(img_km); axs[0, 1].set_title(f"KMeans\nDBI={dbi_km:.4f}")
    axs[0, 2].imshow(img_h); axs[0, 2].set_title(f"Híbrido\nDBI={dbi_pso:.4f}")

    axs[1, 0].plot(historia); axs[1, 0].set_title("Evolución DBI")

    etiquetas = ['DBI ↓', 'SSIM ↑']
    trad = [dbi_km, ssim_km]
    hib = [dbi_pso, ssim_pso]
    x = np.arange(len(etiquetas))
    axs[1, 1].bar(x - 0.2, trad, 0.4, label='KM')
    axs[1, 1].bar(x + 0.2, hib, 0.4, label='Híbrido')
    axs[1, 1].set_xticks(x)
    axs[1, 1].set_xticklabels(etiquetas)
    axs[1, 1].legend()

    axs[1, 2].axis('off')

    for ax in axs[0]:
        ax.axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    mostrar_dashboard(r"C:\Users\fredd\Downloads\ga_results\segmentacionga.png", k=6)
