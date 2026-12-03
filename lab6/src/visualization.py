import cv2
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram
from config import OUTPUT_PLOT_PATH


def save_research_plots(orig_frame, enh_frame, Z):
    """
    Будує та зберігає графіки дослідження:
    1. Вхідний кадр (масштабований).
    2. Покращений кадр (Gaussian + CLAHE).
    3. Порівняльні гістограми яскравості до і після обробки.
    4. Дендрограма ієрархічної кластеризації.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("Результати дослідження: покращення якості та ієрархічна ідентифікація", fontsize=13)

    # 1. Вхідний кадр
    axes[0, 0].imshow(cv2.cvtColor(orig_frame, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("1. Вхідний кадр (до обробки)")
    axes[0, 0].axis("off")

    # 2. Покращений кадр
    axes[0, 1].imshow(cv2.cvtColor(enh_frame, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title("2. Покращений кадр (Gaussian + CLAHE)")
    axes[0, 1].axis("off")

    # 3. Гістограми яскравості (до і після)
    gray_orig = cv2.cvtColor(orig_frame, cv2.COLOR_BGR2GRAY)
    gray_enh = cv2.cvtColor(enh_frame, cv2.COLOR_BGR2GRAY)
    axes[1, 0].hist(gray_orig.ravel(), bins=256, range=[0, 256], alpha=0.5, label="До обробки", color="gray")
    axes[1, 0].hist(gray_enh.ravel(), bins=256, range=[0, 256], alpha=0.6, label="Після CLAHE", color="blue")
    axes[1, 0].set_title("3. Гістограма яскравості кадру")
    axes[1, 0].set_xlabel("Інтенсивність пікселя")
    axes[1, 0].set_ylabel("Кількість пікселів")
    axes[1, 0].legend()

    # 4. Дендрограма ієрархічної кластеризації
    dendrogram(Z, truncate_mode="lastp", p=12, ax=axes[1, 1], leaf_rotation=45.0)
    axes[1, 1].set_title("4. Дендрограма ієрархічної кластеризації (Ward)")
    axes[1, 1].set_xlabel("Кластери об'єктів")
    axes[1, 1].set_ylabel("Евклідова відстань")

    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT_PATH, dpi=150)
    plt.close(fig)
    print(f"[INFO] Графіки дослідження збережено у файл: {OUTPUT_PLOT_PATH}")