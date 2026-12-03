from scipy.cluster.hierarchy import linkage, fcluster, cophenet
from scipy.spatial.distance import pdist
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import silhouette_score
from config import HIERARCHY_METHOD, NUM_CLUSTERS, KNN_NEIGHBORS


def train_hierarchical_identifier(feature_matrix):
    """
    Виконує агломеративну ієрархічну кластеризацію (метод Уорда) для групування
    транспортних засобів, обчислює метрики якості кластеризації та навчає k-NN класифікатор.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feature_matrix)

    # Побудова матриці зв'язків для ієрархічної кластеризації
    Z = linkage(X_scaled, method=HIERARCHY_METHOD)

    # Розбиття на основні ієрархічні кластери
    cluster_labels = fcluster(Z, t=NUM_CLUSTERS, criterion="maxclust")

    # Метрики якості ієрархічної кластеризації
    coph_corr, _ = cophenet(Z, pdist(X_scaled))
    sil_score = silhouette_score(X_scaled, cluster_labels) if len(set(cluster_labels)) > 1 else 0.0
    metrics = {
        "cophenetic_correlation": float(coph_corr),
        "silhouette_score": float(sil_score),
    }

    # Об'єктивна інтерпретація кластерів за середньою видимою площею в кадрі
    mean_area_c1 = feature_matrix[cluster_labels == 1, 0].mean()
    mean_area_c2 = feature_matrix[cluster_labels == 2, 0].mean()

    if mean_area_c1 > mean_area_c2:
        label_map = {1: "Large / Near Vehicle", 2: "Compact / Distant Vehicle"}
    else:
        label_map = {1: "Compact / Distant Vehicle", 2: "Large / Near Vehicle"}

    # Навчання k-NN на основі отриманих ієрархічних міток
    knn = KNeighborsClassifier(n_neighbors=KNN_NEIGHBORS)
    knn.fit(X_scaled, cluster_labels)

    return scaler, knn, Z, label_map, metrics