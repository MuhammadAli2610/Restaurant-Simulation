
import csv
import os

CSV_PATH = os.path.join(os.path.dirname(__file__), "training_data.csv")


def load_csv():
    """
    Read every row from training_data.csv and return a list of dicts.
    Each dict has all columns with proper types (int/float where needed).
    """
    rows = []
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "customer_id":    int(row["customer_id"]),
                "wait_time":      float(row["wait_time"]),
                "complaint_count": int(row["complaint_count"]),
                "is_busy_hour":   int(row["is_busy_hour"]),
                "satisfaction":   row["satisfaction"].strip(),        # happy / neutral / unhappy
                "complained":     row["complained"].strip(),          # complaint / no_complaint
                "is_premium":     int(row["is_premium"]),
                "ordered_items":  [i.strip() for i in row["ordered_items"].split(",")],
            })
    return rows


def get_knn_food_data(rows):
    """
    KNN recommender training set.
    Feature vector: [wait_time, complaint_count, is_premium]
    Label:          list of ordered item names
    Returns (profiles, item_lists)
    """
    profiles   = []
    item_lists = []
    for r in rows:
        profiles.append([r["wait_time"], r["complaint_count"], r["is_premium"]])
        item_lists.append(r["ordered_items"])
    return profiles, item_lists


def get_naive_bayes_data(rows):
    """
    Naive Bayes training set for complaint prediction.
    Feature vector: [wait_time, is_busy_hour, complaint_count]
    Label:          'complaint' or 'no_complaint'
    Returns (feature_vectors, labels)
    """
    features = []
    labels   = []
    for r in rows:
        features.append([r["wait_time"], r["is_busy_hour"], r["complaint_count"]])
        labels.append(r["complained"])
    return features, labels


def get_kmeans_data(rows):
    """
    K-Means clustering data.
    Feature vector: [wait_time, complaint_count, is_premium]
    Returns list of vectors (no labels — unsupervised).
    """
    return [[r["wait_time"], r["complaint_count"], r["is_premium"]] for r in rows]


def get_class_distribution(rows):
    """
    Utility: count how many rows fall into each satisfaction bucket.
    Used to display dataset stats in the UI panel.
    """
    dist = {"happy": 0, "neutral": 0, "unhappy": 0}
    for r in rows:
        key = r["satisfaction"]
        if key in dist:
            dist[key] += 1
    return dist
