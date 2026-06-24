

import math
import random


# ─────────────────────────────────────────────
#  Shared distance utility
# ─────────────────────────────────────────────

def _euclidean(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


# ─────────────────────────────────────────────
#  1. KNN FOOD RECOMMENDER
# ─────────────────────────────────────────────

class KNNRecommender:
    """
    Recommends menu items at checkout based on what similar past
    customers ordered.  "Similar" is measured by Euclidean distance
    on [wait_time, complaint_count, is_premium].

    Usage
    -----
    rec = KNNRecommender(k=5)
    rec.train(profiles, item_lists)       # from data_loader
    results = rec.recommend(profile)      # at checkout
    # results → [{"item": "pizza", "confidence": 40, "voters": 2,
    #              "neighbour_ids": [3,7,12]}, ...]
    """

    def __init__(self, k=5):
        self.k          = k
        self.profiles   = []   # list of [wait_time, complaint_count, is_premium]
        self.item_lists = []   # parallel list of [item, item, ...]
        self.trained    = False

    def train(self, profiles, item_lists):
        self.profiles   = [list(p) for p in profiles]
        self.item_lists = [list(il) for il in item_lists]
        self.trained    = True

    def add_record(self, profile, items):
        """Call after each real customer leaves to grow training set."""
        self.profiles.append(list(profile))
        self.item_lists.append(list(items))

    def recommend(self, profile, menu_keys=None):
        """
        Return up to 3 recommendation dicts sorted by confidence desc.
        Each dict: {item, confidence (0-100), voters, neighbour_indices}
        menu_keys: set of valid item names to filter against.
        """
        if not self.trained or len(self.profiles) == 0:
            return []

        k = min(self.k, len(self.profiles))

        # Step 1: rank all training points by distance to profile
        distances = []
        for i, p in enumerate(self.profiles):
            d = _euclidean(profile, p)
            distances.append((d, i))
        distances.sort(key=lambda x: x[0])

        neighbours = distances[:k]   # [(dist, idx), ...]

        # Step 2: vote — each neighbour casts votes for all items they ordered
        vote_map    = {}   # item -> vote count
        voter_map   = {}   # item -> list of neighbour indices (for UI display)
        for dist, idx in neighbours:
            for item in self.item_lists[idx]:
                if menu_keys and item not in menu_keys:
                    continue
                vote_map[item]  = vote_map.get(item, 0) + 1
                voter_map[item] = voter_map.get(item, []) + [idx]

        if not vote_map:
            return []

        # Step 3: normalise votes to confidence percentage
        total_votes = sum(vote_map.values())
        results = []
        for item, votes in sorted(vote_map.items(), key=lambda x: -x[1])[:3]:
            confidence = round(votes / total_votes * 100)
            results.append({
                "item":              item,
                "confidence":        confidence,
                "voters":            votes,
                "neighbour_indices": voter_map[item],
            })
        return results

    def get_neighbour_details(self, profile, k_override=None):
        """
        Return the raw k nearest neighbours with distance and their orders.
        Used by the UI to show a 'Neighbours' breakdown panel.
        """
        if not self.trained:
            return []
        k = min(k_override or self.k, len(self.profiles))
        distances = sorted(
            [(_euclidean(profile, p), i) for i, p in enumerate(self.profiles)],
            key=lambda x: x[0]
        )
        result = []
        for dist, idx in distances[:k]:
            result.append({
                "index":    idx,
                "distance": round(dist, 2),
                "profile":  self.profiles[idx],
                "items":    self.item_lists[idx],
            })
        return result


# ─────────────────────────────────────────────
#  2. NAIVE BAYES COMPLAINT PREDICTOR
# ─────────────────────────────────────────────

class NaiveBayesComplaintPredictor:
    """
    Gaussian Naive Bayes trained on [wait_time, is_busy_hour, complaint_count].
    Predicts probability of 'complaint' vs 'no_complaint'.

    Busy-hour logic
    ---------------
    When is_busy_hour=1 in the test point, the model already accounts
    for it through the trained feature distributions.  Additionally, the
    UI uses get_risk_threshold() to determine at what wait-time the
    robot should prioritise a table — threshold is lower during busy hours.

    Usage
    -----
    nb = NaiveBayesComplaintPredictor()
    nb.train(features, labels)
    label, probs, explanation = nb.predict_explain([wait, busy, complaints])
    """

    def __init__(self):
        self.class_priors  = {}   # label -> P(class)
        self.feature_stats = {}   # label -> [(mean, var), ...]
        self.classes       = []
        self.accuracy      = None
        self.trained       = False

    def train(self, features, labels):
        self.classes = list(set(labels))
        n_total      = len(labels)

        for cls in self.classes:
            # Indices belonging to this class
            idx = [i for i, l in enumerate(labels) if l == cls]
            pts = [features[i] for i in idx]

            self.class_priors[cls] = len(pts) / n_total

            # Per-feature Gaussian stats
            n_features = len(features[0])
            stats = []
            for f in range(n_features):
                vals = [p[f] for p in pts]
                mean = sum(vals) / len(vals)
                var  = sum((v - mean) ** 2 for v in vals) / len(vals)
                var  = max(var, 1e-4)   # avoid zero variance
                stats.append((mean, var))
            self.feature_stats[cls] = stats

        self.trained = True

    def _gaussian_pdf(self, x, mean, var):
        exponent = math.exp(-((x - mean) ** 2) / (2 * var))
        return (1.0 / math.sqrt(2 * math.pi * var)) * exponent

    def predict_explain(self, point):
        """
        Returns (predicted_label, probs_dict, explanation_str).

        probs_dict  = {"complaint": 0.73, "no_complaint": 0.27}
        explanation = human-readable sentence for the UI panel.
        """
        if not self.trained:
            return "no_complaint", {"complaint": 0.0, "no_complaint": 1.0}, "Model not trained."

        # Pad / trim to match trained feature count
        n_feat = len(next(iter(self.feature_stats.values())))
        point  = list(point)
        if len(point) < n_feat:
            point += [0] * (n_feat - len(point))
        elif len(point) > n_feat:
            point = point[:n_feat]

        raw_scores = {}
        for cls in self.classes:
            score = self.class_priors[cls]
            for f_idx, val in enumerate(point):
                mean, var = self.feature_stats[cls][f_idx]
                score *= self._gaussian_pdf(val, mean, var)
            raw_scores[cls] = score

        total = sum(raw_scores.values()) or 1e-9
        probs = {cls: round(s / total, 4) for cls, s in raw_scores.items()}

        label = max(probs, key=probs.get)

        # Build explanation from the dominant features
        wait_time  = point[0]
        is_busy    = bool(point[1])
        comp_count = point[2]
        cp         = probs.get("complaint", 0)

        if cp > 0.75:
            explanation = (
                f"HIGH RISK  —  wait {wait_time:.0f}m"
                + (", busy hour" if is_busy else "")
                + f", {comp_count} prior complaint(s)."
            )
        elif cp > 0.45:
            explanation = (
                f"MODERATE  —  wait {wait_time:.0f}m"
                + (", busy hour" if is_busy else "")
                + f", {comp_count} complaint(s) on record."
            )
        else:
            explanation = (
                f"LOW RISK  —  short wait {wait_time:.0f}m"
                + (", busy hour" if is_busy else ", quiet hour")
                + "."
            )

        return label, probs, explanation

    def get_risk_threshold(self, is_busy_hour):
        """
        Returns the wait-time (minutes) after which a table is considered
        at risk of complaint.  Busy hour → tighter threshold.
        Derived from the trained 'complaint' class mean wait_time ± 1σ.
        """
        if not self.trained or "complaint" not in self.feature_stats:
            return 8 if is_busy_hour else 12
        mean, var = self.feature_stats["complaint"][0]   # feature 0 = wait_time
        std = math.sqrt(var)
        # Busy hour: threshold = mean - 0.5*std  (trigger earlier)
        # Quiet hour: threshold = mean + 0.5*std (more lenient)
        if is_busy_hour:
            return max(3.0, round(mean - 0.5 * std, 1))
        else:
            return round(mean + 0.5 * std, 1)

    def evaluate(self, features, labels):
        correct = sum(
            1 for f, l in zip(features, labels)
            if self.predict_explain(f)[0] == l
        )
        self.accuracy = round(correct / len(labels) * 100, 1)
        return self.accuracy

    def feature_contribution(self, point):
        """
        Returns a dict showing how much each feature pushes toward 'complaint'.
        Used to draw a feature-importance bar in the panel.
        Keys: 'wait_time', 'busy_hour', 'complaint_count'
        Values: 0.0-1.0 scaled contribution toward complaint class.
        """
        if not self.trained or "complaint" not in self.feature_stats:
            return {"wait_time": 0, "busy_hour": 0, "complaint_count": 0}

        n_feat = len(self.feature_stats["complaint"])
        point  = list(point)
        if len(point) < n_feat:
            point += [0] * (n_feat - len(point))

        feature_names = ["wait_time", "busy_hour", "complaint_count"]
        contributions = {}
        for f_idx in range(min(n_feat, 3)):
            val      = point[f_idx]
            mean_c, var_c = self.feature_stats["complaint"][f_idx]
            pdf_c    = self._gaussian_pdf(val, mean_c, var_c)
            mean_n, var_n = self.feature_stats.get("no_complaint", self.feature_stats[self.classes[0]])[f_idx]
            pdf_n    = self._gaussian_pdf(val, mean_n, var_n)
            total_p  = pdf_c + pdf_n or 1e-9
            contributions[feature_names[f_idx]] = round(pdf_c / total_p, 3)
        return contributions


# ─────────────────────────────────────────────
#  3. K-MEANS LIVE CLUSTERER
# ─────────────────────────────────────────────

class KMeansClusterer:
    """
    3-cluster K-Means re-run live whenever a customer event occurs.
    Feature vector per customer: [wait_time, complaint_count, is_premium]

    Cluster semantics are determined AFTER fitting by mapping
    each centroid to a label based on its dominant feature:
      - highest is_premium mean  → "VIP Customers"
      - highest complaint mean   → "At-Risk Customers"
      - remainder                → "Regular Customers"

    Usage
    -----
    km = KMeansClusterer(k=3)
    km.fit(points)            # points is list of [wt, cc, prem]
    label = km.assign(point)  # live label for a new/existing customer
    km.cluster_summary()      # list of {label, size, centroid} dicts
    """

    LABEL_VIP      = "VIP Customers"
    LABEL_AT_RISK  = "At-Risk Customers"
    LABEL_REGULAR  = "Regular Customers"

    def __init__(self, k=3, max_iter=100):
        self.k           = k
        self.max_iter    = max_iter
        self.centroids   = []
        self.assignments = []
        self.points      = []
        self.label_map   = {}   # centroid_index -> semantic label
        self.fitted      = False

    def fit(self, points):
        """Run K-Means and build semantic label_map."""
        if len(points) < self.k:
            # Not enough data — assign a trivial single cluster
            self.points      = [list(p) for p in points]
            self.centroids   = [list(p) for p in points[:1]] if points else []
            self.assignments = [0] * len(points)
            self.label_map   = {0: self.LABEL_REGULAR}
            self.fitted      = bool(points)
            return

        self.points    = [list(p) for p in points]
        n              = len(self.points)
        n_feat         = len(self.points[0])

        # Initialise centroids via k-means++ style (random spread)
        centroids = [list(random.choice(self.points))]
        while len(centroids) < self.k:
            dists = [min(_euclidean(p, c) for c in centroids) for p in self.points]
            total = sum(dists) or 1
            probs = [d / total for d in dists]
            # weighted random pick
            pick  = random.random()
            cumul = 0
            chosen = self.points[-1]
            for p, pr in zip(self.points, probs):
                cumul += pr
                if pick <= cumul:
                    chosen = p
                    break
            centroids.append(list(chosen))

        assignments = [0] * n

        for _ in range(self.max_iter):
            # Assignment step
            new_assign = [
                min(range(self.k), key=lambda ci: _euclidean(self.points[i], centroids[ci]))
                for i in range(n)
            ]
            if new_assign == assignments:
                break
            assignments = new_assign

            # Update step
            for ci in range(self.k):
                cluster_pts = [self.points[i] for i in range(n) if assignments[i] == ci]
                if cluster_pts:
                    centroids[ci] = [
                        sum(p[f] for p in cluster_pts) / len(cluster_pts)
                        for f in range(n_feat)
                    ]

        self.centroids   = centroids
        self.assignments = assignments
        self._build_label_map()
        self.fitted = True

    def _build_label_map(self):
        """
        Map centroid indices to semantic labels.
        Feature layout: [wait_time(0), complaint_count(1), is_premium(2)]
        """
        self.label_map = {}
        indices = list(range(len(self.centroids)))

        # VIP → highest is_premium mean (feature index 2)
        vip_idx = max(indices, key=lambda i: self.centroids[i][2] if len(self.centroids[i]) > 2 else 0)
        self.label_map[vip_idx] = self.LABEL_VIP
        remaining = [i for i in indices if i != vip_idx]

        # At-Risk → highest complaint_count mean (feature index 1) among remaining
        if remaining:
            risk_idx = max(remaining, key=lambda i: self.centroids[i][1] if len(self.centroids[i]) > 1 else 0)
            self.label_map[risk_idx] = self.LABEL_AT_RISK
            final = [i for i in remaining if i != risk_idx]
        else:
            final = []

        # Regular → whatever is left
        for i in final:
            self.label_map[i] = self.LABEL_REGULAR

        # Safety: fill any gaps
        for i in indices:
            if i not in self.label_map:
                self.label_map[i] = self.LABEL_REGULAR

    def assign(self, point):
        """Return semantic label for a single new point."""
        if not self.fitted or not self.centroids:
            return self.LABEL_REGULAR
        ci = min(range(len(self.centroids)), key=lambda i: _euclidean(point, self.centroids[i]))
        return self.label_map.get(ci, self.LABEL_REGULAR)

    def assign_index(self, point):
        """Return centroid index (0/1/2) for a single new point."""
        if not self.fitted or not self.centroids:
            return 0
        return min(range(len(self.centroids)), key=lambda i: _euclidean(point, self.centroids[i]))

    def cluster_summary(self):
        """
        Returns list of dicts:
          {label, centroid_index, size, centroid, color_key}
        color_key is "vip" / "atrisk" / "regular" for UI coloring.
        """
        color_keys = {
            self.LABEL_VIP:     "vip",
            self.LABEL_AT_RISK: "atrisk",
            self.LABEL_REGULAR: "regular",
        }
        summary = []
        counts  = {i: 0 for i in range(len(self.centroids))}
        for a in self.assignments:
            counts[a] = counts.get(a, 0) + 1

        for ci, centroid in enumerate(self.centroids):
            lbl = self.label_map.get(ci, self.LABEL_REGULAR)
            summary.append({
                "centroid_index": ci,
                "label":          lbl,
                "size":           counts.get(ci, 0),
                "centroid":       [round(v, 2) for v in centroid],
                "color_key":      color_keys.get(lbl, "regular"),
            })
        # Sort by label for stable display order
        order = {self.LABEL_VIP: 0, self.LABEL_REGULAR: 1, self.LABEL_AT_RISK: 2}
        summary.sort(key=lambda x: order.get(x["label"], 9))
        return summary
