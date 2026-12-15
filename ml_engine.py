"""PhishLens Zero-Day URL Threat Classifier (Random Forest from Scratch).

Extracts lexical, structural, and Shannon-entropy features from URLs,
then trains a Random Forest (bagged Gini-impurity decision trees with
random feature subsampling) to classify PHISHING vs BENIGN URLs.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple
from urllib.parse import urlparse


FEATURE_NAMES = [
    "url_length",
    "dot_count",
    "hyphen_count",
    "has_at_symbol",
    "has_ip_host",
    "subdomain_depth",
    "shannon_entropy",
    "suspicious_kw_count",
    "is_https",
]

SUSPICIOUS_KEYWORDS = ("login", "verify", "secure", "update", "account", "bank", "signin", "wallet", "confirm")


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_url_features(url: str) -> Dict[str, float]:
    norm = url.strip() if "://" in url else f"http://{url.strip()}"
    parsed = urlparse(norm)
    host = parsed.netloc.split(":")[0].lower()
    path_q = (parsed.path + "?" + parsed.query).lower()

    parts = [p for p in host.split(".") if p]
    has_ip = 1.0 if len(parts) == 4 and all(p.isdigit() for p in parts) else 0.0
    kw_hits = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in host or kw in path_q)

    return {
        "url_length": float(len(norm)),
        "dot_count": float(norm.count(".")),
        "hyphen_count": float(host.count("-")),
        "has_at_symbol": 1.0 if "@" in norm else 0.0,
        "has_ip_host": has_ip,
        "subdomain_depth": float(max(len(parts) - 2, 0)),
        "shannon_entropy": round(_shannon_entropy(host + parsed.path), 4),
        "suspicious_kw_count": float(kw_hits),
        "is_https": 1.0 if parsed.scheme == "https" else 0.0,
    }


@dataclass
class TreeNode:
    feature_idx: int | None = None
    threshold: float = 0.0
    left: TreeNode | None = None
    right: TreeNode | None = None
    prob_phish: float = 0.0


def _gini(labels: List[int]) -> float:
    if not labels:
        return 0.0
    p1 = sum(labels) / len(labels)
    return 1.0 - (p1 * p1 + (1.0 - p1) * (1.0 - p1))


class DecisionTree:
    def __init__(self, max_depth: int = 4, m_features: int = 4, rng: random.Random | None = None) -> None:
        self.max_depth = max_depth
        self.m_features = m_features
        self.rng = rng or random.Random(1)
        self.root: TreeNode | None = None

    def fit(self, rows: List[Tuple[List[float], int]]) -> None:
        self.root = self._build(rows, 0)

    def _build(self, rows: List[Tuple[List[float], int]], depth: int) -> TreeNode:
        labels = [y for _, y in rows]
        prob = sum(labels) / max(len(labels), 1)
        if depth >= self.max_depth or len(set(labels)) <= 1 or len(rows) < 4:
            return TreeNode(prob_phish=prob)

        n_feats = len(rows[0][0])
        feat_indices = self.rng.sample(range(n_feats), min(self.m_features, n_feats))
        best_gini = 999.0
        best_split = None

        for idx in feat_indices:
            vals = sorted(set(x[idx] for x, _ in rows))
            for i in range(len(vals) - 1):
                thr = 0.5 * (vals[i] + vals[i + 1])
                left = [r for r in rows if r[0][idx] <= thr]
                right = [r for r in rows if r[0][idx] > thr]
                if not left or not right:
                    continue
                g = (len(left) * _gini([y for _, y in left]) + len(right) * _gini([y for _, y in right])) / len(rows)
                if g < best_gini:
                    best_gini = g
                    best_split = (idx, thr, left, right)

        if best_split is None:
            return TreeNode(prob_phish=prob)

        idx, thr, left, right = best_split
        return TreeNode(
            feature_idx=idx,
            threshold=thr,
            left=self._build(left, depth + 1),
            right=self._build(right, depth + 1),
            prob_phish=prob,
        )

    def predict_prob(self, x: List[float]) -> float:
        node = self.root
        while node and node.feature_idx is not None:
            node = node.left if x[node.feature_idx] <= node.threshold else node.right
        return node.prob_phish if node else 0.5


TRAINING_URLS = [
    ("https://github.com/openai/whisper", 0),
    ("https://docs.python.org/3/library/math.html", 0),
    ("https://www.wikipedia.org/wiki/Machine_learning", 0),
    ("https://stripe.com/docs/api", 0),
    ("https://cloud.google.com/bigquery", 0),
    ("https://developer.mozilla.org/en-US/docs/Web", 0),
    ("https://arxiv.org/abs/2301.00001", 0),
    ("https://news.ycombinator.com/", 0),
    ("http://192.168.1.44/login/verify-account.php", 1),
    ("http://secure-paypal-login-update.com/verify/wallet", 1),
    ("https://accounts-google-security-check.xyz/signin?confirm=1", 1),
    ("http://bankofamerica-verify-user@evil-host.ru/login", 1),
    ("http://apple-id-support-update.tk/account/confirm", 1),
    ("http://login-microsoft-365-auth.cf/secure/signin", 1),
    ("http://chase-bank-alert-verify.info/update/login.html", 1),
    ("http://wallet-connect-airdrop-claim.vip/verify/signin", 1),
]


class PhishRandomForest:
    """Bagged ensemble of DecisionTrees for URL threat detection."""

    def __init__(self, n_trees: int = 15) -> None:
        rng = random.Random(42)
        dataset = [([extract_url_features(u)[k] for k in FEATURE_NAMES], y) for u, y in TRAINING_URLS]
        self.trees: List[DecisionTree] = []
        for i in range(n_trees):
            boot = [rng.choice(dataset) for _ in range(len(dataset))]
            tree = DecisionTree(max_depth=4, m_features=4, rng=random.Random(100 + i))
            tree.fit(boot)
            self.trees.append(tree)

    def predict(self, url: str) -> Dict[str, object]:
        feats = extract_url_features(url)
        vec = [feats[k] for k in FEATURE_NAMES]
        tree_probs = [t.predict_prob(vec) for t in self.trees]
        avg_prob = sum(tree_probs) / len(tree_probs)
        label = "PHISHING" if avg_prob >= 0.5 else "BENIGN"
        return {
            "url": url,
            "verdict": label,
            "phishing_probability": round(avg_prob, 4),
            "tree_votes_phishing": sum(1 for p in tree_probs if p >= 0.5),
            "total_trees": len(self.trees),
            "features": feats,
        }
