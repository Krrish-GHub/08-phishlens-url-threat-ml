"""Tests for PhishLens URL Threat Classifier."""

import unittest

from ml_engine import PhishRandomForest


class TestPhishLens(unittest.TestCase):
    def test_benign_vs_phishing_url(self) -> None:
        rf = PhishRandomForest(n_trees=15)
        safe = rf.predict("https://docs.python.org/3/tutorial/index.html")
        phish = rf.predict("http://secure-bank-login-verify.tk/account/confirm")
        self.assertEqual(safe["verdict"], "BENIGN")
        self.assertEqual(phish["verdict"], "PHISHING")
        self.assertGreater(phish["phishing_probability"], safe["phishing_probability"])


if __name__ == "__main__":
    unittest.main()
