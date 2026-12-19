"""The single-file demo must include all local resources in the correct order."""

import base64
import hashlib
import re
import unittest

from likecount.bundle import WEB, bundle


class BundleTests(unittest.TestCase):
    def test_embedded_assets_and_policy(self):
        page = bundle()
        self.assertNotIn("<script src=", page)
        self.assertNotIn('rel="stylesheet"', page)
        self.assertIn("connect-src 'none'", page)
        self.assertIn((WEB / "style.css").read_text(encoding="utf-8"), page)
        scripts = re.findall(r"<script>(.*?)</script>", page, re.S)
        self.assertEqual(len(scripts), 3)
        for script, name in zip(scripts, ("model", "score", "app"), strict=True):
            self.assertEqual(script, (WEB / f"{name}.js").read_text(encoding="utf-8"))
            digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
            self.assertIn(f"'sha256-{digest}'", page)
