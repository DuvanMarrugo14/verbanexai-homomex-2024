import unittest

from homomex24.preprocessing import clean_text


class CleanTextTests(unittest.TestCase):
    def test_removes_urls_and_mentions_but_keeps_hashtags(self):
        result = clean_text("Hola @usuario https://example.com #Comunidad 💜")

        self.assertNotIn("@usuario", result)
        self.assertNotIn("https://", result)
        self.assertIn("#Comunidad", result)
        self.assertIn("purple_heart", result)


if __name__ == "__main__":
    unittest.main()
