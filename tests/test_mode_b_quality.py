import unittest


class RemovedModeBTests(unittest.TestCase):
    @unittest.skip("Mode B 管線已移除，這些測試不再對應現行程式")
    def test_removed(self) -> None:
        pass
