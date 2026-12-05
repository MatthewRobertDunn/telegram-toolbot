import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from handlers.draft_streamer import DraftStreamer
from mock_context import mock_ctx


class TestDraftIdRotation(unittest.TestCase):

    def test_new_round_regenerates_draft_id(self):
        for _ in range(3):
            streamer = DraftStreamer(mock_ctx())  # type: ignore[arg-type]
            streamer.enabled = True
            first_id = streamer._draft_id
            streamer.new_round()
            self.assertNotEqual(streamer._draft_id, first_id)
            self.assertNotEqual(streamer._draft_id, 0)


if __name__ == '__main__':
    unittest.main()
