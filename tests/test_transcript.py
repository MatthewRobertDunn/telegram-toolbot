import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from conversation import Conversation
from transcript import message_to_text


class TestMessageToText(unittest.TestCase):

    def test_system_messages_are_left_out(self):
        self.assertEqual(
            message_to_text({'role': 'system', 'content': 'prompt'}),
            '')

    def test_images_become_placeholder_text(self):
        text = message_to_text({
            'role': 'user', 'content': [
                {'type': 'text', 'text': 'look at this'},
                {'type': 'image_url',
                 'image_url': {'url': 'data:image/png;base64,AAAA'}},
            ],
        })
        self.assertEqual(text, '[User]: look at this\n[image omitted]')
        self.assertNotIn('base64', text)

    def test_assistant_reasoning_is_rendered_in_full(self):
        text = message_to_text({
            'role': 'assistant', 'content': 'done',
            'reasoning_content': 'thinking' * 1_000,
        })
        self.assertIn(f'[Assistant reasoning]: {"thinking" * 1_000}', text)
        self.assertIn('[Assistant]: done', text)
        # Reasoning precedes the answer.
        self.assertLess(text.index('[Assistant reasoning]'),
                        text.index('[Assistant]: done'))
        # No truncation: deciding what matters is the summarizer's job.
        self.assertGreater(len(text), 7_000)

    def test_reasoning_only_assistant_turn_is_visible(self):
        # An assistant turn that is nothing but reasoning used to render
        # as empty and vanish from the transcript entirely.
        text = message_to_text({
            'role': 'assistant', 'content': '',
            'reasoning_content': 'the plan was wrong, retrying',
        })
        self.assertEqual(
            text, '[Assistant reasoning]: the plan was wrong, retrying')

    def test_assistant_tool_calls(self):
        text = message_to_text({
            'role': 'assistant', 'content': 'checking',
            'reasoning_content': 'where is the file?',
            'tool_calls': [{
                'id': 'call_1', 'type': 'function',
                'function': {'name': 'read', 'arguments': '{"path": "a.txt"}'},
            }],
        })
        self.assertEqual(
            text,
            '[Assistant reasoning]: where is the file?\n'
            '[Assistant]: checking\n'
            '[Assistant tool call]: read({"path": "a.txt"})')

    def test_tool_output_is_rendered_in_full(self):
        text = message_to_text({'role': 'tool', 'content': 'y' * 5_000})
        self.assertEqual(text, '[Tool result]: ' + 'y' * 5_000)
        # No truncation: deciding what matters is the summarizer's job.
        self.assertGreater(len(text), 5_000)

    def test_thinking_blocks_are_left_out(self):
        conversation = Conversation()
        conversation.add_thinking(telegram_message_ids=[1])
        self.assertEqual(message_to_text(conversation.messages[-1]), '')


if __name__ == '__main__':
    unittest.main()
