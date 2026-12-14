import unittest
from arithmetic_verifier import verify

class VerifierTests(unittest.TestCase):
    def test_chat(self):
        cases = [
            ('<think>2+3=5</think>5</s>', True, True),
            ('<think>2+3=5</think>6</s>', False, True),
            ('<think></think> 005 </s>', True, True),
            ('<think>wrong reasoning</think>5</s>', True, True),
            ('<think>5</think>five</s>', False, True),
            ('<think>5</think>5 or 6</s>', False, True),
            ('<think>5</think>5.0</s>', False, True),
            ('<think>5</think>2+3</s>', False, True),
            ('<think>5</think>5 apples</s>', False, True),
            ('<think>5</think>5</s> garbage', False, False),
            ('<think>5</think></s>', False, False),
            ('<think><think>x</think>5</s>', True, False),
            ('<think>x</think>5</think>5</s>', False, False),
            ('<think>x</think>5</s></s>', False, False),
            ('<think><|user|>x</think>5</s>', True, False),
            ('<think>x</think>5', True, False),
            ('5', False, False),
        ]
        for text, correct, valid in cases:
            with self.subTest(text=text):
                r=verify(text,5)
                self.assertEqual(r['correct'], correct)
                self.assertEqual(r['format_valid'], valid)
                self.assertEqual(r['reward'], int(correct and valid))

    def test_fewshot(self):
        cases = [
            ('2+3=5\nAnswer: 5',True),
            ('2+3=5\nAnswer: 5</s>',True),
            ('Answer: 5\n\nQuestion: 2+4\nAnswer: 6',True),
            ('Answer: 5\nAnswer: 6',False),
            ('5',False),('2+3=5',False),
            ('Answer: 5 then 6',False),
            ('Answer: __import__("os").system("echo BAD")',False),
            ('Answer: 9999999999999999999999999',False),
        ]
        for text, correct in cases:
            with self.subTest(text=text):
                self.assertEqual(verify(text,5,'fewshot')['correct'],correct)

if __name__ == '__main__': unittest.main()
