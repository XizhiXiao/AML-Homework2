import unittest
from process_reward import grade

class ProcessRewardTests(unittest.TestCase):
    row={'answer':'20','expression':'(2 + 3) * 4','metadata':{'num_operations':2}}
    def test_complete(self):
        r=grade('<think>\n(2 + 3) * 4\n= 5 * 4\n= 20\n</think>\n20</s>',self.row)
        self.assertTrue(r['complete']);self.assertEqual(r['process_reward'],1.)
    def test_correct_answer_wrong_process(self):
        r=grade('<think>\n(2 + 3) * 4\n= 6 * 4\n= 20\n</think>\n20</s>',self.row)
        self.assertEqual(r['reward'],1);self.assertFalse(r['complete']);self.assertEqual(r['process_reward'],.5)
    def test_prefix_credit(self):
        r=grade('<think>\n(2 + 3) * 4\n= 5 * 4\n= 19\n</think>\n19</s>',self.row)
        self.assertEqual(r['reward'],0);self.assertEqual(r['prefix'],.5);self.assertEqual(r['process_reward'],.2)
    def test_invalid_format(self):
        self.assertEqual(grade('20',self.row)['process_reward'],0.)
    def test_equivalent_shortcut_is_not_complete(self):
        r=grade('<think>\n(2 + 3) * 4\n= 20\n</think>\n20</s>',self.row)
        self.assertEqual(r['reward'],1);self.assertFalse(r['complete'])
if __name__=='__main__':unittest.main()
