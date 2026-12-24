import unittest
from event_match import match_events
class EventMatchTests(unittest.TestCase):
    def test_maximum_before_error(self):
        # Closest greedy may consume the second detected for first reference.
        self.assertEqual(match_events([0.09,0.15],[0.0,0.1],.1),[(0,0),(1,1)])
    def test_tie_and_empty(self):
        self.assertEqual(match_events([0.0,0.1],[0.015],.1),[(0,0)])
        self.assertEqual(match_events([], [0.1],.1),[])
        self.assertEqual(match_events([0.1], [],.1),[])
    def test_invalid(self):
        for x,y,t in [([0.,0.],[],.1),([],[.2,.1],.1),([float('nan')],[],.1),([],[],-1)]:
            with self.assertRaises(ValueError):match_events(x,y,t)
if __name__=='__main__':unittest.main()
