import unittest,numpy as np
from occurrence_contract import deletion_classes,excess_mass,competing_roles
from deletion_odds import batch_mass

class OccurrenceContractTests(unittest.TestCase):
    def test_alias(self):
        self.assertEqual(deletion_classes([1,1,2],[(0,1),(1,2),(2,3)]),{(1,2):(0,1),(1,1):(2,)})
    def test_multitoken(self):
        self.assertEqual(deletion_classes([1,2,3,4],[(0,1),(1,3),(3,4)]),{(2,3,4):(0,),(1,4):(1,),(1,2,3):(2,)})
    def test_prior(self):
        x=np.zeros((1,6,3))
        np.testing.assert_allclose(np.exp(batch_mass(x,[1,2,1])),[84])
        np.testing.assert_allclose(excess_mass(x,[[1,2,1],[1,1],[1,2]]),0)
    def test_unreachable(self):
        x=np.zeros((1,2,3))
        self.assertTrue(np.isneginf(excess_mass(x,[[1,1]])[0,0]))
    def test_invalid(self):
        with self.assertRaises(ValueError):deletion_classes([1,2,3],[(0,1),(2,3)])

    def test_cross_role_alias(self):
        x=np.zeros((1,6,3))
        self.assertIsNone(competing_roles(x,[[[1,2]],[[1,2],[2]]]))
    def test_role_count(self):
        x=np.zeros((1,6,3));raw,neutral=competing_roles(x,[[[1,2,1]],[[1,2],[1,2]]])
        np.testing.assert_allclose(np.exp(raw),[[84,70]])
        np.testing.assert_allclose(neutral,0)
if __name__=='__main__':unittest.main()
