import unittest
from pronunciation_collision_contract import foil_classification
class PronunciationCollisionTests(unittest.TestCase):
 def classify(self,**kwargs):
  a=dict(kind='natural',accepted_paths=[['m','eh','r','ow']],foil_paths=[['m','ae','r','ow']],actual_target_tokens=[1,2,3],actual_foil_tokens=[1,4,3],target_pcm_sha='a'*64,foil_pcm_sha='b'*64,possible_collision=False,exact_native_intervention=True,verified_acoustic_difference=True,verified_complete_nonhomophone=True)
  a.update(kwargs);return foil_classification(**a)
 def test_possible_natural_collision(self):
  self.assertEqual(self.classify(possible_collision=True),'COLLISION')
  self.assertEqual(self.classify(foil_paths=[['m','eh','r','ow'],['m','ae','r','ow']]),'COLLISION')
 def test_identical_observation(self):
  self.assertEqual(self.classify(foil_pcm_sha='a'*64),'COLLISION')
  self.assertEqual(self.classify(actual_foil_tokens=[1,2,3]),'COLLISION')
 def test_engineered_not_strict(self):
  self.assertEqual(self.classify(kind='engineered'),'TECHNICAL_CONTRAST_ONLY')
  self.assertEqual(self.classify(kind='engineered',verified_acoustic_difference=False),'UNQUALIFIED')
  self.assertEqual(self.classify(kind='engineered',foil_pcm_sha='a'*64),'UNQUALIFIED')
 def test_missing_invalid(self):
  self.assertEqual(self.classify(foil_paths=[]),'UNQUALIFIED')
  self.assertEqual(self.classify(foil_pcm_sha='missing'),'UNQUALIFIED')
  self.assertEqual(self.classify(verified_complete_nonhomophone=False),'UNQUALIFIED')
  with self.assertRaises(ValueError):self.classify(possible_collision='false')
 def test_disjoint_verified_candidate_only(self):
  self.assertEqual(self.classify(),'STRICT_NEGATIVE_CANDIDATE')
