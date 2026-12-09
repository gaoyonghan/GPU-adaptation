"""CPU regression checks for the chosen matching policy."""
import unittest
from types import SimpleNamespace
import torch
from adapter import match
class NearestNeighborTests(unittest.TestCase):
 def feature(self,rows):return SimpleNamespace(descriptors=torch.tensor(rows,dtype=torch.float32).reshape(-1,2))
 def test_mutual_filter_removes_one_way_neighbor(self):
  pairs,scores=match(None,self.feature([[1,0],[0,1],[-1,0]]),self.feature([[0,1],[1,0]]),None,None)
  self.assertEqual(pairs.tolist(),[[0,1],[1,0]])
  self.assertEqual(scores.tolist(),[1.,1.])
 def test_empty_features(self):
  for a,b in [([],[[1,0]]),([[1,0]],[]),([],[])]:
   pairs,scores=match(None,self.feature(a),self.feature(b),None,None)
   self.assertEqual(tuple(pairs.shape),(0,2));self.assertEqual(len(scores),0)
 def test_tie_is_deterministic_and_bijective(self):
  pairs,_=match(None,self.feature([[1,0],[1,0]]),self.feature([[1,0]]),None,None)
  self.assertEqual(pairs.tolist(),[[0,0]])
 def test_no_implicit_similarity_threshold(self):
  pairs,scores=match(None,self.feature([[1,0]]),self.feature([[-1,0]]),None,None)
  self.assertEqual(pairs.tolist(),[[0,0]]);self.assertEqual(scores.tolist(),[0.])
if __name__=="__main__":unittest.main(verbosity=2)
