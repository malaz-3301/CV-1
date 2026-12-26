import unittest
import numpy as np
from b2_engine.search import search_free_paths
from b2_engine.overlay import make_overlay,render_on_frame
class B2Tests(unittest.TestCase):
 def test_all_paths(self):
  out=search_free_paths(['CAT','ARO','RDX'],['CAT','CAR','DOG'])
  self.assertEqual({w:len(v) for w,v in out.items()},{'CAT':1,'CAR':3,'DOG':0})
  for word,paths in out.items():
   for path in paths:
    self.assertEqual(len(set(path)),len(path))
    self.assertEqual(len(path),len(word))
    self.assertTrue(all(max(abs(a[0]-b[0]),abs(a[1]-b[1]))==1 for a,b in zip(path,path[1:])))
 def test_unread_cells(self):
  self.assertEqual(len(search_free_paths([['C',None],['A','T']],['CAT'])['CAT']),1)
 def test_projection(self):
  geometry=dict(warp_height=90,warp_width=90,row_centers=[15,45,75],column_centers=[15,45,75],inverse_homography_matrix=np.eye(3))
  path=[(0,0),(1,1),(2,2)];overlay=make_overlay(geometry,path)
  self.assertEqual(overlay.shape,(90,90,4))
  self.assertGreater(float(overlay[...,3].max()),0)
  frame=np.full((90,90,3),255,np.uint8)
  self.assertTrue(np.any(render_on_frame(frame,geometry,path)!=frame))
if __name__=='__main__':unittest.main()
