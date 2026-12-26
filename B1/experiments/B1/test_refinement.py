import unittest
from types import SimpleNamespace
import cv2 as cv
import numpy as np
from src.B1.recognition import count_dot_cores, split_cell, ArabicReader
from src.T4.stability import T4TemporalRecognitionController
from src.T4.arabic_evidence import ArabicCellEvidence

class RefinementTests(unittest.TestCase):
    def test_touching_dots(self):
        m=np.zeros((12,20),np.uint8); cv.circle(m,(5,6),4,1,-1);cv.circle(m,(14,6),4,1,-1);cv.line(m,(5,6),(14,6),1,1)
        self.assertEqual(count_dot_cores(m),2)
    def test_single_dot(self):
        m=np.zeros((12,12),np.uint8); cv.circle(m,(6,6),4,1,-1)
        self.assertEqual(count_dot_cores(m),1)
    def test_frame_rule(self):
        c=np.full((48,48),255,np.uint8);cv.rectangle(c,(22,16),(25,32),0,-1)
        cv.rectangle(c,(0,0),(47,4),0,-1);cv.rectangle(c,(0,0),(4,47),0,-1)
        p=split_cell(c);self.assertIsNotNone(p);self.assertLess(p.aspect,.5);self.assertEqual(p.signature,(0,0))
    def test_repeated_votes_and_unknown(self):
        ctl=T4TemporalRecognitionController(True)
        for i in range(25):
            m=np.full((8,8),'ب');m[0,0]='?'
            o=ctl.update(SimpleNamespace(matrix=m),i)
        self.assertFalse(o['matrix_stable']); self.assertEqual(o['consensus'][0,0],'?')
    def test_interleaved_missing_cells(self):
        ctl=T4TemporalRecognitionController(True)
        for i in range(25):
            m=np.full((8,8),'ب');m[0,0]='?' if i%3==0 else 'ب'
            o=ctl.update(SimpleNamespace(matrix=m),i)
        self.assertTrue(o['matrix_stable']);self.assertTrue(np.all(o['stable_matrix']=='ب'))
    def test_contradiction(self):
        e=ArabicCellEvidence();m=np.full((8,8),'ب')
        for _ in range(7):e.update(m,m)
        x=m.copy();x[0,0]='ت'
        for _ in range(3):out=e.update(x,None)
        self.assertEqual(out[0,0],'?')
    def test_replacement_reset(self):
        e=ArabicCellEvidence();m=np.full((8,8),'ب')
        for _ in range(7):e.update(m,m)
        self.assertTrue(np.all(e.update(np.full((8,8),'ت'),None)=='?'))
    def test_duplicate_not_a_vote(self):
        ctl=T4TemporalRecognitionController(True);m=SimpleNamespace(matrix=np.full((8,8),'ب'))
        ctl.update(m,1)
        for _ in range(10): self.assertFalse(ctl.update(m,1)['accepted'])
        self.assertEqual(ctl.voter.get_frame_count(),1)
    def test_blank_not_a_letter(self):
        self.assertEqual(ArabicReader().read(np.full((48,48),255,np.uint8)),())
if __name__=='__main__':
    cv.setNumThreads(2);unittest.main(verbosity=2)
