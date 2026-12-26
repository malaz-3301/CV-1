"""V3.2 correctness regression; no camera, no time-based pass assertions."""
import unittest
from unittest.mock import patch
from pathlib import Path
import cv2 as cv
import numpy as np
from src.B1 import recognition as rec
from src.T5.fast_projection import FastARProjector
from src.T5.projection import ARProjector, ProjectedOverlay
from src.T4.async_recognition import T4AsyncRecognitionController

class PerformanceRegression(unittest.TestCase):
    def test_projection_equivalent_and_occlusion_transparent(self):
        rng=np.random.default_rng(8)
        frame=rng.integers(0,256,(720,1280,3),dtype=np.uint8)
        a=rng.random((200,300,4),dtype=np.float32);a[...,:3]*=a[...,3:4];a[:40]=0
        p=ProjectedOverlay(a,(10,15,310,215))
        expected=ARProjector.composite(frame,p);actual=FastARProjector.composite(frame,p)
        self.assertLessEqual(np.max(np.abs(expected.astype(np.int16)-actual.astype(np.int16))),1)
        np.testing.assert_array_equal(actual[15:55,10:310],frame[15:55,10:310])
        np.testing.assert_array_equal(actual[215:],frame[215:])
    def test_projection_empty(self):
        a=np.zeros((20,20,3),np.uint8);p=ProjectedOverlay(np.zeros((0,0,4),np.float32),(1,1,1,1))
        np.testing.assert_array_equal(FastARProjector.composite(a,p),a)
    def test_matrix_backends(self):
        from src.B1.grid import detect_arabic_grid
        from src.T3.t2_bridge import extract_grid
        root=Path(__file__).resolve().parents[2]
        p=root/'outputs/B1/history_v31/refinement_v31/snapshots/snapshot_20261225_042842_892787.webp'
        frame=cv.imdecode(np.frombuffer(p.read_bytes(),np.uint8),cv.IMREAD_COLOR)
        g=detect_arabic_grid(frame);grid,_=extract_grid(frame,g);cells=grid.cell_images.reshape(-1,48,48)
        reader=rec.ArabicReader()
        with patch.object(rec,'_matrix_backend',return_value='opencv'): a=reader.read_many(cells)
        with patch.object(rec,'_matrix_backend',return_value='numpy'): b=reader.read_many(cells)
        self.assertEqual([[c.letter for c in row] for row in a],[[c.letter for c in row] for row in b])
        for ra,rb in zip(a,b):
            np.testing.assert_allclose([c.score for c in ra],[c.score for c in rb],atol=1e-6)
    def test_fast_split_preserves_classifier_features(self):
        c=np.full((48,48),255,np.uint8);cv.rectangle(c,(7,28),(40,33),0,-1);cv.circle(c,(18,17),4,0,-1);cv.circle(c,(27,17),4,0,-1);cv.line(c,(18,17),(27,17),0,1)
        a=rec.split_cell(c);b=rec.split_cell(c,measure_dot_cores=False)
        self.assertIsNotNone(a);self.assertIsNotNone(b)
        for name in ('body','dots','dot_layout','full'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        self.assertEqual(a.component_signature,b.component_signature)
    def test_cooldown_does_not_submit(self):
        from time import perf_counter
        ctl=T4AsyncRecognitionController(('كتاب',),worker=object())
        try:
            ctl.start_session(1);ctl.cooldown_s=.2;ctl.last_completed_at=perf_counter()
            self.assertEqual(ctl.submit(None,None,None,2),(False,'READ_INTERVAL'))
            self.assertEqual(ctl.stats['submitted_jobs'],0)
        finally:ctl.close()

if __name__=='__main__':
    cv.setNumThreads(2);unittest.main(verbosity=2)
