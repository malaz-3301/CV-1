"""Independent per-cell temporal evidence; no dictionary or truth input."""
from collections import deque
import numpy as np
from src.B1.alphabet import ARABIC

class ArabicCellEvidence:
    def __init__(self, window=15):
        self.window=window
        self.reset()

    def reset(self):
        self.history=deque(maxlen=self.window)
        self.confirmed=self.age=self.conflicts=None

    def update(self, raw, short):
        raw=np.asarray(raw,dtype='<U1')
        if self.confirmed is not None:
            if raw.shape!=self.confirmed.shape:
                self.reset()
            else:
                jointly_known=(raw!='?') & (self.confirmed!='?')
                if jointly_known.mean()>=.65 and np.mean(raw[jointly_known]!=self.confirmed[jointly_known])>=.30:
                    self.reset()
        if self.confirmed is None:
            self.confirmed=np.full(raw.shape,'?',dtype='<U1')
            self.age=np.zeros(raw.shape,np.int16)
            self.conflicts=np.zeros(raw.shape,np.int16)
        self.history.append(raw.copy())
        # An old confirmed value survives only brief unread/contradictory
        # observations; repeated contradictions revoke it immediately.
        known=raw!='?'
        support=(raw==self.confirmed)&known
        conflict=known & (self.confirmed!='?') & ~support
        self.age=np.minimum(self.age+1,30); self.age[support]=0
        self.conflicts=np.where(support,0,self.conflicts+conflict)
        revoke=(self.age>12)|(self.conflicts>=3)
        self.confirmed[revoke]='?';self.conflicts[revoke]=0
        if len(self.history)>=5:
            a=np.array(list(ARABIC)); frames=np.stack(self.history)
            count=(frames[...,None]==a).sum(0);total=count.sum(-1);best=count.max(-1)
            # Longer window still requires 80% agreement and at least 6
            # actual votes. No guessing of missing/ambiguous characters.
            proposed=a[count.argmax(-1)]
            strong=(best>=6)&(best>=.8*total)
            # Require fresh supporting observations before adoption (or
            # re-adoption after a contradiction), preventing stale history.
            fresh=(frames[-3:]==proposed).sum(0)>=2
            adopt=(self.confirmed=='?') & strong & fresh
            if short is not None:
                short=np.asarray(short)
                short_fresh=(frames[-3:]==short).sum(0)>=2
                quick=(self.confirmed=='?') & (short!='?') & short_fresh
                self.confirmed[quick]=short[quick];self.age[quick]=0
                adopt &= ~quick
            self.confirmed[adopt]=proposed[adopt];self.age[adopt]=0
        return self.confirmed.copy()
