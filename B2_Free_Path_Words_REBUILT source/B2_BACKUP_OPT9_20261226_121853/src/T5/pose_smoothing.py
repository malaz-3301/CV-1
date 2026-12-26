import numpy as np


def _corners(value):
    p = np.asarray(value, dtype=np.float64)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        raise ValueError("Expected four finite XY corners")
    edges = np.roll(p, -1, axis=0) - p
    nxt = np.roll(edges, -1, axis=0)
    cross = edges[:, 0]*nxt[:, 1] - edges[:, 1]*nxt[:, 0]
    if not (np.all(cross > 1e-6) or np.all(cross < -1e-6)):
        raise ValueError("Corners must form a nondegenerate convex quadrilateral")
    return p


def _alpha(cutoff, dt):
    return 2*np.pi*cutoff*dt / (1 + 2*np.pi*cutoff*dt)


def _homography(source, destination, backend):
    if backend == "opencv":
        import cv2
        return cv2.getPerspectiveTransform(source.astype(np.float32), destination.astype(np.float32))
    def normalize(p):
        mean = p.mean(axis=0)
        scale = np.sqrt(2) / np.mean(np.linalg.norm(p-mean, axis=1))
        T = np.array([[scale,0,-scale*mean[0]],[0,scale,-scale*mean[1]],[0,0,1.]])
        return (p-mean)*scale, T
    src, S = normalize(source)
    dst, D = normalize(destination)
    A = []
    for (x,y),(u,v) in zip(src,dst):
        A.extend(([x,y,1,0,0,0,-u*x,-u*y,-u],
                  [0,0,0,x,y,1,-v*x,-v*y,-v]))
    _, _, vh = np.linalg.svd(A)
    return np.linalg.inv(D) @ vh[-1].reshape(3,3) @ S


def _checked_homography(H, source, destination):
    H = np.asarray(H, dtype=np.float64)
    if not np.isfinite(H).all() or np.linalg.matrix_rank(H) != 3:
        raise ValueError("Invalid rendering homography")
    q = np.column_stack((source, np.ones(4))) @ H.T
    den = q[:,2]
    if np.any(np.abs(den) < 1e-12) or not (np.all(den > 0) or np.all(den < 0)):
        raise ValueError("Projection crosses infinity")
    if np.max(np.linalg.norm(q[:,:2]/den[:,None] - destination,axis=1)) > 0.05:
        raise ValueError("Rendering corner correspondence inconsistent")
    return H


class PoseSmoother:

    def __init__(self, min_cutoff=1.5, beta=0.035, derivative_cutoff=1.0,
                 max_gap=0.5, backend="opencv"):
        values = np.asarray([min_cutoff,beta,derivative_cutoff,max_gap],float)
        if not np.isfinite(values).all() or min_cutoff<=0 or beta<0 or derivative_cutoff<=0 or max_gap<=0:
            raise ValueError("Invalid filter parameters")
        if backend not in ("opencv","numpy"):
            raise ValueError("Unknown backend")
        self.min_cutoff, self.beta, self.derivative_cutoff = min_cutoff, beta, derivative_cutoff
        self.max_gap, self.backend = max_gap, backend
        self.reset()

    def reset(self):
        self._key = self._time = self._raw = self._filtered = None
        self._velocity = np.zeros((4,2),dtype=np.float64)

    def update(self, geometry, timestamp, *, session_id):
        try:
            if session_id is None or not np.isfinite(timestamp):
                raise ValueError("Valid session ID and monotonic timestamp required")
            raw = _corners(geometry["corners"])
            destination = _corners(geometry["destination_points"])
            key = (session_id,int(geometry["warp_width"]),int(geometry["warp_height"]),
                   tuple(destination.ravel()))
            dt = None if self._time is None else float(timestamp)-self._time
            if self._key != key or dt is None or dt <= 0 or dt > self.max_gap:
                self.reset()
                filtered = raw.copy()
            else:
                velocity = (raw-self._raw)/dt
                d_alpha = _alpha(self.derivative_cutoff,dt)
                self._velocity += d_alpha*(velocity-self._velocity)
                speed = np.max(np.linalg.norm(self._velocity,axis=1))
                cutoff = self.min_cutoff+self.beta*speed
                a = _alpha(cutoff,dt)
                filtered = self._filtered+a*(raw-self._filtered)
                try:
                    _corners(filtered)
                    def winding(p):
                        return np.sign(np.linalg.det(np.stack((p[1]-p[0],p[2]-p[1]))))
                    if winding(filtered) != winding(raw):
                        raise ValueError("Smoothed winding changed")
                except ValueError:
                    self.reset()
                    filtered = raw.copy()
            H = _checked_homography(_homography(filtered,destination,self.backend),filtered,destination)
            inverse = _checked_homography(np.linalg.inv(H),destination,filtered)
            self._key,self._time,self._raw,self._filtered = key,float(timestamp),raw.copy(),filtered.copy()
            return dict(geometry,corners=filtered,homography_matrix=H,inverse_homography_matrix=inverse)
        except (ValueError,TypeError,KeyError,np.linalg.LinAlgError):
            self.reset()
            raise
