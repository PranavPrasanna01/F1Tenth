import numpy as np
from scipy.optimize import lsq_linear

data = np.loadtxt('maps/levine_centerline.csv', delimiter=',', comments='#')
c, w_right, w_left = data[:, :2], data[:, 2], data[:, 3]
N = len(c)
margin = 0.35   # distance to keep from walls (m)

# unit vector pointing left of the track at each point
t = np.roll(c, -1, axis=0) - np.roll(c, 1, axis=0)
t /= np.linalg.norm(t, axis=1)[:, None]
n = np.column_stack([-t[:, 1], t[:, 0]])

# second difference around the closed loop (measures bending)
I = np.eye(N)
D = np.roll(I, 1, axis=1) - 2*I + np.roll(I, -1, axis=1)

A = np.vstack([D * n[:, 0], D * n[:, 1]])
b = -np.concatenate([D @ c[:, 0], D @ c[:, 1]])
low = np.minimum(-(w_right - margin), 0)
high = np.maximum(w_left - margin, 0)

offset = lsq_linear(A, b, bounds=(low, high - 0 + 1e-9)).x
line = c + offset[:, None] * n
np.savetxt('waypoints.csv', line, delimiter=',', fmt='%.4f')
print('saved', N, 'points, biggest shift', round(np.abs(offset).max(), 2), 'm')
