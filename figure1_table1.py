
#! usr/bin/env python3

import numpy as np
from scipy.stats import norm
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt
import utils

plt.style.use('default')


M = 10000
N = 1000
minimal_leaves = 1
sigma = [1 for k in range(N)]
d = 10
YD_statistics = []
# Common correlation rho
rho = .8
cov = rho*np.ones((d,d)) + (1-rho)*np.identity(d)
mu = np.zeros(d)


for m in range(M):
	X = np.random.multivariate_normal(mu, cov, size = N)
	mus = [0 for x in X]
	Y = np.random.normal(mus, sigma)
	cart = DecisionTreeRegressor(max_depth=1, min_samples_leaf = minimal_leaves).fit(X, Y)
	YD_statistics.append(utils.get_YD_statistics(cart)[0])

### Compute empirical cdf
Z = np.array(YD_statistics)
Z = np.sort(Z)
F_emp = np.array(range(len(Z)))/float(len(Z))
Z = np.append(0, Z)
Z = np.append(Z, 20)
F_emp = np.append(0, F_emp)
F_emp = np.append( F_emp, 1)

### approx cdf
x = np.arange(0.1,20,.001)
Fs_calc = [1 - utils.Psi(N, u, d) for u in x]


#### Print empirical quatile, approx quatile

for k in range(len(F_emp)):
	if F_emp[k] > 0.95:
		print('emp_quantile: ', Z[k])
		break

for k in range(len(Fs_calc)):
	if Fs_calc[k] > 0.95:
		print('appr_quantile: ', x[k])
		break



#### Plot ###

fig, ax = plt.subplots(1, 1)
ax.set_xlim([10, 18])
ax.set_ylim([0.5, 1])
plt.plot( Z,  F_emp)
plt.plot( x,  Fs_calc)
plt.axhline(y = 0.95, linestyle = '--') 
plt.savefig("out.pdf", bbox_inches="tight", transparent=True)
plt.show()




