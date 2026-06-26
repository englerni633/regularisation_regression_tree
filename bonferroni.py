
#! usr/bin/env python3

import numpy as np
from scipy.stats import norm
#from sklearn import tree
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt
import utils

plt.style.use('default')


M = 10000
N = 1000
minimal_leaves = 1
sigma_sq = [1 for k in range(N)]
d = 10
YD_statistics = []
rho = .8

cov = rho*np.ones((d,d)) + (1-rho)*np.identity(d)
mu = np.zeros(d)
print(cov)




for m in range(M):
	#X = np.random.normal(0, 1, size = (N, d))
	X = np.random.multivariate_normal(mu, cov, size = N)
	mus = [0 for x in X]
	Y = np.random.normal(mus, sigma_sq)
	cart = DecisionTreeRegressor(max_depth=1, min_samples_leaf = minimal_leaves).fit(X, Y)
	YD_statistics.append(utils.get_YD_statistics(cart)[0])


#print(YD_statistics)



Z = np.array(YD_statistics)
Z = np.sort(Z)
F_emp = np.array(range(len(Z)))/float(len(Z))

#X = np.arange(0,20,.01)
#axis = np.arange(0, 1, .0001)


#Z_max = np.array(YD_statistics_max)
#Z_max = np.sort(Z_max)
#F_emp_max = np.array(range(len(Z_max)))/float(len(Z_max))


#plt.plot(X, fs_calc, color = 'red', label = 'calculated')



#plt.plot(X, Fs_calc_2, color = 'purple', label = 'calculated2')



#plt.plot(Z_max, F_emp_max, color = 'green', label = '')

#plt.scatter(X1, Y, s = 10, color = 'blue', alpha = .5 )
#plt.plot(axis, mus, color = 'red', alpha = .5)

fig, ax = plt.subplots(1, 1)
ax.set_xlim([10, 18])
ax.set_ylim([0.5, 1])


Z = np.append(0, Z)
Z = np.append(Z, 20)

F_emp = np.append(0, F_emp)
F_emp = np.append( F_emp, 1)

x = np.arange(0.1,20,.001)
Fs_calc = [1 - utils.Psi(N, u, d) for u in x]

plt.plot( Z,  F_emp)
plt.plot( x,  Fs_calc)
plt.axhline(y = 0.95, linestyle = '--') 



for k in range(len(F_emp)):
	if F_emp[k] > 0.95:
		print('emp_quantile: ', Z[k])
		break

for k in range(len(Fs_calc)):
	if Fs_calc[k] > 0.95:
		print('appr_quantile: ', x[k])
		break


#plt.scatter(X[:,0], X[:, 1])
#approx_cdf_n50_d10_ind_newnew.png
plt.savefig("approx_cdf_n1000_d10_dep_newnew.pdf", bbox_inches="tight", transparent=True)


plt.show()




