
#! usr/bin/env python3

import numpy as np
from scipy.stats import norm
from scipy.stats import foldnorm
#from sklearn import tree
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt
import utils



M = 1000
minimal_leaves = 1
sigma = 1
d = 10
delta = .05
p_vals = []
rho = .8
r = .2
t0 = 1/2

covX = rho*np.ones((d,d)) + (1-rho)*np.identity(d)
muX = np.zeros(d)
#print(covX)

#print(foldnorm.cdf(1.96, 0))

def get_appr_quantile(n, delta, d):
	x = np.arange(0.1,20,0.01)
	for k in range(len(x)):
		if (utils.Psi(N, x[k], d) <= delta):
			return x[k]

x_axis_bound = 6000
x_axis = np.arange(100, x_axis_bound, 100)
frac_correct_detections_list = []
kappas = []


####### Fraction correct detections (independent covariates) ##############

for N in x_axis:
	print('Iteration ' + str(N) + ' of ' + str(x_axis_bound))
	sigmas = [sigma for k in range(N)]
	p_vals = []
	kappa = N**(-r)
	kappas.append(kappa)
	u = get_appr_quantile(N, delta, d)
	print('u: ', u)
	for m in range(M):
		X = np.random.normal(0, 1, size = (N, d))
		mus = [0 if x[0] <=0 else kappa for x in X]
		Y = np.random.normal(mus, sigmas)
		cart = DecisionTreeRegressor(max_depth=1, min_samples_leaf = minimal_leaves).fit(X, Y)
		p_vals.append(utils.get_p_values(cart, d)[0])
	frac_correct_detections = sum([1 if p <= delta else 0 for p in p_vals])/len(p_vals)
	frac_correct_detections_list.append(frac_correct_detections)


####### Fraction correct detections (dependent covariates) #############

frac_correct_detections_list2 = []

for N in x_axis:
	print('Iteration ' + str(N) + ' of ' + str(x_axis_bound))
	sigmas = [sigma for k in range(N)]
	p_vals = []
	kappa = N**(-r)
	u = get_appr_quantile(N, delta, d)
	print('u: ', u)
	for m in range(M):
		X = np.random.multivariate_normal(muX, covX, size = N)
		mus = [0 if x[0] <=0 else kappa for x in X]
		Y = np.random.normal(mus, sigmas)
		cart = DecisionTreeRegressor(max_depth=1, min_samples_leaf = minimal_leaves).fit(X, Y)
		p_vals.append(utils.get_p_values(cart, d)[0])
	frac_correct_detections = sum([1 if p <= delta else 0 for p in p_vals])/len(p_vals)
	frac_correct_detections_list2.append(frac_correct_detections)


### Plot

plt.style.use('default')
ax = plt.gca()
ax.set_ylim([0,1])

plt.plot( x_axis,  frac_correct_detections_list2)
plt.plot( x_axis,  frac_correct_detections_list)
plt.plot( x_axis,  kappas)
plt.axhline(y = 0.95, linestyle = '--') 

plt.savefig("out.pdf", bbox_inches="tight", transparent=True)


plt.show()




