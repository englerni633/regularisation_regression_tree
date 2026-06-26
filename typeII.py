
#! usr/bin/env python3

import numpy as np
from scipy.stats import norm
from scipy.stats import foldnorm
#from sklearn import tree
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt
import utils




M = 1000
N = 100
minimal_leaves = 1
sigma_sq = 1
sigma_sqs = [sigma_sq for k in range(N)]
d = 1
delta = .05
p_vals = []
rho = .8
r = .2
kappa = N**(-r)
t0 = 1/2


print('step size: ', kappa)


covX = rho*np.ones((d,d)) + (1-rho)*np.identity(d)
muX = np.zeros(d)
#print(covX)

#print(foldnorm.cdf(1.96, 0))

def get_appr_quantile(n, delta, d):
	x = np.arange(0.1,20,0.01)
	for k in range(len(x)):
		if (utils.Psi(N, x[k], d) <= delta):
			return x[k]


def bound_U1_tail(u, n, sigma_sq, t0, kappa):
	a = np.sqrt(sigma_sq)*kappa*np.sqrt(n*t0*(1-t0))/(np.sqrt(sigma_sq + (kappa**2)*t0*(1-t0)))
	b = np.sqrt(sigma_sq/(sigma_sq + (kappa**2)*t0*(1-t0)))
	x = (a - np.sqrt(u))/b
	return foldnorm.cdf(x, 0)

u_app = get_appr_quantile(N, delta, d)
print('u_quantile: ', u_app)

detection_prob_bound = bound_U1_tail(u_app, N, sigma_sq, t0, kappa)
print('detection_prob_bound: ', detection_prob_bound)

for m in range(M):
	X = np.random.normal(0, 1, size = (N, d))
	#X = np.random.multivariate_normal(muX, covX, size = N)
	mus = [0 if x[0] <=0 else kappa for x in X]
	Y = np.random.normal(mus, sigma_sqs)
	cart = DecisionTreeRegressor(max_depth=1, min_samples_leaf = minimal_leaves).fit(X, Y)
	p_vals.append(utils.get_p_values(cart, d)[0])
	p_vals.append(utils.get_p_values(cart, d)[0])
frac_correct_detections = sum([1 if p <= delta else 0 for p in p_vals])/len(p_vals)

print('frac_correct_detections: ', frac_correct_detections)




x_axis = np.arange(100, 6000, 100)
detection_prob_bound_list = []
frac_correct_detections_list = []
kappas = []

for N in x_axis:
	print('Iteration ' + str(N) + ' of ' + str(6000))
	sigma_sqs = [sigma_sq for k in range(N)]
	p_vals = []
	kappa = N**(-r)
	kappas.append(kappa)
	u = get_appr_quantile(N, delta, d)
	print('u: ', u)
	detection_prob_bound = bound_U1_tail(u, N, sigma_sq, t0, kappa)
	detection_prob_bound_list.append(detection_prob_bound)
	for m in range(M):
		X = np.random.normal(0, 1, size = (N, d))
		#X = np.random.multivariate_normal(muX, covX, size = N)
		mus = [0 if x[0] <=0 else kappa for x in X]
		Y = np.random.normal(mus, sigma_sqs)
		cart = DecisionTreeRegressor(max_depth=1, min_samples_leaf = minimal_leaves).fit(X, Y)
		p_vals.append(utils.get_p_values(cart, d)[0])
	frac_correct_detections = sum([1 if p <= delta else 0 for p in p_vals])/len(p_vals)
	frac_correct_detections_list.append(frac_correct_detections)


plt.style.use('default')
ax = plt.gca()
ax.set_ylim([0,1])

#plt.plot( x_axis,  detection_prob_bound_list)
plt.plot( x_axis,  frac_correct_detections_list)
plt.plot( x_axis,  kappas, color = '#2ca02c')
plt.axhline(y = 0.95, linestyle = '--') 

plt.savefig("typeII_r02_newnewnew.pdf", bbox_inches="tight", transparent=True)



plt.show()




