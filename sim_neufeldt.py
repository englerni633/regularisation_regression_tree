
#! usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn import tree
from sklearn.tree import DecisionTreeRegressor
import utils
#import dtreeviz


#### seed for random generation ####

np.random.seed(20)

#### Hyperparameters ####

N = 500
delta = .05


# 10-dimensional Gaussian
d = 10
rho = 0
covX = rho*np.ones((d,d)) + (1-rho)*np.identity(d)
muX = np.zeros(d)
X = np.random.multivariate_normal(muX, covX, size = N)
#X = np.random.normal(0, 1, size = (N, d))


#### Regression functions ####

# Neufeld example
b = 1
a = 1
mu = lambda x: b*(1 if x[0] <= 0 else 0)*(1 + a*(1 if x[1] > 0 else 0) + (1 if x[1]*x[2] > 0 else 0))

print('Building Neufeld tree with a = ' + str(a) + ' and b = ' + str(b) )
print('True number of leaves: 5' )


#### Responses ####

sigma_sq = 1**2
mus = [mu(x) for x in X]
Y = np.random.normal(mus, sigma_sq, N)


#### CART tree ####

K = 4
min_dp_leaf = 20
cart = DecisionTreeRegressor(max_depth=K, min_samples_leaf = min_dp_leaf, random_state=0).fit(X, Y)
print('Building cart tree of max depth ' + str(K) + ' and minimal points per leaf ' + str(min_dp_leaf) + ' for N = ' + str(N)) 
cart_n_leaves = cart.get_n_leaves()
print('number of leaves cart', cart_n_leaves)

#### Validation #####

X_test = np.random.normal(0, 1, size = (N, d))
mus_test = [mu(x) for x in X_test]
Y_test = np.random.normal(mus_test, sigma_sq, N)
#print('Score (R^2): ', cart.score(X_test, Y_test))
pred_train = cart.predict(X)
pred_test = cart.predict(X_test)
msep = utils.get_MSE(Y_test, pred_test)
mse = utils.get_MSE(Y, pred_train)

print('Overfitting: MSEP, MSE and sigma^2: ' + str(msep) + ', ' + str(mse) + ', ' + str(sigma_sq))


#### U_max and p_values ######

YD_statistics = utils.get_YD_statistics(cart)
#print('YD:', YD_statistics)

p_values = utils.get_p_values(cart, d)
print('p_values', p_values)
print('sample_size: ', cart.tree_.n_node_samples)


#### Iterating through sequence of subtrees ####
print('Iterating through sequence of subtrees')
ccp_alphas = cart.cost_complexity_pruning_path(X, Y)['ccp_alphas']
flipped_ccps = np.flip(ccp_alphas)
print('ccp_alphas: ', ccp_alphas)
mseps = []
mses = []
n_leaves = [0]
cum_pvals = []
max_subtree_cum_pvals05 = 0
max_subtree_cum_pvals001 = 0
jump_count = 0

for k in range(len(flipped_ccps)):
	subtree = DecisionTreeRegressor(max_depth=K, min_samples_leaf = min_dp_leaf, random_state=0, ccp_alpha = flipped_ccps[k]).fit(X, Y)
	#print('# Leaves subtree: ', subtree.get_n_leaves())
	pred_subtree_test = subtree.predict(X_test)
	pred_subtree_train = subtree.predict(X)
	cum_pval = utils.get_cum_p_val(subtree, d)
	mse_subtree = utils.get_MSE(Y, pred_subtree_train)
	msep_subtree = utils.get_MSE(Y_test, pred_subtree_test)
	n_leaves.append(subtree.get_n_leaves())
	n_leaves_diff = n_leaves[-1] - n_leaves[-2]
	for l in range(n_leaves_diff):
		mseps.append(msep_subtree)
		mses.append(mse_subtree)
		cum_pvals.append(cum_pval)
	#print('subtree cum p_val: ', cum_pval)
	#print('subtree: ', subtree.get_n_leaves())
	#print('subtree p_vals: ', utils.get_p_values(subtree, d))
	if (cum_pval <= 0.001):
		max_subtree_cum_pvals001 = len(mseps) + 1 - n_leaves_diff
	if (cum_pval <= 0.05):
		max_subtree_cum_pvals05 = len(mseps) + 1 - n_leaves_diff
	



#print('MSEPS: ', mseps)


#tree.plot_tree(cart, fontsize = 7, impurity = False, label = 'none')

#print(n_leaves)
#print(len(mseps))

#print(cum_pvals)
plt.style.use('default')

x_axis = range(1, cart_n_leaves + 1)

plt.plot(x_axis, mseps)
plt.plot(x_axis, mses)
#plt.plot(x_axis, cum_pvals)
plt.axvline(x = max_subtree_cum_pvals05, linestyle = '--')
#plt.axvline(x = max_subtree_cum_pvals001, linestyle = '--')

plt.savefig("neufeld_MSEPS_stn05.pdf", bbox_inches="tight", transparent=True)




plt.show()





	



