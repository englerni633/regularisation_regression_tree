
#! usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from sklearn import tree
import utils

#### seed for random generation ####
np.random.seed(20)

#### Data ####
(X, Y) = utils.generate_neufeldt_data(1, 1, n=500, sigma = 1)


#### Algorithm p_sum_tree ####
def get_p_sum_tree(X, Y, depth_cart, min_samples_leaf, delta):
	cart = tree.DecisionTreeRegressor(max_depth=depth_cart, min_samples_leaf = min_samples_leaf, random_state=0).fit(X, Y)
	ccp_alphas = cart.cost_complexity_pruning_path(X, Y)['ccp_alphas']
	flipped_ccps = np.flip(ccp_alphas)
	d = len(X[0])
	for k in range(len(flipped_ccps)):
		subtree = tree.DecisionTreeRegressor(max_depth=depth_cart, min_samples_leaf = min_samples_leaf, random_state=0, ccp_alpha = flipped_ccps[k]).fit(X, Y)
		cum_pval = utils.get_cum_p_val(subtree, d)
		if (cum_pval <= delta):
			p_sum_tree = subtree
		else:
			return p_sum_tree

#### Run code ####
p_sum_tree = get_p_sum_tree(X, Y, 4, 20, .5)	

#### Plot ####
tree.plot_tree(p_sum_tree, fontsize = 7, impurity = False, label = 'none')
plt.show()






	



