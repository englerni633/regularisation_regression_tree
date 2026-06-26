
#! usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from sklearn import tree
import utils
from collections import defaultdict
import pdb
from scipy.stats import f

#### seed for random generation ####
np.random.seed(1)

#### Data ####
(X, Y) = utils.generate_neufeldt_data(1, 1, n=500, sigma = 1)
(X_test, Y_test) = (X[:150], Y[:150])
(X_train, Y_train) = (X[150:], Y[150:])
(X_val, Y_val) = utils.generate_neufeldt_data(1, 1, n=100, sigma = 1)

#### Create CART tree ######
depth_cart = 4
min_samples_leaf = 20
delta = 0.01



#### Find n_number and impurities for test data
def get_test_impurities(cart, X_test, Y_test):

	n_nodes = cart.tree_.node_count

	node_indicator = cart.decision_path(X_test)
	n_node_samples_test = np.array(node_indicator.sum(axis=0)).ravel()

	# map node -> list of test labels reaching it
	node_to_labels = defaultdict(list)

	for i in range(X_test.shape[0]):
		nodes = node_indicator.indices[node_indicator.indptr[i]:node_indicator.indptr[i+1]]
		for node in nodes:
			node_to_labels[node].append(Y_test[i])
	impurity_test = np.zeros(n_nodes)
	for node in range(n_nodes):
		impurity_test[node] = mse(node_to_labels[node])
	return impurity_test, n_node_samples_test

def mse(values):
    if len(values) == 0:
        return 0.0
    values = np.array(values)
    return np.mean((values - values.mean())**2)



def get_F_statistics(cart, impurity_test, n_node_samples_test):
    F_statistics = []
    p_vals_F = []
    node_count = cart.tree_.node_count
    children_left = cart.tree_.children_left
    children_right = cart.tree_.children_right
    impurities_test = impurity_test
    sample_size_test = n_node_samples_test
    for k in range(node_count):
        if(children_left[k] == -1):
            F_statistics.append(-1)
            p_vals_F.append(-1)
            continue
        n = sample_size_test[k]
        n_left = sample_size_test[children_left[k]]
        n_right = sample_size_test[children_right[k]]
        S = n*impurities_test[k]
        S_left = n_left*impurities_test[children_left[k]]
        S_right = n_right*impurities_test[children_right[k]]
        WSS = S_left + S_right
        BSS_list = []
        for l in iter_internal_nodes(cart, k):
        	n_l = sample_size_test[l]
        	n_left_l = sample_size_test[children_left[l]]
        	n_right_l = sample_size_test[children_right[l]]
        	S_l = n_l*impurities_test[l]
        	S_left_l = n_left_l*impurities_test[children_left[l]]
        	S_right_l = n_right_l*impurities_test[children_right[l]]
        	BSS_list.append(S_l - S_left_l - S_right_l)
        BSS = sum(BSS_list)
        car_L = len(BSS_list)
        n_leaves_k = car_L + 1
        F_statistic  = (BSS/WSS)*(n - n_leaves_k)/(car_L)
        F_statistics.append(F_statistic)
        dfnum = car_L
        dfden = n - n_leaves_k
        p_vals_F.append(1 - f.cdf(F_statistic,dfnum,dfden))    
    return F_statistics, p_vals_F

def iter_internal_nodes(tree, start_node):
    stack = [start_node]
    while stack:
        node_id = stack.pop()
        left = tree.tree_.children_left[node_id]
        right = tree.tree_.children_right[node_id]
        if left != -1: 
            yield node_id
            stack.append(right)
            stack.append(left)
            


def prune_to_cappelli(cart, p_vals, delta):
	nodes_to_prune = []
	for k in range(len(p_vals)):
		if p_vals[k] > delta :
			nodes_to_prune.append(k)
	utils.prune(nodes_to_prune, cart)

def get_leaves(cart):
	leaves = []
	stack = [0]
	while stack:
		node = stack.pop()
		left = cart.tree_.children_left[node]
		right = cart.tree_.children_right[node]
		if left != -1:
			stack.append(right)
			stack.append(left)
		else:
			leaves.append(node)
	return leaves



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


#### Cappelli #####
def get_cappelli_tree(X_train, Y_train, X_test, Y_test, depth_cart, min_samples_leaf, delta):
	cart = tree.DecisionTreeRegressor(max_depth=depth_cart, min_samples_leaf = min_samples_leaf, random_state=0).fit(X_train, Y_train)
	impurity_test, n_node_samples_test = get_test_impurities(cart, X_test, Y_test)
	stats, p_vals = get_F_statistics(cart, impurity_test, n_node_samples_test)
	Umax = utils.get_YD_statistics(cart)
	U_p_vals = utils.get_p_values(cart, len(X[0]))
	prune_to_cappelli(cart, p_vals, delta)
	return cart




#### Run code ####
p_sum_tree = get_p_sum_tree(X_train, Y_train, depth_cart, min_samples_leaf, delta)	
cappelli_tree = get_cappelli_tree(X_train, Y_train, X_test, Y_test, depth_cart, min_samples_leaf, delta)
pred_cap = cappelli_tree.predict(X_val)
pred_p_sum = p_sum_tree.predict(X_val)
val_error_cap = utils.get_MSE(Y_val, pred_cap)
val_error_p_sum = utils.get_MSE(Y_val, pred_p_sum)
print(val_error_cap)
print(val_error_p_sum)
comp_p_sum = get_leaves(p_sum_tree)
comp_cap = get_leaves(cappelli_tree)
print(comp_cap)
print(comp_p_sum)

###### Comparison ############

M = 200

val_msep_cap = []
val_msep_p_sum = []
comp_cap = []
comp_p_sum = []

for m in range(M):
	(X, Y) = utils.generate_neufeldt_data(1, 1, n=500, sigma = 1)
	(X_test, Y_test) = (X[:150], Y[:150])
	(X_train, Y_train) = (X[150:], Y[150:])
	(X_val, Y_val) = utils.generate_neufeldt_data(1, 1, n=100, sigma = 1)
	p_sum_tree = get_p_sum_tree(X, Y, depth_cart, min_samples_leaf, delta)	
	cappelli_tree = get_cappelli_tree(X, Y, X_test, Y_test, depth_cart, min_samples_leaf, delta)
	pred_cap = cappelli_tree.predict(X_val)
	pred_p_sum = p_sum_tree.predict(X_val)
	val_msep_cap.append( utils.get_MSE(Y_val, pred_cap))
	val_msep_p_sum.append( utils.get_MSE(Y_val, pred_p_sum))
	comp_p_sum.append( len(get_leaves(p_sum_tree)))
	comp_cap.append( len(get_leaves(cappelli_tree)))


abs_corr_comp_p_sum = sum([1 if comp == 5 else 0 for comp in comp_p_sum])
prop_corr_comp_p_sum = abs_corr_comp_p_sum/M
abs_corr_comp_cap = sum([1 if comp == 5 else 0 for comp in comp_cap])
prop_corr_comp_cap = abs_corr_comp_cap/M

val_diff_msep = np.array(val_msep_cap) - np.array(val_msep_p_sum)

abs_val_diff = sum([1 if val >= 0 else 0 for val in val_diff_msep])
prop_val_diff_pos = abs_val_diff/M

print(prop_corr_comp_p_sum, abs_corr_comp_p_sum)
print(prop_corr_comp_cap, abs_corr_comp_cap)
print(prop_val_diff_pos, abs_val_diff)



#### Plot ####

plt.style.use('default')
fig, ax = plt.subplots()
ax.set_xlim([0.7, 2])
ax.set_ylim([.7, 2])
x = np.linspace(*ax.get_xlim())
plt.plot(val_msep_p_sum, val_msep_cap, 'o', markersize=3)
#plt.plot(val_msep_p_sum)
ax.plot(x, x, linestyle = '--', color = 'black', alpha = .5)
#plt.plot(val_diff_msep, 'o', markersize=3)
#plt.plot(comp_cap,  'o', markersize=2)
#plt.plot(comp_p_sum,  '+', markersize=3)
plt.savefig("out.pdf", bbox_inches="tight", transparent=True)

#tree.plot_tree(p_sum_tree, fontsize = 7, impurity = False, label = 'none',  node_ids = True)
#tree.plot_tree(cappelli_tree, fontsize = 7, impurity = False, label = 'none',  node_ids = True)
plt.show()






