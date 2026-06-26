
#! usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn import tree
import utils

df = pd.read_csv('./datasets/swmotorcycle.csv')  

df = df[df['ClaimAmount'] > 0]
df = df[['ClaimAmount', 'OwnerAge',  'Gender', 'Area', 'RiskClass', 'VehAge', 'BonusClass']]

df = df.replace({'Male': 0})
df = df.replace({'Female': 1})

areas = df['Area'].unique()
bonusClasses = df['BonusClass'].unique()
riskClasses = df['RiskClass'].unique()
for k in range(len(areas)):
	df.replace(areas[k], k, inplace = True)

for k in range(1,8):
	df.replace('BM' + str(k), k, inplace = True)

['EV ratio 6-8' 'EV ratio 9-12' 'EV ratio <5' 'EV ratio 13-15'
 'EV ratio 20-24' 'EV ratio 16-19' 'EV ratio >25']


df.replace('EV ratio <5',0, inplace = True)
df.replace('EV ratio 6-8',1, inplace = True)
df.replace('EV ratio 9-12',2, inplace = True)
df.replace('EV ratio 13-15',3, inplace = True)
df.replace('EV ratio 16-19',4, inplace = True)
df.replace('EV ratio 20-24',5, inplace = True)
df.replace('EV ratio >25',6, inplace = True)


#print(df)

X, Y = df[['OwnerAge',  'Gender', 'Area', 'RiskClass', 'VehAge', 'BonusClass']].to_numpy(), df['ClaimAmount'].to_numpy()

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
p_sum_tree = get_p_sum_tree(X, Y, 10, 5, 0.5)	

residuals = Y - p_sum_tree.predict(X) 


#### Plot ####
#plt.scatter(df['VehAge'], residuals)
tree.plot_tree(p_sum_tree, fontsize = 7, impurity = False, label = 'none')
plt.show()
