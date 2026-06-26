
#! usr/bin/env python3

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm
#from sklearn import tree
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt


M = 10000
N = 1000
minimal_leaves = 1
sigma_sq = [.5 for k in range(N)]


YD_statistics = []
YD_statistics_max = []


def F_Tn_sq(n, u):
	K = np.sqrt(u) - ((2*(np.log(np.log(n))))**(-1/2))*(np.log(np.log(np.log(n))) + np.log(2))
	p = norm.cdf(K)**(2*np.log(n/2))
	return p


def F_Tn_sq_2(n, u):
	a = (2*(np.log(np.log(n))))**(-1/2)
	b = 1/a + np.log(np.log(np.log(n)))*a/2
	return np.exp(-2*(np.pi**(-1/2))*np.exp(-((np.sqrt(u) - b)/a)))

def f_Tn_sq(n, u):
	a = (2*np.log(n/2))
	c = ((2*(np.log(np.log(n))))**(-1/2))*(np.log(np.log(np.log(n))) + np.log(2))
	K = np.sqrt(u) - c
	return a*(K**(a-1))*np.exp(-(K**2)/2)/(2*np.sqrt(u)*np.sqrt(2*np.pi))



#print(F_Tn_sq(N, 10))
#print(F_Tn_sq_2(1000, 10))
	

mu = lambda x : 0 if x <= .5 else 0


for m in range(M):

	# Generate data for splitting
	X1 = np.random.uniform(0,1,N)
	mus = [0 if x <=.5 else 0 for x in X1]
	Y = np.random.normal(mus, sigma_sq)
	X = X1.reshape(-1, 1)
	clf = DecisionTreeRegressor(max_depth=1, min_samples_leaf = minimal_leaves).fit(X, Y)
	
	# Computing test statistics with splitting data
	in_A = list(clf.apply(X))
	in_A = [True if (in_A[k] == 1) else False for k in range(len(in_A))]
	n_A = sum(in_A)
	n_B = N - n_A
	Y_A = [Y[k] for k in range(N) if in_A[k]]
	Y_B = [Y[k] for k in range(N) if not in_A[k]]
	Y_A_mean = np.mean(Y_A)
	Y_B_mean = np.mean(Y_B)
	Y_mean = np.mean(Y)
	
	S_k = sum([(y - Y_A_mean)**2 for y in Y_A]) + sum([(y - Y_B_mean)**2 for y in Y_B])
	S = sum([(y - Y_mean)**2 for y in Y])
	YD = (S - S_k)/(S/len(Y))
	YD_statistics.append(YD)

'''
	# Computing R as a miminum of independent data.
	Y = np.random.normal(0, 1, N)
	YD_max = -float('inf')
	for s in range(minimal_leaves, N - minimal_leaves+1):
		n_A = s
		n_B = N - s
		Y_A = Y[:s]
		Y_B = Y[s:]
		Y_A_mean = np.mean(Y_A)
		Y_B_mean = np.mean(Y_B)
		Y_mean = np.mean(Y)
		S_k = sum([(y - Y_A_mean)**2 for y in Y_A]) + sum([(y - Y_B_mean)**2 for y in Y_B])
		S = sum([(y - Y_mean)**2 for y in Y])
		YD = (S - S_k)/(S/len(Y))
		if(YD > YD_max):
			YD_max = YD
	YD_statistics_max.append(YD_max)

'''	
'''
fig, ax = plt.subplots(1, 1)
ax.set_xlim([0, 70])	

plt.hist(YD_statistics, bins = 100, density = True,  alpha = .5, color = 'darkgreen')
'''
#plt.hist(Z_approx, bins = 100,density = True,  alpha = .7, color = 'red')





Z = np.array(YD_statistics)

Z = np.sort(Z)
F_emp = np.array(range(len(Z)))/float(len(Z))

#X = np.arange(0,20,.01)
#axis = np.arange(0, 1, .0001)


Z_max = np.array(YD_statistics_max)

Z_max = np.sort(Z_max)
F_emp_max = np.array(range(len(Z_max)))/float(len(Z_max))




#mus = [mu(x) for x in axis]

#fig, ax = plt.subplots(1, 1)
#ax.set_xlim([0, 1])
#ax.set_ylim([-2, 3])

#plt.plot(X, fs_calc, color = 'red', label = 'calculated')



#plt.plot(X, Fs_calc_2, color = 'purple', label = 'calculated2')



#plt.plot(Z_max, F_emp_max, color = 'green', label = '')

#plt.scatter(X1, Y, s = 10, color = 'blue', alpha = .5 )
#plt.plot(axis, mus, color = 'red', alpha = .5)

fig, ax = plt.subplots(1, 1)
ax.set_xlim([0, 17])


Z = np.append(0, Z)
Z = np.append(Z, 20)

F_emp = np.append(0, F_emp)
F_emp = np.append( F_emp, 1)

X = np.arange(0.1,20,.001)
Fs_calc = [F_Tn_sq(N, u) for u in X]

plt.plot( Z,  F_emp, color = 'blue', label = '', alpha = .7)
plt.plot( X,  Fs_calc, color = 'red', label = 'calculated', alpha = .7)
plt.axhline(y = 0.95, color = 'green', linestyle = 'dashed', alpha = .7) 


#plt.plot( X,  Fs_calc, color = 'blue', label = '', alpha = .7, linewidth=1)
'''
for k in range(1,5):
	N= 3**(3**k)
	if(k==3):
		Fs_calc = [F_Tn_sq(N, u) for u in X]
		Fs_calc2 = [F_Tn_sq_2(N, u) for u in X]
		plt.plot( X,  Fs_calc, color = 'blue', label = '', alpha = .7, linewidth=1)
		plt.plot( X,  Fs_calc2, color = 'green', label = '', alpha = .7, linewidth=1)

	Fs_calc = [F_Tn_sq(N, u) for u in X]
	Fs_calc2 = [F_Tn_sq_2(N, u) for u in X]
	plt.plot( X,  Fs_calc, color = 'blue', label = '', alpha = .7, linewidth=.5)
	plt.plot( X,  Fs_calc2, color = 'green', label = '', alpha = .7, linewidth=.5)

'''

for k in range(len(F_emp)):
	if F_emp[k] > 0.95:
		print('emp_quantile: ', Z[k])
		break

for k in range(len(Fs_calc)):
	if Fs_calc[k] > 0.95:
		print('appr_quantile: ', X[k])
		break


print(sum([1 if yd < 9.98 else 0 for yd in YD_statistics]))


plt.show()




