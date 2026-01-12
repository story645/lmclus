#!/usr/bin/env python
# 
# gendata.py
# 
# Hannah Aizenman, 2011-01-05
# 
# Final for Pattern Recognition  
#
"""Generates observations for testing implementation"""
                                                                                                           
__docformat__ = "restructuredtext"  

# http://docs.python.org/library/os.html
import os

# http://docs.scipy.org/doc/numpy-1.6.0/reference/                                                         
import numpy as np 
# http://matplotlib.sourceforge.net/ 
import matplotlib                                                                                                           
# http://matplotlib.sourceforge.net/api/pyplot_api.html                                                                     
import matplotlib.pyplot as plt  
# http://matplotlib.sourceforge.net/mpl_toolkits/mplot3d/index.html
from mpl_toolkits.mplot3d import Axes3D

import utils

class LMmodel(object):
	"""Creates a linear manifold to sample points from
	
	Parameters
	----------			        
	mu: array_like
	    origin of linear manifold
	B: array_like
	    basis of linear manifold
	Bbar: array_like
	    orthogonal to B
	R: float
	    range of the data
	sigma: float
	    variance in the data
	
		
	Notes	
	----------
	| linear manifolds modeled as :math:`x = mu + B\\lambda + \\bar{B}\psi`
	| source: http://acc6.its.brooklyn.cuny.edu/~rbharpaz/MLDM_lmclus.pdf
	
	
	"""
	
	def __init__(self, mu, B, Bbar, R, sigma):
		self.__mu = mu
		self.__B = B
		self.__d = B.shape[0]
		self.__k = B.shape[-1]
		self.__Bbar = Bbar
		self.__kd = self.__d-self.__k
		self.__R = R
		self.__sigma = sigma
		
	def __repr__(self):
		return "<{0!s}({1!r})>".format(self.__class__,self.__dict__)
					
	def sample(self):
		"""Generates a sample point in the linear manifold model	
		
		Returns
		----------
		point: array_like
		    point in the linear manifold LMmodel
			
		"""
		lam = np.random.uniform(-self.__R/2.0, self.__R/2.0, size=(self.__k,1))
		psi = np.random.normal(0, self.__sigma, size = (self.__kd,1))
		return self.__mu + np.dot(self.__B, lam) + np.dot(self.__Bbar, psi)
	
def test_LMmodel(savedir="tests"):
	if not os.path.exists(savedir):
		utils.new_dir(savedir)
	manifold = LMmodel(np.array([0,0,2]), np.array([[1,0],[0,1],[0,0]]),
	                   np.array([0,0,1]).reshape(3,1), 1, .25)
	observations = np.vstack((manifold.sample() for i in range(1000)))
	fig = plt.figure()
	ax = fig.add_subplot(111, projection='3d')
	ax.scatter(observations[:,0], observations[:,1], observations[:,2])
	plt.savefig(os.path.join(savedir, "obs.png"))
	return				

def sim3clust(plot=False, **kwargs):
	seed = kwargs.get('seed')
	np.random.seed(seed=seed)
	savedir = kwargs.get('savedir', "tests")
	if not os.path.exists(savedir):
		utils.new_dir(savedir)
	n = kwargs.get('n',3) #hack so that 2 clusters can also be generated
	if n>3:
		raise ValueError("Function only supports simulating up to 3 dimensions")
	sigma = kwargs.get('sigma', .25)
	R = kwargs.get('R', 1)
	plotname = kwargs.get('plotname', "gen_{}clusters".format(n))
	#create sample data     
	B = np.array([[1,0],[0,1],[0,0]])
	Bbar = np.array([0,0,1]).reshape(3,1)
	man1 = LMmodel(np.array([0,0,0]).reshape(3,1), B, Bbar, R, sigma)
	man2 = LMmodel(np.array([0,0,2]).reshape(3,1), B, Bbar, R, sigma)
	man3 = LMmodel(np.array([1,1,0]).reshape(3,1), Bbar*4, B, R, sigma)
	obs1 = np.hstack((man1.sample() for i in range(1000)))
	obs2 = np.hstack((man2.sample() for i in range(1000)))
	obs3 = np.hstack((man3.sample() for i in range(1000)))
	if plot:
		#plot to make sure clusters don't overlap
		fig = plt.figure()
		ax = fig.add_subplot(111, projection='3d')
		ax.scatter(obs1[0],obs1[1], obs1[2], c='b')
		ax.scatter(obs2[0],obs2[1], obs2[2], c='r')
		ax.scatter(obs3[0],obs3[1], obs3[2], c='g')
		fig.savefig(os.path.join(savedir, "{}.png".format(plotname)))
	
	#only add as many clusters as asked
	obs = np.vstack((obs1.T, obs2.T, obs3.T)[:n])
	rind = np.arange(obs.shape[0])
	np.random.shuffle(rind)	
	return obs[rind]


if __name__ == "__main__":
	test_LMmodel()
	sim3clust(True)
	