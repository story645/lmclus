#!/usr/bin/env python
# 
# lmclus.py
# 
# Hannah Aizenman, 2011-01-02
# 
# Final for Pattern Recognition  
#
"""Calculates a measure of the Goodness of Separation"""
                                                                                                           
__docformat__ = "restructuredtext"  

# http://docs.python.org/2.7/library/logging.html
import logging
# http://docs.scipy.org/doc/numpy-1.6.0/reference/                                                         
import numpy as np 

import thresherror                                                                                        
import findmaxima
import utils

log = logging.getLogger(utils.LOGNAME)

def evalgoodness(distances, numbins=100):
	"""Finds the minimum threshold and goodness of seperation 
	
	Parameters
	----------
	distances: array_like
	    distances between points and manifold
	numbins: int, optional
	    number of bins to use when histogramming thresholds
	
	
	Returns
	----------
	G: float
	    goodness of seperation                                                                       
	T: float
	    minumum error threshold 
	
		
	See Also
	----------
	lmclus.thresherror.J : Criterion for minimum error threshold
	criterion_depth: J(T')-J(T)
	discriminability: Separation in histogram
	
	
	Notes
	----------
	Uses modified Kittler & Illingworth method
	
	
	"""
	sdist = np.sort(distances)
	ts = np.linspace(sdist[0], sdist[-1], numbins)
	Jts = np.hstack((thresherror.J(sdist, t) for t in ts))
	T, _, depth = criterion_depth(Jts, ts)
	G =  discriminability(distances, T) * depth
	return G, T

def criterion_depth(Jts, ts):
	""" Finds the minimum error threshold T, its local maxima T', and 
	the depth of the criterion function (J(T')-J(T).
	
	Parameters
	----------
	Jts: array_like
	    minimum errors for the thresholds in ts
	ts: array_like
	    bin edges of the distances histogram
	
		
	Returns
	----------
    	T: float
	    minimum threshold 
	T': float 
	    local maxima for T
	depth: float 
		J(T')-J(T)
	
		
	See Also
	----------
	lmclus.findmaxima.list_of_local_max: finds local maxima 
	
	"""
	Tind = Jts.argmin()                                                                                 	
	# assumes J(t) is well defined so all infinite 
	# values fall at the boundaries
	Jts[np.isposinf(Jts)] = -1*np.inf
	# used to find the closest local max to T                                                           
	lmax, lmax_ind = findmaxima.list_of_local_max(Jts)
	#If there is no local max, then depth is 0
	if not lmax:
		log.debug("No local maxima, so depth is 0")
		return ts[Tind], ts[Tind], 0.0
	# restore Jts
	Jts[np.isneginf(Jts)] = np.inf
	# finds the number in lmax_ind closest to t_ind
	# src: http://stackoverflow.com/a/2566508         
	Tp_ind = lmax_ind[(np.abs(np.array(lmax_ind)-Tind)).argmin()]
	return ts[Tind], ts[Tp_ind], Jts[Tp_ind]-Jts[Tind]

def discriminability(distances, T):
	"""Measure of seperation in distances using T as the 
    separator.
		
	Parameters
	----------
	distances: array_like                                                                                        
	    array of distances between points and manifold     
	T: float
	    minumum error threshold of the distances
	
		
	Returns
	----------
	discriminability: float
	    Measure of seperation in histogram of distances 
	
	"""
	h1 = distances[distances<=T]                                                                        
	h2 = distances[distances>T] 
	
	if not h1.any():
		log.debug("no values <= T")
		h1 = np.array([0])
	if not h2.any():
		log.debug("no values > T ")
		h2 = np.array([0])
		
	meandiff = (h1.mean() - h2.mean())**2
	stdsum = (h1.std()**2 + h2.std()**2)
	if stdsum == 0:
		log.debug("standard deviation is 0, using episilon=2**-53 instead")
		stdsum == 2**-53
	return meandiff/stdsum


def test_criterion_depth():
	dall = np.hstack((np.arange(0,4),np.arange(6,10)))
	ts = np.linspace(dall[0], dall[-1],100)
	Jts = np.hstack([thresherror.J(dall, t) for t in ts])
	T, T_prime, depth = criterion_depth(Jts, ts)  
	np.testing.assert_almost_equal(T, 3)
	np.testing.assert_almost_equal(T_prime,1.909090909090909)
	truedepth = thresherror.J(dall,T_prime)-thresherror.J(dall, T)
	np.testing.assert_almost_equal(depth, truedepth)
	
def test_discriminability():
	dall = np.hstack((np.arange(0,4),np.arange(6,10)))      
	disc = discriminability(dall, 3)
	np.testing.assert_almost_equal(disc, 14.4)
	
def test_evalgoodness():
	dall = np.hstack((np.arange(0,4), np.arange(6,10)))
	G, T = evalgoodness(dall)
	np.testing.assert_almost_equal(T,3)
	np.testing.assert_almost_equal(G, 8.1978972891264004)
	
if __name__=="__main__":
	log = utils.setup_logging(".", loglevel=logging.INFO)
	test_criterion_depth()
	test_discriminability()
	test_evalgoodness()
