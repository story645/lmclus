#!/usr/bin/env python
# 
# thresherror.py
# 
# Hannah Aizenman, 2011-01-02
# 
# Final for Pattern Recognition  
#

"""Calculates the error of the threshold for any set of distances """
                                                                                                           
__docformat__ = "restructuredtext"  

# http://docs.python.org/library/os.html
import os
# http://docs.python.org/2.7/library/logging.html
import logging

# http://docs.scipy.org/doc/numpy-1.6.0/reference/                                                         
import numpy as np                                                                                         
# http://matplotlib.sourceforge.net/
import matplotlib
# http://matplotlib.sourceforge.net/api/pyplot_api.html
import matplotlib.pyplot as plt

import utils

log = logging.getLogger(utils.LOGNAME)

def J(distances, T, debug=False):
	""" Calculates the criterion for minimum error threshold.
	
	Parameters
    	----------	
	distances: array_like
	    distances from points to manifold
	T: float
	    threshold
	debug: bool, optional
	   returns an additional dictionary of values for debugging
	
	
	Returns
	----------	
	Jt: float
	    criterion for the threshold T
	JtDict: dict, optional
	    | dictionary of all values calculated in J
		| {'Jt':, 'T':, 'P1':, 'P2':, 'mu1':, 'mu2', 'sigma1', 'sigma2':}
		
	
	Notes
	----------
	| Uses the Kittler & Illingworth method of minimum error thresholding
	| Grabbed and modified from: http://stackoverflow.com/a/6280180#6280180      
			
	"""	
	Jt = np.inf
	h1 = distances[distances<=T]
	h2 = distances[distances>T]
	dlen = float(len(distances))
	P1 = len(h1)/dlen
	P2 = len(h2)/dlen
	mu1, mu2, sigma1, sigma2 = np.nan, np.nan ,np.nan, np.nan

	if ((P1>0) and (P2>0)):
		mu1 = h1.mean()
		mu2 = h2.mean()
		sigma1 = h1.std()
		sigma2 = h2.std()
		
		if ((sigma1 > 0) and (sigma2 >0)):
			Jt = 1 
			Jt += 2*(P1*np.log(sigma1)+P2*np.log(sigma2))
			Jt -= 2*(P1*np.log(P1)+P2*np.log(P2))
		log.debug("J(t) not calculated for t={}: sigma1={}, sigma2={}".format(T, sigma1, sigma2))
	log.debug("means and sigmas not calculated for t={}: P1={}, P2={}".format(T, P1, P2))
	
	if debug:
		return Jt, dict(T=T, P1=P1, P2=P2, mu1=mu1, mu2=mu2, sigma1=sigma1, sigma2=sigma2)
	return Jt
	
def plotJ(dall, testname):
	dall.sort()
	ts = np.linspace(dall[0], dall[-1],100)
	res = [J(dall, t, debug=True) for t in ts]
	JofTs = np.hstack(r[0] for r in res)	
	resdict = [r[1] for r in res]
	fig = plt.figure()
	ax = fig.add_subplot(1,1,1)
	for lab in ['P1', 'P2', 'mu1', 'mu2', 'sigma1', 'sigma2']:
		ax.plot(ts, [r[lab] for r in resdict], label=lab)		
	ax.plot(ts, JofTs, label="J(t)")
	ax.legend()
	ax.set_xlabel("Threshold Value")
	fig.savefig(os.path.join("tests", "{}.png".format(testname)))
	fig2 = plt.figure()
	ax2 = fig2.add_subplot(1,1,1)
	ax2.plot(dall, '.')
	ax2.set_title("Distribution of distances")
	ax2.set_ylabel("Distance between every point in D and the manifold")
	ax2.set_xlabel("Di->position in list")
	fig2.savefig(os.path.join("tests", "{}_dist.png".format(testname)))
	
	return ts[JofTs.argmin()]

def testJ_dmonogap():
	d1 = np.arange(0,4)                                                                                     
	d2 = np.arange(6,10)                                                                                    
	dall = np.hstack((d1,d2))
	T = plotJ(dall, "dmonogap")
	np.testing.assert_almost_equal(T, 3)
	return
	
def testJ_dfar():
	d1=np.linspace(0,1,100)
	d2=np.linspace(10,11,100)
	dall = np.hstack((d1,d2))
	T = plotJ(dall, "dfar")
	np.testing.assert_almost_equal(T,1)
	return

def testJ_dclose():
	dall = np.array([1,1,1,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2])/1000.0
	T = plotJ(dall, "dclose")
	np.testing.assert_almost_equal(T,.001)
	return

def testJ_dnothresh():
	dall = np.arange(10)
	T = plotJ(dall, "dnothresh")
	np.testing.assert_almost_equal(T,1)
	return	

if __name__ == '__main__':      
	log = utils.setup_logging(".", loglevel=logging.INFO)
	testJ_dmonogap()
	testJ_dfar()
	testJ_dclose()
	testJ_dnothresh()                                                              
